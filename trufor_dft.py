import os
import io
import random
import numpy as np
import scipy.optimize
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision.io import read_image, ImageReadMode
from skimage.measure import label as skimage_label
import segmentation_models_pytorch as smp
from segmentation_models_pytorch.decoders.fpn.decoder import FPNDecoder
from torch.amp import autocast, GradScaler
from tqdm import tqdm
from PIL import Image

# =============================================================================
# 1. CONFIGURATION
# =============================================================================
BASE_DIR              = os.getenv("DATA_DIR", "data")
TRAIN_IMAGE_AUTHENTIC = os.path.join(BASE_DIR, "train_images", "authentic")
TRAIN_IMAGE_FORGED    = os.path.join(BASE_DIR, "train_images", "forged")
TRAIN_MASKS           = os.path.join(BASE_DIR, "train_masks")
SUPP_IMAGE            = os.path.join(BASE_DIR, "supplemental_images")
SUPP_MASKS            = os.path.join(BASE_DIR, "supplemental_masks")

CROP_SIZE           = 512
STRIDE              = 256
BATCH_SIZE          = 4
ACCUMULATION_STEPS  = 4
NUM_EPOCHS          = 75
EARLY_STOP_PATIENCE = 22
SKIP_TRAINING       = False
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── renamed checkpoints ──────────────────────────────────────────────────────
CHECKPOINT_PATH = "checkpoint_trufor_dft_best.pth"
BEST_MODEL_PATH = "TruFor_DFT.pth"
# ─────────────────────────────────────────────────────────────────────────────

print(f"TruFor_DFT — RGB + Noise + Frequency Streams | Device: {DEVICE}")
print(f"Batch: {BATCH_SIZE} | Accum: {ACCUMULATION_STEPS} | Stride: {STRIDE}")
print(f"Skip training: {SKIP_TRAINING}")

# =============================================================================
# 2. REPRODUCIBILITY
# =============================================================================
def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_everything(42)

# =============================================================================
# 3. METRICS
# =============================================================================
def get_instances_from_mask(mask_array):
    mask = (mask_array > 0).astype(int)
    if mask.sum() == 0:
        return []
    labeled = skimage_label(mask, connectivity=2)
    return [(labeled == uid).astype(int) for uid in np.unique(labeled) if uid != 0]

def calculate_f1_score(pred_mask, gt_mask):
    p, g = pred_mask.flatten(), gt_mask.flatten()
    tp   = np.sum((p == 1) & (g == 1))
    fp   = np.sum((p == 1) & (g == 0))
    fn   = np.sum((p == 0) & (g == 1))
    d    = 2 * tp + fp + fn
    return (2 * tp) / d if d > 0 else 0.0

def oF1_score(pred_masks, gt_masks):
    if not pred_masks and not gt_masks:
        return 1.0
    if not gt_masks or not pred_masks:
        return 0.0
    num_p, num_g = len(pred_masks), len(gt_masks)
    mat = np.zeros((num_p, num_g))
    for i in range(num_p):
        for j in range(num_g):
            mat[i, j] = calculate_f1_score(pred_masks[i], gt_masks[j])
    if num_p < num_g:
        mat = np.vstack((mat, np.zeros((num_g - num_p, num_g))))
    ri, ci  = scipy.optimize.linear_sum_assignment(-mat)
    penalty = num_g / max(num_p, num_g)
    return float(np.mean(mat[ri, ci]) * penalty)

def remove_small_blobs(mask, min_size_ratio=0.0003):
    mask = (mask > 0).astype(int)
    if mask.sum() == 0:
        return mask
    total   = mask.shape[0] * mask.shape[1]
    min_sz  = max(50, int(total * min_size_ratio))
    labeled = skimage_label(mask, connectivity=2)
    out     = np.zeros_like(mask)
    for uid in np.unique(labeled):
        if uid == 0: continue
        if np.sum(labeled == uid) >= min_sz:
            out[labeled == uid] = 1
    return out

# =============================================================================
# 4. DETAILED oF1
# =============================================================================
def detailed_oF1(pred_masks, gt_masks):
    r = dict(score=0.0, penalty=1.0, raw_f1=0.0,
             num_pred=0, num_gt=0, matched_f1s=[], missed_gt=0)
    if not pred_masks and not gt_masks:
        r['score'] = 1.0
        return r
    r['num_pred'] = len(pred_masks)
    r['num_gt']   = len(gt_masks)
    if not gt_masks:
        r['penalty'] = 0.0
        return r
    if not pred_masks:
        r['missed_gt'] = len(gt_masks)
        return r
    num_p, num_g = len(pred_masks), len(gt_masks)
    mat = np.zeros((num_p, num_g))
    for i in range(num_p):
        for j in range(num_g):
            mat[i, j] = calculate_f1_score(pred_masks[i], gt_masks[j])
    mat_pad = np.vstack((mat, np.zeros((max(0, num_g - num_p), num_g))))
    ri, ci  = scipy.optimize.linear_sum_assignment(-mat_pad)
    matched = mat_pad[ri, ci]
    r['penalty']     = num_g / max(num_p, num_g)
    r['raw_f1']      = float(np.mean(matched))
    r['score']       = r['raw_f1'] * r['penalty']
    r['matched_f1s'] = matched.tolist()
    r['missed_gt']   = int(np.sum(matched < 0.1))
    return r

# =============================================================================
# 5. AUGMENTATION
# =============================================================================
class TrainAugmentation:
    def __init__(self):
        self.h_flip_prob     = 0.5
        self.v_flip_prob     = 0.5
        self.rotate_prob     = 0.3
        self.max_rotation    = 10
        self.brightness_prob = 0.3
        self.contrast_prob   = 0.3
        self.jpeg_prob       = 0.3

    def apply_jpeg_compression(self, img_tensor):
        img_pil = TF.to_pil_image(img_tensor)
        quality = random.randint(70, 95)
        buf = io.BytesIO()
        img_pil.save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        out = Image.open(buf).copy()
        buf.close()
        return TF.to_tensor(out)

    def __call__(self, img, mask):
        if random.random() < self.h_flip_prob:
            img, mask = TF.hflip(img), TF.hflip(mask)
        if random.random() < self.v_flip_prob:
            img, mask = TF.vflip(img), TF.vflip(mask)
        if random.random() < self.rotate_prob:
            a    = random.uniform(-self.max_rotation, self.max_rotation)
            img  = TF.rotate(img,  a, interpolation=TF.InterpolationMode.BILINEAR)
            mask = TF.rotate(mask, a, interpolation=TF.InterpolationMode.NEAREST, fill=0)
        if random.random() < self.brightness_prob:
            img = TF.adjust_brightness(img, random.uniform(0.9, 1.1))
        if random.random() < self.contrast_prob:
            img = TF.adjust_contrast(img, random.uniform(0.9, 1.1))
        if random.random() < self.jpeg_prob:
            img = self.apply_jpeg_compression(img)
        return img, mask

# =============================================================================
# 6. DATASET
# =============================================================================
IMAGENET_NORM = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

class ForgeryDataset(Dataset):
    def __init__(self, authentic_dir, forged_dir, mask_dir,
                 supp_dir=None, supp_mask_dir=None,
                 is_train=True, crop_size=512):
        self.image_list   = []
        self.mask_lookup  = {}
        self.is_train     = is_train
        self.crop_size    = crop_size
        self.augmentation = TrainAugmentation() if is_train else None

        if os.path.exists(authentic_dir):
            for f in sorted(os.listdir(authentic_dir)):
                p = os.path.join(authentic_dir, f)
                self.image_list.append(p)
                self.mask_lookup[p] = "AUTHENTIC"

        if os.path.exists(forged_dir):
            for f in sorted(os.listdir(forged_dir)):
                p = os.path.join(forged_dir, f)
                m = os.path.join(mask_dir, os.path.splitext(f)[0] + ".npy")
                if os.path.exists(m):
                    self.image_list.append(p)
                    self.mask_lookup[p] = m

        if supp_dir and supp_mask_dir and os.path.exists(supp_dir):
            print(f"  Adding supplemental data: {supp_dir}")
            for f in sorted(os.listdir(supp_dir)):
                p = os.path.join(supp_dir, f)
                m = os.path.join(supp_mask_dir, os.path.splitext(f)[0] + ".npy")
                self.image_list.append(p)
                self.mask_lookup[p] = m if os.path.exists(m) else "AUTHENTIC"

        print(f"{'TRAIN' if is_train else 'VAL'} Dataset: {len(self.image_list)} images")

    def __len__(self):
        return len(self.image_list)

    def load_raw(self, path):
        img   = read_image(path, mode=ImageReadMode.RGB).float() / 255.0
        label = self.mask_lookup[path]
        if label == "AUTHENTIC":
            mask = torch.zeros(1, img.shape[1], img.shape[2])
        else:
            try:
                arr  = np.load(label)
                mask = torch.tensor(arr, dtype=torch.float32)
                if mask.dim() == 2:
                    mask = mask.unsqueeze(0)
                elif mask.dim() == 3 and mask.shape[0] > 1:
                    mask, _ = torch.max(mask, dim=0, keepdim=True)
            except Exception as e:
                print(f"  Error loading mask {label}: {e}")
                mask = torch.zeros(1, img.shape[1], img.shape[2])
        return img, (mask > 0.5).float()

    def __getitem__(self, item):
        path      = self.image_list[item]
        img, mask = self.load_raw(path)
        h, w      = img.shape[1], img.shape[2]

        if self.is_train:
            pad_h = max(0, self.crop_size - h)
            pad_w = max(0, self.crop_size - w)
            if pad_h > 0 or pad_w > 0:
                mode = 'constant' if (pad_h >= h or pad_w >= w) else 'reflect'
                img  = TF.pad(img,  (0, 0, pad_w, pad_h), padding_mode=mode)
                mask = TF.pad(mask, (0, 0, pad_w, pad_h), fill=0)
            i, j, hc, wc = T.RandomCrop.get_params(img, (self.crop_size, self.crop_size))
            img  = TF.crop(img,  i, j, hc, wc)
            mask = TF.crop(mask, i, j, hc, wc)
            img, mask = self.augmentation(img, mask)

        return IMAGENET_NORM(img), mask

# =============================================================================
# 7. SLIDING-WINDOW INFERENCE
# =============================================================================
def _infer_single(model, img_tensor, crop_size, stride, device):
    C, H, W   = img_tensor.shape
    pad_h     = max(0, crop_size - H)
    pad_w     = max(0, crop_size - W)
    pad_mode  = 'reflect' if (H > pad_h and W > pad_w) else 'constant'
    img_pad   = F.pad(img_tensor.unsqueeze(0), (0, pad_w, 0, pad_h), mode=pad_mode).squeeze(0)
    _, pH, pW = img_pad.shape

    pred_map  = torch.zeros(pH, pW, device=device)
    count_map = torch.zeros(pH, pW, device=device)

    ys = list(range(0, max(1, pH - crop_size + 1), stride))
    xs = list(range(0, max(1, pW - crop_size + 1), stride))
    if not ys or ys[-1] + crop_size < pH: ys.append(max(0, pH - crop_size))
    if not xs or xs[-1] + crop_size < pW: xs.append(max(0, pW - crop_size))

    with torch.no_grad():
        for y in ys:
            for x in xs:
                patch = img_pad[:, y:y+crop_size, x:x+crop_size].unsqueeze(0).to(device)
                with autocast(device_type=device):
                    prob = torch.sigmoid(model(patch)).squeeze()
                pred_map[y:y+crop_size, x:x+crop_size] += prob
                count_map[y:y+crop_size, x:x+crop_size] += 1

    return (pred_map / count_map.clamp(min=1))[:H, :W].cpu().numpy()

def infer_with_tta(model, img_tensor, crop_size, stride, device):
    transforms = [
        (lambda x: x, lambda x: x),
        (lambda x: TF.hflip(x), lambda x: TF.hflip(x)),
        (lambda x: TF.vflip(x), lambda x: TF.vflip(x)),
        (lambda x: TF.hflip(TF.vflip(x)), lambda x: TF.hflip(TF.vflip(x))),
    ]
    preds = []
    for aug, inv in transforms:
        p = _infer_single(model, aug(img_tensor), crop_size, stride, device)
        p = inv(torch.tensor(p).unsqueeze(0)).squeeze(0).numpy()
        preds.append(p)
    return np.mean(preds, axis=0)

# =============================================================================
# 8. THRESHOLD TUNING
# =============================================================================
def tune_threshold(model, dataset, indices, device,
                   crop_size=512, stride=256,
                   min_size_ratio=0.0003, n_samples=100):
    print("\n  [Threshold tuning]")
    model.eval()
    all_probs, all_targets = [], []

    for idx in tqdm(indices[:n_samples], desc="  collecting preds", leave=False):
        img, mask = dataset[idx]
        all_probs.append(_infer_single(model, img, crop_size, stride, device))
        all_targets.append(mask.squeeze(0).numpy())

    best_thr, best_score = 0.5, 0.0
    for thr in np.arange(0.25, 0.72, 0.05):
        scores = [oF1_score(
                    get_instances_from_mask(remove_small_blobs(p > thr, min_size_ratio)),
                    get_instances_from_mask(t))
                  for p, t in zip(all_probs, all_targets)]
        mean_s = float(np.mean(scores))
        print(f"    thr={thr:.2f}  oF1={mean_s:.4f}")
        if mean_s > best_score:
            best_score, best_thr = mean_s, thr

    print(f"  -> best threshold: {best_thr:.2f}  (oF1={best_score:.4f})\n")
    return float(best_thr)

# =============================================================================
# 9. VALIDATION
# =============================================================================
def validate(model, dataset, indices, device,
             crop_size=512, stride=256,
             threshold=0.5, min_size_ratio=0.0003, use_tta=False):
    model.eval()
    fn     = infer_with_tta if use_tta else _infer_single
    scores = []
    for idx in tqdm(indices, desc="  validating", leave=False):
        img, mask = dataset[idx]
        prob  = fn(model, img, crop_size, stride, device)
        p_bin = remove_small_blobs(prob > threshold, min_size_ratio)
        scores.append(oF1_score(get_instances_from_mask(p_bin),
                                get_instances_from_mask(mask.squeeze(0).numpy())))
    return float(np.mean(scores))

# =============================================================================
# 10. DIAGNOSTIC REPORT
# =============================================================================
def run_diagnostic(model, dataset, indices, device,
                   threshold=0.5, min_size_ratio=0.0003,
                   crop_size=512, stride=256):
    model.eval()
    rows = []

    for idx in tqdm(indices, desc="  diagnosing", leave=False):
        img, mask = dataset[idx]
        prob   = _infer_single(model, img, crop_size, stride, device)
        p_bin  = remove_small_blobs(prob > threshold, min_size_ratio)
        p_inst = get_instances_from_mask(p_bin)
        g_inst = get_instances_from_mask(mask.squeeze(0).numpy())
        info   = detailed_oF1(p_inst, g_inst)
        info['path']      = dataset.image_list[idx]
        info['is_forged'] = len(g_inst) > 0
        rows.append(info)

    scores = [r['score'] for r in rows]
    SEP    = "=" * 62

    print(f"\n{SEP}")
    print("  OVERALL")
    print(SEP)
    print(f"  Mean oF1              : {np.mean(scores):.4f}")
    print(f"  Median oF1            : {np.median(scores):.4f}")

    auth_rows   = [r for r in rows if not r['is_forged']]
    forged_rows = [r for r in rows if r['is_forged']]

    print(f"\n  Authentic images      : {len(auth_rows)}")
    if auth_rows:
        fp_imgs = [r for r in auth_rows if r['num_pred'] > 0]
        fp_rate = len(fp_imgs) / max(1, len(auth_rows))
        print(f"    False positive imgs : {len(fp_imgs)}"
              f"  ({100*fp_rate:.1f}%)")
        if fp_imgs:
            print(f"    Avg blobs/FP img   : "
                  f"{np.mean([r['num_pred'] for r in fp_imgs]):.1f}")

    print(f"\n  Forged images         : {len(forged_rows)}")
    if not forged_rows:
        print("  (none in val split)")
        return

    f_scores = [r['score'] for r in forged_rows]
    print(f"    Mean oF1 (forged)   : {np.mean(f_scores):.4f}")

    print(f"\n{SEP}")
    print("  SCORE BREAKDOWN — where are you losing points?")
    print(SEP)

    penalties = [r['penalty'] for r in forged_rows if r['num_gt'] > 0]
    over_seg  = [r for r in forged_rows if r['num_pred'] > r['num_gt'] > 0]
    print(f"\n  [1] Over-segmentation")
    print(f"      Affected : {len(over_seg)} / {len(forged_rows)}"
          f"  ({100*len(over_seg)/max(1,len(forged_rows)):.1f}%)")
    print(f"      Mean penalty : {np.mean(penalties):.3f}")
    for r in sorted(over_seg, key=lambda r: r['penalty'])[:3]:
        print(f"        penalty={r['penalty']:.2f}  pred={r['num_pred']}"
              f"  gt={r['num_gt']}  {os.path.basename(r['path'])}")

    missed_any   = [r for r in forged_rows if r['missed_gt'] > 0]
    total_missed = sum(r['missed_gt'] for r in forged_rows)
    total_gt     = sum(r['num_gt']    for r in forged_rows)
    miss_rate    = total_missed / max(1, total_gt)
    print(f"\n  [2] Missed GT regions")
    print(f"      Images with misses : {len(missed_any)} / {len(forged_rows)}"
          f"  ({100*len(missed_any)/max(1,len(forged_rows)):.1f}%)")
    print(f"      Total missed/total : {total_missed} / {total_gt}"
          f"  ({100*miss_rate:.1f}%)")
    for r in sorted(missed_any, key=lambda r: -r['missed_gt'])[:3]:
        print(f"        missed={r['missed_gt']}  gt={r['num_gt']}"
              f"  {os.path.basename(r['path'])}")

    all_f1s     = [f for r in forged_rows for f in r['matched_f1s']]
    low_overlap = [f for f in all_f1s if 0.1 <= f < 0.5]
    raw_f1_mean = np.mean([r['raw_f1'] for r in forged_rows])
    print(f"\n  [3] Poor pixel overlap")
    print(f"      Low-overlap matches : {len(low_overlap)} / {max(1,len(all_f1s))}"
          f"  ({100*len(low_overlap)/max(1,len(all_f1s)):.1f}%)")
    print(f"      Mean raw_f1         : {raw_f1_mean:.4f}")

    zero_score = [r for r in forged_rows if r['score'] == 0.0]
    print(f"\n  [4] Complete failures")
    print(f"      Count : {len(zero_score)} / {len(forged_rows)}"
          f"  ({100*len(zero_score)/max(1,len(forged_rows)):.1f}%)")

    print(f"\n{SEP}")
    print("  DIAGNOSIS SUMMARY")
    print(SEP)

    penalty_loss = 1.0 - np.mean(penalties)
    fp_rate      = (len([r for r in auth_rows if r['num_pred'] > 0]) /
                    max(1, len(auth_rows))) if auth_rows else 0.0
    issues = []

    if penalty_loss > 0.15:
        issues.append(("HIGH  ", "Over-segmentation",
                       f"penalty={np.mean(penalties):.2f} -> increase min_size_ratio"))
    elif penalty_loss > 0.05:
        issues.append(("MEDIUM", "Over-segmentation",
                       f"penalty={np.mean(penalties):.2f} -> try increasing min_size_ratio"))
    if miss_rate > 0.30:
        issues.append(("HIGH  ", "Missed regions",
                       f"{100*miss_rate:.0f}% missed -> lower threshold or improve recall"))
    elif miss_rate > 0.10:
        issues.append(("MEDIUM", "Missed regions",
                       f"{100*miss_rate:.0f}% missed -> try lowering threshold slightly"))
    if raw_f1_mean < 0.4:
        issues.append(("HIGH  ", "Poor pixel overlap",
                       f"raw F1={raw_f1_mean:.2f} -> model needs more capacity/data"))
    elif raw_f1_mean < 0.6:
        issues.append(("MEDIUM", "Poor pixel overlap",
                       f"raw F1={raw_f1_mean:.2f} -> segmentation boundaries need work"))
    if fp_rate > 0.20:
        issues.append(("HIGH  ", "False positives on clean images",
                       f"{100*fp_rate:.0f}% FP rate -> raise threshold or min_size_ratio"))

    if not issues:
        print("  No major issues — score limited by model capacity/data.")
    else:
        for severity, name, advice in issues:
            print(f"\n  {severity} — {name}")
            print(f"             {advice}")

    print(f"\n{SEP}\n")

# =============================================================================
# 11. MODEL
# =============================================================================

class BayarConv2d(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, kernel_size=5, padding=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.padding     = padding
        self.kernel      = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.kernel, mode='fan_out', nonlinearity='linear')
        mask = torch.ones(in_channels, out_channels, kernel_size, kernel_size)
        mask[:, :, kernel_size // 2, kernel_size // 2] = 0.0
        self.register_buffer('mask', mask)

    def forward(self, x):
        k = self.kernel * self.mask
        k = k / (k.sum(dim=(-1, -2), keepdim=True) + 1e-7)
        k[:, :, self.kernel_size // 2, self.kernel_size // 2] = -1.0
        return F.conv2d(x, k, padding=self.padding)


class FFTFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.refine = nn.Sequential(
            nn.Conv2d(6, 6, kernel_size=1, bias=False),
            nn.BatchNorm2d(6),
            nn.ReLU(inplace=True),
            nn.Conv2d(6, 6, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(6),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        fft       = torch.fft.fft2(x)
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
        magnitude = torch.log(torch.abs(fft_shift) + 1e-8)
        B, C, H, W = magnitude.shape
        mag_flat   = magnitude.view(B, C, -1)
        mag_min    = mag_flat.min(dim=2)[0].view(B, C, 1, 1)
        mag_max    = mag_flat.max(dim=2)[0].view(B, C, 1, 1)
        magnitude  = (magnitude - mag_min) / (mag_max - mag_min + 1e-8)
        phase = torch.angle(fft_shift) / torch.pi
        freq_features = torch.cat([magnitude, phase], dim=1)
        return self.refine(freq_features)


class TruForDFT(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.noise_extractor = BayarConv2d(3, 3)
        self.fft_extractor   = FFTFeatureExtractor()
        self.rgb_encoder   = smp.encoders.get_encoder("mit_b1", in_channels=3, weights="imagenet")
        self.noise_encoder = smp.encoders.get_encoder("mit_b1", in_channels=3, weights="imagenet")
        self.freq_encoder  = smp.encoders.get_encoder("mit_b1", in_channels=6, weights=None)
        self.decoder = FPNDecoder(
            encoder_channels=[192, 384, 960, 1536],
            encoder_depth=4,
            pyramid_channels=256,
            segmentation_channels=128,
            dropout=0.5,
            merge_policy="add",
        )
        self.segmentation_head = smp.base.SegmentationHead(
            in_channels=128, out_channels=out_channels,
            activation=None, kernel_size=1, upsampling=4,
        )

    def forward(self, x):
        noise = self.noise_extractor(x)
        freq  = self.fft_extractor(x)
        rgb_feats   = self.rgb_encoder(x)[1:]
        noise_feats = self.noise_encoder(noise)[1:]
        freq_feats  = self.freq_encoder(freq)[1:]
        combined = [
            torch.cat([n, r, f], dim=1)
            for n, r, f in zip(noise_feats, rgb_feats, freq_feats)
        ]
        out   = self.decoder(combined)
        masks = self.segmentation_head(out)
        return F.interpolate(masks, size=x.shape[2:], mode="bilinear", align_corners=False)

# =============================================================================
# 12. DATA SETUP
# =============================================================================
train_dataset = ForgeryDataset(
    TRAIN_IMAGE_AUTHENTIC, TRAIN_IMAGE_FORGED, TRAIN_MASKS,
    supp_dir=SUPP_IMAGE, supp_mask_dir=SUPP_MASKS,
    is_train=True, crop_size=CROP_SIZE,
)
val_dataset = ForgeryDataset(
    TRAIN_IMAGE_AUTHENTIC, TRAIN_IMAGE_FORGED, TRAIN_MASKS,
    supp_dir=SUPP_IMAGE, supp_mask_dir=SUPP_MASKS,
    is_train=False, crop_size=CROP_SIZE,
)

gen        = torch.Generator().manual_seed(42)
n_total    = len(train_dataset)
train_size = int(0.8 * n_total)
val_size   = n_total - train_size

train_idx, val_idx = random_split(list(range(n_total)), [train_size, val_size], generator=gen)
train_indices = list(train_idx)
val_indices   = list(val_idx)

train_ds = torch.utils.data.Subset(train_dataset, train_indices)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, drop_last=True)

# =============================================================================
# 13. MODEL / LOSS / OPTIMISER
# =============================================================================
model = TruForDFT().to(DEVICE)

criterion_dice = smp.losses.DiceLoss(mode='binary')
criterion_bce  = nn.BCEWithLogitsLoss()

def combined_loss(pred, target, dice_weight=0.7):
    return dice_weight * criterion_dice(pred, target) + (1 - dice_weight) * criterion_bce(pred, target)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)
scaler    = GradScaler()

# =============================================================================
# 14. TRAINING LOOP WITH CHECKPOINT
# =============================================================================
best_score  = 0.0
best_thr    = 0.45
no_improve  = 0
start_epoch = 0

if os.path.exists(CHECKPOINT_PATH):
    print(f"  [Checkpoint] Found {CHECKPOINT_PATH} → resuming training")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    best_score  = checkpoint['best_score']
    best_thr    = checkpoint['best_thr']
    no_improve  = checkpoint['no_improve']
    print(f"  [Checkpoint] Resumed from epoch {start_epoch}")
else:
    print("  [Checkpoint] No previous checkpoint found – starting from scratch")

if not SKIP_TRAINING:
    print("Starting Training...\n")

for epoch in range(start_epoch, NUM_EPOCHS if not SKIP_TRAINING else 0):
    print(f"--- Epoch {epoch + 1}/{NUM_EPOCHS} ---")

    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for i, (imgs, masks) in enumerate(tqdm(train_loader, desc="  training")):
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        with autocast(device_type=DEVICE):
            loss = combined_loss(model(imgs), masks) / ACCUMULATION_STEPS
        scaler.scale(loss).backward()
        if (i + 1) % ACCUMULATION_STEPS == 0 or (i + 1) == len(train_loader):
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        total_loss += loss.item() * ACCUMULATION_STEPS

    scheduler.step()
    print(f"  Train loss: {total_loss/len(train_loader):.4f}"
          f"  LR: {optimizer.param_groups[0]['lr']:.2e}")

    val_score = validate(model, val_dataset, val_indices, DEVICE,
                         crop_size=CROP_SIZE, stride=STRIDE,
                         threshold=best_thr, use_tta=False)
    print(f"  Val oF1:    {val_score:.4f}  (thr={best_thr:.2f})")

    checkpoint_dict = {
        'epoch':                epoch,
        'model_state_dict':     model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_score':           best_score,
        'best_thr':             best_thr,
        'no_improve':           no_improve,
    }
    torch.save(checkpoint_dict, CHECKPOINT_PATH)
    print(f"  [Checkpoint] Saved → {CHECKPOINT_PATH}")

    if val_score > best_score:
        best_score = val_score
        no_improve = 0
        torch.save(model.state_dict(), BEST_MODEL_PATH)
        print(f"  >>> New best saved → {BEST_MODEL_PATH}  ({best_score:.4f})")
        best_thr = tune_threshold(model, val_dataset, val_indices, DEVICE,
                                  crop_size=CROP_SIZE, stride=STRIDE)
    else:
        no_improve += 1
        print(f"  No improvement ({no_improve}/{EARLY_STOP_PATIENCE})")
        if no_improve >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping after epoch {epoch + 1}.")
            break

# =============================================================================
# 15. FINAL EVALUATION
# =============================================================================
print("\n--- Final evaluation (best ckpt + TTA) ---")
model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE, weights_only=False))

print("  [Optimization] Attempting torch.compile (mode=reduce-overhead)...")
import torch._dynamo
torch._dynamo.config.suppress_errors = True
model = torch.compile(model, mode="reduce-overhead")
print("  [Optimization] Compilation attempt finished.")

best_thr       = 0.45
min_size_ratio = 0.0003

final_score = validate(model, val_dataset, val_indices, DEVICE,
                       crop_size=CROP_SIZE, stride=STRIDE,
                       threshold=best_thr, min_size_ratio=min_size_ratio, use_tta=True)

print(f"\nFinal oF1 (TTA): {final_score:.4f}")
print(f"Best threshold : {best_thr:.2f}")

# =============================================================================
# 16. DIAGNOSTIC REPORT
# =============================================================================
print("\n--- Running diagnostic report ---")
run_diagnostic(model, val_dataset, val_indices, DEVICE,
               threshold=best_thr, min_size_ratio=min_size_ratio,
               crop_size=CROP_SIZE, stride=STRIDE)

# =============================================================================
# 17. FAILURE VISUALIZATION
# =============================================================================
import matplotlib.pyplot as plt

def visualize_failure_cases(model, dataset, indices, image_filenames,
                            threshold=0.45, min_size_ratio=0.0003,
                            stride=256, crop_size=512,
                            device="cuda", save_dir="failure_analysis"):
    os.makedirs(save_dir, exist_ok=True)
    model.eval()
    filename_to_idx = {}
    for idx in indices:
        fname = os.path.basename(dataset.image_list[idx])
        filename_to_idx[fname] = idx

    for fname in image_filenames:
        if fname not in filename_to_idx:
            print(f"⚠️  Image '{fname}' not found in validation set")
            continue
        idx = filename_to_idx[fname]
        img_tensor, gt_mask_tensor = dataset[idx]
        prob  = _infer_single(model, img_tensor, crop_size, stride, device)
        p_bin = remove_small_blobs(prob > threshold, min_size_ratio)

        orig_path = dataset.image_list[idx]
        orig_img  = read_image(orig_path, ImageReadMode.RGB).float() / 255.0
        orig_img  = orig_img.permute(1, 2, 0).numpy()
        gt_mask   = gt_mask_tensor.squeeze(0).numpy()

        fig, axs = plt.subplots(2, 3, figsize=(22, 12))
        fig.suptitle(
            f"DIAGNOSTIC VISUALIZATION — {fname}\n"
            f"Model: TruFor_DFT  |  Threshold = {threshold:.2f}"
            f"  |  Min blob ratio = {min_size_ratio}",
            fontsize=16, fontweight='bold', y=1.02
        )

        axs[0, 0].imshow(orig_img)
        axs[0, 0].set_title("Original Image", fontsize=14)
        axs[0, 0].axis('off')

        axs[0, 1].imshow(gt_mask, cmap='gray')
        axs[0, 1].set_title("Ground Truth Mask", fontsize=14)
        axs[0, 1].axis('off')

        im = axs[0, 2].imshow(prob, cmap='hot', vmin=0, vmax=1)
        axs[0, 2].set_title("Probability Heatmap", fontsize=14)
        axs[0, 2].axis('off')
        plt.colorbar(im, ax=axs[0, 2], fraction=0.046, pad=0.04)

        axs[1, 0].imshow(p_bin, cmap='gray')
        axs[1, 0].set_title("Binary Prediction (after blob removal)", fontsize=14)
        axs[1, 0].axis('off')

        gt_overlay = orig_img.copy()
        gt_overlay[gt_mask > 0.5] = [0, 1, 0]
        axs[1, 1].imshow(gt_overlay)
        axs[1, 1].set_title("GT Overlay (Green)", fontsize=14)
        axs[1, 1].axis('off')

        pred_overlay = orig_img.copy()
        pred_overlay[p_bin > 0.5] = [1, 0, 0]
        axs[1, 2].imshow(pred_overlay)
        axs[1, 2].set_title("Prediction Overlay (Red)", fontsize=14)
        axs[1, 2].axis('off')

        plt.tight_layout()
        save_path = os.path.join(save_dir, f"analysis_{os.path.splitext(fname)[0]}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Saved: {save_path}")
        plt.close(fig)

print("\n" + "=" * 70)
print("VISUALIZING WORST-CASE IMAGES")
print("=" * 70)

worst_images = [
    "40298.png", "37361.png", "37421.png",
    "20828.png", "29668.png", "19734.png",
]

visualize_failure_cases(
    model=model,
    dataset=val_dataset,
    indices=val_indices,
    image_filenames=worst_images,
    threshold=best_thr,
    min_size_ratio=0.0003,
    device=DEVICE,
)

print(f"\nAll visualizations saved to: failure_analysis/")
print("Open them in any image viewer — 300 DPI, ready for analysis.")
