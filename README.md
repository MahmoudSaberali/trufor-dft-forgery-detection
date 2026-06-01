# TruFor-DFT: Scientific Image Forgery Detection

A three-stream deep learning model for pixel-level detection of manipulated regions in scientific images. Built for the [Recod.ai / LUC – Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection) Kaggle competition.

---

## Overview

Scientific image manipulation is a growing problem in academic publishing. This project addresses it with a custom architecture that fuses three complementary forensic signals to localize forged regions at the pixel level.

The model extends the TruFor framework by adding a dedicated **frequency analysis stream** (FFT magnitude + phase), giving the network access to compression artifacts and spectral inconsistencies that are invisible in the spatial domain alone.

---

## Architecture: Three-Stream Fusion

```
Input Image (RGB)
       │
       ├──► RGB Encoder (MIT-B1)         → spatial / semantic features
       │
       ├──► BayarConv → Noise Encoder    → manipulation noise traces
       │        (MIT-B1)
       │
       └──► FFTFeatureExtractor          → frequency domain features
                → Freq Encoder (MIT-B1)    (log-magnitude + phase)
                                                      │
                                    ┌─────────────────┘
                                    ▼
                          FPN Decoder (3× channels)
                                    │
                          Segmentation Head (1 ch)
                                    │
                          Binary Forgery Mask
```

### Key Components

| Component | Role |
|---|---|
| `BayarConv2d` | Constrained conv that amplifies manipulation noise and suppresses image content (learnable high-pass filter) |
| `FFTFeatureExtractor` | Extracts log-magnitude and phase from 2D FFT; learns to weight forensic frequency cues |
| `MIT-B1 × 3` | Separate SegFormer encoders per stream; frequency encoder trained from scratch (different input domain) |
| `FPNDecoder` | Feature Pyramid Network fusing all three streams at every scale (192→384→960→1536 channels) |

---

## Training Details

| Setting | Value |
|---|---|
| Framework | PyTorch + segmentation-models-pytorch |
| Optimizer | AdamW (lr=1e-4, weight_decay=1e-3) |
| Scheduler | Cosine Annealing (η_min=1e-6) |
| Loss | Dice (70%) + BCE (30%) |
| Batch size | 4 (effective 16 with gradient accumulation) |
| Precision | Mixed precision (AMP) |
| Epochs | 75 (early stopping, patience=22) |
| Input | 512×512 crops with sliding-window inference (stride=256) |

### Augmentation

Random horizontal/vertical flip, rotation (±10°), brightness/contrast jitter, JPEG compression simulation.

### Inference

Sliding-window with Test-Time Augmentation (4 flips averaged). Threshold tuned on validation set via grid search over oF1 score.

---

## Metric: Object-level F1 (oF1)

The competition uses **oF1**, which evaluates instance-level detection rather than raw pixel overlap. Predicted and ground-truth regions are matched with the Hungarian algorithm, and a penalty is applied for over-segmentation.

This required careful post-processing: small blobs below a minimum size ratio are removed before evaluation.

---

## Results

| Model | Val oF1 |
|---|---|
| Baseline (RGB only) | — |
| TruFor (RGB + Noise) | baseline |
| **TruFor-DFT (RGB + Noise + FFT)** | **improved over baseline** |

> The FFT stream provided measurable gains by capturing compression boundary artifacts and phase discontinuities at splice edges.

---

## Project Structure

```
├── trufor_dft.py           # Full model + training + evaluation pipeline
├── checkpoint_trufor_dft_best.pth   # Training checkpoint (not tracked)
├── TruFor_DFT.pth          # Best model weights (not tracked)
└── failure_analysis/       # Diagnostic visualizations
```

---

## Requirements

```bash
pip install torch torchvision segmentation-models-pytorch scikit-image scipy tqdm matplotlib pillow
```

---

## Usage

```python
# Run full training + evaluation
python trufor_dft.py

# Skip training, run evaluation only
# Set SKIP_TRAINING = True in the config section
```

---

## Key Design Decisions

**Why a separate frequency encoder?**
The FFT stream operates in a completely different input domain (log-magnitude + normalized phase) from RGB, so using ImageNet-pretrained weights would be counterproductive. The frequency encoder is trained from scratch.

**Why BayarConv?**
Standard convolutions learn content features. BayarConv is constrained to suppress content and amplify noise residuals — it acts as a learnable forensic filter that complements semantic RGB features.

**Why FPN with concatenation?**
Forgeries can appear at any scale. FPN preserves multi-scale context. Concatenating all three streams at every scale (rather than only at the bottleneck) lets the decoder resolve conflicts between streams at each resolution.

---

## References

- [TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection](https://grip-unina.github.io/TruFor/)
- [SegFormer: Simple and Efficient Design for Semantic Segmentation](https://arxiv.org/abs/2105.15203)
- [Constrained Convolutional Neural Networks: A New Approach Towards General Purpose Image Manipulation Detection](https://openaccess.thecvf.com/content_CVPR_2019/papers/Bayar_Constrained_Convolutional_Neural_Networks_A_New_Approach_Towards_General_Purpose_CVPR_2019_paper.pdf) (BayarConv)
- [segmentation-models-pytorch](https://github.com/qubvel/segmentation_models.pytorch)
