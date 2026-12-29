"""Shared code for robust training. Must stay importable from /content/steel-defect-robust-yolo, because
trained checkpoints of the AS-stem model reference robustlib.AdaptiveSmoothSharpenStem.

Contents
  TrainCorruption            : random noise / motion-blur augmentation used during training
  AdaptiveSmoothSharpenStem  : the proposed input stem (model 3)
  patch_training_augmentation(), wrap_stem()
"""
import math

import numpy as np

# ------------------------------------------------------------------------------------------
# 1) Training-time corruption augmentation
# ------------------------------------------------------------------------------------------
# Only Gaussian noise and motion blur are used for training. JPEG, defocus blur, low contrast,
# brightness and illumination changes are HELD OUT, so the benchmark can show whether robustness
# generalises to corruptions never seen in training.
#
# The benchmark corrupts the ORIGINAL 200x200 image and YOLO then upsamples it to 640.
# Training images arrive here already at ~640 scale (after mosaic/letterbox), so to apply the same
# physical corruption we downscale by native_scale, corrupt, and upscale back.

TRAIN_NOISE_SIGMA = (4.0, 32.0)      # grey levels at native resolution, uniform
TRAIN_BLUR_LEN = (3, 15)             # pixels at native resolution, odd lengths, horizontal +/-10 deg


def _motion_kernel(length, angle_deg):
    import cv2
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle_deg, 1.0)
    k = cv2.warpAffine(k, M, (length, length))
    return k / max(k.sum(), 1e-6)


def corrupt_train_image(img, rng, native_scale, p=0.5):
    """img: HxWx3 uint8 (BGR, grey content). Returns (img, applied_name)."""
    import cv2
    if rng.random() >= p:
        return img, None
    H, W = img.shape[:2]
    h, w = max(8, int(round(H / native_scale))), max(8, int(round(W / native_scale)))
    small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if rng.random() < 0.5:
        sigma = rng.uniform(*TRAIN_NOISE_SIGMA)
        small = small + rng.normal(0, sigma, size=(h, w, 1)).astype(np.float32)  # same noise on all channels
        name = "noise"
    else:
        L = int(rng.integers(TRAIN_BLUR_LEN[0] // 2, TRAIN_BLUR_LEN[1] // 2 + 1)) * 2 + 1
        small = cv2.filter2D(small, -1, _motion_kernel(L, rng.uniform(-10, 10)), borderType=cv2.BORDER_REFLECT)
        name = "blur"
    small = np.clip(np.round(small), 0, 255).astype(np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR), name


class TrainCorruption:
    """Ultralytics transform: operates on labels['img'] (numpy HxWx3). Boxes are unchanged."""

    def __init__(self, native_scale, p=0.5):
        self.native_scale, self.p = native_scale, p
        self.rng = np.random.default_rng()

    def __call__(self, labels):
        img = labels.get("img")
        if isinstance(img, np.ndarray) and img.ndim == 3:
            labels["img"], _ = corrupt_train_image(img, self.rng, self.native_scale, self.p)
        return labels


def patch_training_augmentation(native_scale, p=0.5):
    """Insert TrainCorruption just before the final Format step of every TRAINING dataset.
    Validation/test datasets (augment=False) are not touched. Survives close_mosaic rebuilds."""
    from ultralytics.data.dataset import YOLODataset

    if getattr(YOLODataset, "_robust_patched", False):
        return
    orig = YOLODataset.build_transforms

    def build_transforms(self, hyp=None):
        t = orig(self, hyp)
        if self.augment:
            t.transforms.insert(len(t.transforms) - 1, TrainCorruption(native_scale, p))
        return t

    YOLODataset.build_transforms = build_transforms
    YOLODataset._robust_patched = True


# ------------------------------------------------------------------------------------------
# 2) Adaptive Smooth-or-Sharpen (AS) stem  -- the proposed module (model 3)
# ------------------------------------------------------------------------------------------
# y = x + a(x) * (G_sigma * x - x),   a(x) = tanh(g(x)) in [-1, 1], one value per pixel
#   a > 0 : move toward the smoothed image  -> suppresses noise / compression speckle
#   a < 0 : move away from it (unsharp mask) -> restores detail lost to blur
#   a = 0 : identity (initialisation, so training starts from the pretrained detector)
# g(x) is a tiny CNN that sees the image and its local high-frequency energy.

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except ImportError:  # lets the augmentation part be tested without PyTorch
    _HAS_TORCH = False

if _HAS_TORCH:
    class AdaptiveSmoothSharpenStem(nn.Module):
        def __init__(self, c=3, hidden=8, sigma=2.0):
            super().__init__()
            k = int(2 * math.ceil(3 * sigma) + 1)
            ax = torch.arange(k, dtype=torch.float32) - k // 2
            g1 = torch.exp(-ax ** 2 / (2 * sigma ** 2))
            g1 = g1 / g1.sum()
            self.register_buffer("g1", g1.view(1, 1, 1, k).repeat(c, 1, 1, 1))  # separable gaussian
            self.c, self.pad = c, k // 2
            self.gate = nn.Sequential(
                nn.Conv2d(2 * c, hidden, 3, padding=1), nn.SiLU(),
                nn.Conv2d(hidden, hidden, 3, padding=2, dilation=2, groups=hidden), nn.SiLU(),
                nn.Conv2d(hidden, 1, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)

        def smooth(self, x):
            g1 = self.g1.to(x.dtype)
            x = F.conv2d(F.pad(x, (self.pad, self.pad, 0, 0), mode="reflect"), g1, groups=self.c)
            return F.conv2d(F.pad(x, (0, 0, self.pad, self.pad), mode="reflect"), g1.transpose(2, 3), groups=self.c)

        def gate_map(self, x):
            """Per-pixel a(x) in [-1, 1]: >0 smooths, <0 sharpens. Useful for figures."""
            s = self.smooth(x)
            return torch.tanh(self.gate(torch.cat([x, (x - s).abs()], 1)))

        def forward(self, x):
            s = self.smooth(x)
            a = torch.tanh(self.gate(torch.cat([x, (x - s).abs()], 1)))
            return x + a * (s - x)

    class FixedSmoothStem(nn.Module):
        """Control for the AS-stem: the SAME operation with a fixed blend, nothing learned.
        y = x + alpha * (G_sigma * x - x). alpha=0.5, sigma=2 match what the trained AS-stem converged to
        (its gate averaged +0.48..+0.51 on every input), so this tests whether per-pixel adaptivity matters."""

        def __init__(self, c=3, sigma=2.0, alpha=0.5):
            super().__init__()
            k = int(2 * math.ceil(3 * sigma) + 1)
            ax = torch.arange(k, dtype=torch.float32) - k // 2
            g1 = torch.exp(-ax ** 2 / (2 * sigma ** 2))
            g1 = g1 / g1.sum()
            self.register_buffer("g1", g1.view(1, 1, 1, k).repeat(c, 1, 1, 1))
            self.c, self.pad, self.alpha = c, k // 2, float(alpha)

        def smooth(self, x):
            g1 = self.g1.to(x.dtype)
            x = F.conv2d(F.pad(x, (self.pad, self.pad, 0, 0), mode="reflect"), g1, groups=self.c)
            return F.conv2d(F.pad(x, (0, 0, self.pad, self.pad), mode="reflect"), g1.transpose(2, 3), groups=self.c)

        def forward(self, x):
            return x + self.alpha * (self.smooth(x) - x)

    # ---------------- conventional preprocessing filters (professor's comparison) ----------------
    # All operate on the network input (0..1 floats, 640x640 after YOLO's resize) and have no
    # learnable parameters. Kernel sizes are in input pixels; 640 px = 3.2 x the native 200 px image.

    class GaussianStem(FixedSmoothStem):
        """Plain Gaussian filter (full replacement, alpha=1), sigma=2."""

        def __init__(self, c=3, sigma=2.0):
            super().__init__(c=c, sigma=sigma, alpha=1.0)

    class MedianStem(nn.Module):
        """k x k median filter (default 5x5)."""

        def __init__(self, k=5):
            super().__init__()
            self.k = int(k)

        def forward(self, x):
            B, C, H, W = x.shape
            p = self.k // 2
            u = F.unfold(F.pad(x, (p, p, p, p), mode="reflect"), self.k)  # B, C*k*k, H*W
            u = u.view(B, C, self.k * self.k, H * W)
            return u.median(dim=2).values.view(B, C, H, W)

    class BilateralStem(nn.Module):
        """k x k bilateral filter: Gaussian in space (sigma_s, pixels) x Gaussian in intensity (sigma_c, 0..1).
        Edge-preserving: pixels across a strong intensity edge get little weight."""

        def __init__(self, k=5, sigma_s=2.0, sigma_c=0.1):
            super().__init__()
            self.k, self.sc = int(k), float(sigma_c)
            ax = torch.arange(self.k, dtype=torch.float32) - self.k // 2
            yy, xx = torch.meshgrid(ax, ax, indexing="ij")
            self.register_buffer("ws", torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma_s ** 2)).flatten())

        def forward(self, x):
            # Memory-light version: loops over the k*k neighbour offsets instead of unfolding all of them at once,
            # so memory stays at a few image-sized tensors (the unfold version ran out of GPU memory in training).
            B, C, H, W = x.shape
            p = self.k // 2
            with torch.set_grad_enabled(x.requires_grad):
                xf = x.float()
                xp = F.pad(xf, (p, p, p, p), mode="reflect")
                centre = xf.mean(1, keepdim=True)
                acc = torch.zeros_like(xf)
                wsum = torch.zeros_like(centre)
                i = 0
                for dy in range(self.k):
                    for dx in range(self.k):
                        patch = xp[:, :, dy:dy + H, dx:dx + W]
                        w = self.ws[i] * torch.exp(-((patch.mean(1, keepdim=True) - centre) ** 2) / (2 * self.sc ** 2))
                        acc += patch * w
                        wsum += w
                        i += 1
                return (acc / wsum.clamp_min(1e-8)).to(x.dtype)

    STEMS = {
        "asstem": lambda: AdaptiveSmoothSharpenStem(),
        "fixedblur": lambda: FixedSmoothStem(),
        "gauss": lambda: GaussianStem(),
        "median": lambda: MedianStem(),
        "bilateral": lambda: BilateralStem(),
    }

    class StemThenLayer(nn.Sequential):
        """Wraps YOLO layer 0 so layer indices (used by Concat/Detect 'from' links) stay unchanged."""


def wrap_stem(model, kind="asstem"):
    """Insert a stem in front of layer 0 of an ultralytics DetectionModel (in place).
    kind: 'asstem' (learned adaptive gate), 'fixedblur' (fixed half-blend Gaussian, ours),
          'gauss', 'median', 'bilateral' (conventional preprocessing filters)."""
    old = model.model[0]
    if isinstance(old, StemThenLayer):
        return model
    stem = STEMS[kind]()
    new = StemThenLayer(stem, old)
    for attr in ("f", "i", "type"):
        setattr(new, attr, getattr(old, attr))
    new.type = f"{kind}-stem+" + str(getattr(old, "type", "Conv"))
    new.np = sum(p.numel() for p in new.parameters())
    model.model[0] = new
    return model
