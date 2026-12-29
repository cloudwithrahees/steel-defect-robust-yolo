"""Train the robust models.

  aug     : YOLO11n + training-time corruption augmentation (noise + motion blur only)  -> model 2
  asstem  : same augmentation + Adaptive Smooth-or-Sharpen input stem                 -> model 3

Everything else is identical to the baseline (yolo11n.pt start, 100 epochs, imgsz 640, default
hyper-parameters, same data split), so differences come only from augmentation / the stem.

Usage (Colab, from /content/steel-defect-robust-yolo):
  python 03_train_robust.py --check                         # 1-2 min self-test, run this first
  python 03_train_robust.py --variant aug    --seeds 0
  python 03_train_robust.py --variant asstem --seeds 0
  python 03_train_robust.py --variant fixedblur --seeds 0 1 2   # control: same smoothing, fixed, no learning

Comparison variants (all with the same damaged-photo training as 'aug'):
  --variant gauss | median | bilateral       conventional preprocessing filter before YOLO
  --variant base                             no damaged-photo training, no filter (= plain baseline)
  --arch yolov8n | yolo11s                   other detectors (default yolo11n)
  python 03_train_robust.py --check-stems     10-second check of all filter stems
Run names: yolo11n keeps the old names (fixedblur_s0 ...); other archs get a prefix (yolov8n_fixedblur_s0).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robustlib  # noqa: E402

NATIVE = 200  # NEU-DET image size


STEM_VARIANTS = ["asstem", "fixedblur", "gauss", "median", "bilateral"]
ARCH_WEIGHTS = {"yolo11n": "yolo11n.pt", "yolov8n": "yolov8n.pt", "yolo11s": "yolo11s.pt"}


def make_trainer(stem_kind, native_scale, p, augment=True):
    from ultralytics.models.yolo.detect import DetectionTrainer

    if augment:
        robustlib.patch_training_augmentation(native_scale, p)

    class RobustTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            if stem_kind:
                robustlib.wrap_stem(model, stem_kind)
            return model

    return RobustTrainer


def run_name(arch, variant, seed):
    if arch == "yolo11n":
        if variant == "base":
            return "baseline" if seed == 0 else f"baseline_s{seed}"
        return f"{variant}_s{seed}"
    return f"{arch}_{variant}_s{seed}"


def train(variant, seed, a):
    from ultralytics import YOLO
    stem = variant if variant in STEM_VARIANTS else None
    trainer = make_trainer(stem, a.imgsz / NATIVE, a.p, augment=(variant != "base"))
    name = run_name(a.arch, variant, seed)
    t0 = time.time()
    YOLO(ARCH_WEIGHTS[a.arch]).train(data=a.data, trainer=trainer, epochs=a.epochs, imgsz=a.imgsz, seed=seed,
                             project=a.project, name=name, exist_ok=True, **a.extra)
    print(f"{name} finished in {(time.time() - t0) / 60:.1f} min -> {a.project}/{name}/weights/best.pt")


def check_stems():
    """Fast check of every filter stem: runs, keeps shape, removes noise, leaves flat images alone."""
    import torch
    torch.manual_seed(0)
    clean = torch.full((2, 3, 64, 64), 0.5)
    clean[:, :, 20:44, 20:44] = 0.2  # a dark square 'defect'
    noisy = (clean + 0.08 * torch.randn_like(clean)).clamp(0, 1)
    ok = True
    for kind, make in robustlib.STEMS.items():
        st = make().eval()
        with torch.no_grad():
            y = st(noisy)
            flat = st(torch.full((1, 3, 32, 32), 0.4))
        err_in = (noisy - clean).abs().mean().item()
        err_out = (y - clean).abs().mean().item()
        good = y.shape == noisy.shape and torch.isfinite(y).all().item() and (flat - 0.4).abs().max().item() < 1e-4
        if kind != "asstem":  # asstem is identity before training
            good = good and err_out < err_in
        print(f"  {kind:10s} shape ok={y.shape == noisy.shape}  noise error {err_in:.4f} -> {err_out:.4f}  "
              f"params={sum(p.numel() for p in st.parameters())}  {'OK' if good else 'PROBLEM'}")
        ok &= bool(good)
    if torch.cuda.is_available():
        x = torch.rand(16, 3, 640, 640, device="cuda", dtype=torch.half)
        for kind in ("median", "bilateral"):
            st = robustlib.STEMS[kind]().cuda()
            with torch.no_grad():
                st(x)
            print(f"  {kind:10s} batch-16 640px on GPU: OK, peak memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print("STEM CHECK PASSED" if ok else "STEM CHECK FAILED - send the output to Claude")


def check(a):
    """Self-test: identity at init, params/FLOPs, checkpoint round-trip, augmentation preview, 1-epoch run."""
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops

    ok = True
    base = DetectionModel("yolo11n.yaml", nc=6, verbose=False)
    base.load(YOLO("yolo11n.pt").model)
    base.eval()
    import copy
    stem = copy.deepcopy(base)  # identical weights, so outputs must match before training
    robustlib.wrap_stem(stem)
    stem.eval()
    x = torch.rand(1, 3, a.imgsz, a.imgsz)
    with torch.no_grad():
        yb, ys = base(x), stem(x)
    yb, ys = (yb[0] if isinstance(yb, (list, tuple)) else yb), (ys[0] if isinstance(ys, (list, tuple)) else ys)
    same = torch.allclose(yb, ys, atol=1e-5)
    print(f"[1] stem is identity at initialisation: {same}")
    ok &= same
    pb, ps = sum(p.numel() for p in base.parameters()), sum(p.numel() for p in stem.parameters())
    fb, fs = get_flops(base, a.imgsz), get_flops(stem, a.imgsz)
    print(f"[2] params {pb:,} -> {ps:,} (+{ps - pb:,});  GFLOPs {fb:.2f} -> {fs:.2f} (+{100 * (fs / fb - 1):.1f}%)")
    tmp = Path("/content/_stem_check.pt") if Path("/content").exists() else Path("_stem_check.pt")
    torch.save({"model": stem}, tmp)
    back = torch.load(tmp, weights_only=False)["model"]
    print(f"[3] checkpoint save/load works: {type(back.model[0]).__name__}")
    tmp.unlink()

    data_dir = Path(a.data).parent
    imgs = [p for p in (data_dir / "train.txt").read_text().split()[:4]]
    rng = np.random.default_rng(0)
    rows = []
    for p in imgs:
        im = cv2.resize(cv2.imread(p), (a.imgsz, a.imgsz))
        outs = [im]
        for _ in range(4):
            o, _ = robustlib.corrupt_train_image(im, rng, a.imgsz / NATIVE, p=1.0)
            outs.append(o)
        rows.append(np.concatenate([cv2.resize(o, (256, 256)) for o in outs], 1))
    out_png = Path(a.project) / "train_augmentation_preview.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), np.concatenate(rows, 0))
    print(f"[4] augmentation preview saved: {out_png}  (first column = original)")

    print("[5] 1-epoch mini training of the AS-stem model on 10% of the data ...")
    trainer = make_trainer("asstem", a.imgsz / NATIVE, a.p)
    YOLO("yolo11n.pt").train(data=a.data, trainer=trainer, epochs=1, imgsz=a.imgsz, fraction=0.1, seed=0,
                             project="/content/_check_runs", name="asstem", exist_ok=True, plots=False,
                             verbose=False)
    m = YOLO("/content/_check_runs/asstem/weights/last.pt")
    has_stem = type(m.model.model[0]).__name__ == "StemThenLayer"
    r = m.val(data=a.data, split="test", imgsz=a.imgsz, plots=False, verbose=False,
              project="/content/_check_runs", name="val", exist_ok=True)
    print(f"[5] trained checkpoint reloads with stem: {has_stem}; test mAP50 after 1 short epoch: "
          f"{r.box.map50:.3f} (low is expected)")
    ok &= has_stem
    print("\nSELF-CHECK PASSED" if ok else "\nSELF-CHECK FAILED - send the output to Claude")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["base", "aug"] + STEM_VARIANTS)
    ap.add_argument("--arch", choices=list(ARCH_WEIGHTS), default="yolo11n")
    ap.add_argument("--check-stems", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--data", default="data/neu_yolo/neu_det.yaml")
    ap.add_argument("--project", default="/content/drive/MyDrive/fyp_runs")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--p", type=float, default=0.5, help="probability a training image is corrupted")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    a.extra = {}
    if a.check_stems:
        return check_stems()
    if a.check:
        return check(a)
    if not a.variant:
        ap.error("--variant is required")
    for s in a.seeds:
        train(a.variant, s, a)


if __name__ == "__main__":
    main()
