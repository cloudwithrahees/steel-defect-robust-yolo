"""Corruption robustness benchmark for a trained YOLO model on the NEU-DET test split.

For every corruption type and severity level, a corrupted copy of the TEST images is written
(labels are copied unchanged), the model is evaluated on it, and the accuracy drop vs. clean
images is recorded. The original test images are never modified.

Corruptions (3 severities each: 1 = mild, 2 = moderate, 3 = severe):
  gaussian_noise   additive Gaussian sensor noise, sigma = 8 / 16 / 32 grey levels
  motion_blur      horizontal motion blur (strip moving under the camera), length 5 / 9 / 15 px
  defocus_blur     out-of-focus disk blur, radius 1 / 2 / 3 px
  darker           under-exposure, intensity x 0.7 / 0.5 / 0.3
  brighter         over-exposure, gamma 0.7 / 0.5 / 0.35 (lifts dark pixels, compresses highlights)
  low_contrast     contrast around the image mean x 0.7 / 0.5 / 0.3
  uneven_light     linear illumination gradient in a random direction, strength 0.3 / 0.5 / 0.7
  jpeg             JPEG compression, quality 30 / 15 / 8
Severity values are pixel-level choices made for this study (images are 200x200 grey, 0-255);
state them in the paper.

Usage (Colab, from /content/steel-defect-robust-yolo):
  python 02_corruption_benchmark.py --model /content/drive/MyDrive/fyp_runs/baseline/weights/best.pt \
      --out /content/drive/MyDrive/fyp_runs/corruption_baseline
Optional: --corruptions gaussian_noise motion_blur   --severities 1 3   --dry-run (build images only)
"""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

SEVERITY = {
    "gaussian_noise": [8, 16, 32],
    "motion_blur": [5, 9, 15],
    "defocus_blur": [1, 2, 3],
    "darker": [0.7, 0.5, 0.3],
    "brighter": [0.7, 0.5, 0.35],
    "low_contrast": [0.7, 0.5, 0.3],
    "uneven_light": [0.3, 0.5, 0.7],
    "jpeg": [30, 15, 8],
}


def _rng(stem, name, sev):
    h = hashlib.md5(f"{stem}|{name}|{sev}".encode()).hexdigest()
    return np.random.default_rng(int(h[:8], 16))


def corrupt(img, name, sev, stem):
    """img: uint8 HxW (grey) or HxWx3. Returns uint8 of same shape."""
    v = SEVERITY[name][sev - 1]
    x = img.astype(np.float32)
    if name == "gaussian_noise":
        x = x + _rng(stem, name, sev).normal(0, v, size=x.shape)
    elif name == "motion_blur":
        k = np.zeros((v, v), np.float32)
        k[v // 2, :] = 1.0 / v
        x = cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    elif name == "defocus_blur":
        r = v
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        k = ((xx ** 2 + yy ** 2) <= r ** 2 + 0.5).astype(np.float32)
        x = cv2.filter2D(x, -1, k / k.sum(), borderType=cv2.BORDER_REFLECT)
    elif name == "darker":
        x = x * v
    elif name == "brighter":
        x = 255.0 * (x / 255.0) ** v
    elif name == "low_contrast":
        m = x.mean()
        x = (x - m) * v + m
    elif name == "uneven_light":
        H, W = x.shape[:2]
        ang = _rng(stem, name, sev).uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        proj = (xx - W / 2) * np.cos(ang) + (yy - H / 2) * np.sin(ang)
        proj = (proj - proj.min()) / (proj.max() - proj.min() + 1e-9)  # 0..1 across the image
        gain = 1.0 - v * proj
        x = x * (gain[..., None] if x.ndim == 3 else gain)
    elif name == "jpeg":
        ok, enc = cv2.imencode(".jpg", np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, int(v)])
        x = cv2.imdecode(enc, cv2.IMREAD_UNCHANGED).astype(np.float32)
    else:
        raise ValueError(name)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def build_set(test_paths, label_dir, dst, name, sev):
    """Write corrupted images (PNG, lossless) + copied labels. name='clean' re-saves unchanged."""
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    for p in test_paths:
        p = Path(p)
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(p)
        out = img if name == "clean" else corrupt(img, name, sev, p.stem)
        cv2.imwrite(str(dst / "images" / f"{p.stem}.png"), out)
        lab = label_dir / f"{p.stem}.txt"
        if lab.exists():
            shutil.copy2(lab, dst / "labels" / f"{p.stem}.txt")
        else:
            (dst / "labels" / f"{p.stem}.txt").write_text("")
    yaml = dst / "data.yaml"
    yaml.write_text(f"path: {dst.resolve()}\ntrain: images\nval: images\nnc: {len(CLASSES)}\nnames:\n"
                    + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    return yaml


def evaluate(model, yaml, imgsz, work, tag):
    m = model.val(data=str(yaml), split="val", imgsz=imgsz, batch=16, conf=0.001, iou=0.7, plots=False,
                  verbose=False, project=str(work / "_val"), name=tag, exist_ok=True)
    b = m.box
    row = {"mAP50": float(b.map50), "mAP50_95": float(b.map), "P": float(b.mp), "R": float(b.mr)}
    for k, v in getattr(m, "speed", {}).items():  # ms per image: preprocess / inference / postprocess (NMS)
        row[f"ms_{k}"] = float(v)
    for j, ci in enumerate(b.ap_class_index):
        c = CLASSES[int(ci)]
        row[f"AP50_{c}"] = float(b.ap50[j])
        row[f"R_{c}"] = float(b.r[j])
    return row


def sample_grid(test_paths, out_png, corruptions, per_class=True):
    """One example image (first test image of a class) under every corruption x severity."""
    stems = {}
    for p in test_paths:
        c = next((c for c in CLASSES if Path(p).stem.startswith(c)), None)
        if c and c not in stems:
            stems[c] = p
    picks = [stems[c] for c in ["crazing", "rolled-in_scale", "scratches"] if c in stems] or test_paths[:3]
    tiles_rows = []
    for p in picks:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        row = [img]
        for name in corruptions:
            for s in (1, 3):
                row.append(corrupt(img, name, s, Path(p).stem))
        tiles_rows.append(np.concatenate([np.pad(t, 3, constant_values=255) for t in row], 1))
    grid = np.concatenate(tiles_rows, 0)
    header = np.full((28, grid.shape[1]), 255, np.uint8)
    w = img.shape[1] + 6
    labels = ["clean"] + [f"{n[:10]} s{s}" for n in corruptions for s in (1, 3)]
    for i, t in enumerate(labels):
        cv2.putText(header, t, (i * w + 4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.38, 0, 1, cv2.LINE_AA)
    cv2.imwrite(str(out_png), np.concatenate([header, grid], 0))


def report(rows, out):
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(rows)
    df.to_csv(out / "corruption_results.csv", index=False)
    clean = df[df.corruption == "clean"].iloc[0]
    cor = df[df.corruption != "clean"].copy()
    for m in ["mAP50", "mAP50_95"]:
        cor[f"drop_{m}_pp"] = 100 * (clean[m] - cor[m])
        cor[f"rel_drop_{m}_%"] = 100 * (clean[m] - cor[m]) / clean[m]
    cor.to_csv(out / "corruption_drops.csv", index=False)

    summ = cor.groupby("corruption").agg(
        mean_mAP50=("mAP50", "mean"), worst_mAP50=("mAP50", "min"),
        mean_drop_mAP50_pp=("drop_mAP50_pp", "mean"), mean_rel_drop_mAP50_pct=("rel_drop_mAP50_%", "mean"),
        mean_mAP50_95=("mAP50_95", "mean"), mean_drop_mAP50_95_pp=("drop_mAP50_95_pp", "mean"),
    ).sort_values("mean_drop_mAP50_pp", ascending=False)
    summ.to_csv(out / "corruption_summary.csv")

    pcols = [c for c in df.columns if c.startswith("AP50_")]
    cls_drop = pd.DataFrame({c.replace("AP50_", ""): 100 * (clean[c] - cor.groupby("corruption")[c].mean())
                             for c in pcols}).loc[summ.index]
    cls_drop.to_csv(out / "per_class_drop_pp.csv")

    # mPC / rPC style summary (mean performance under corruption, relative to clean)
    mpc = cor.mAP50.mean()
    with open(out / "corruption_report.md", "w") as f:
        f.write("# Corruption robustness — baseline\n\n")
        f.write(f"Clean test mAP50 = {clean.mAP50:.3f}, mAP50-95 = {clean.mAP50_95:.3f}\n\n")
        f.write(f"Mean mAP50 over all corruptions & severities (mPC) = {mpc:.3f}; "
                f"relative to clean (rPC) = {100 * mpc / clean.mAP50:.1f}%\n\n")
        f.write("## Ranked by mean mAP50 drop (percentage points)\n\n" + summ.round(3).to_markdown() + "\n\n")
        f.write("## Per-class AP50 drop (pp, mean over severities)\n\n" + cls_drop.round(1).to_markdown() + "\n\n")
        f.write("## All results\n\n" + df.round(3).to_markdown(index=False) + "\n")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for name, g in cor.groupby("corruption"):
        g = g.sort_values("severity")
        for i, m in enumerate(["mAP50", "mAP50_95"]):
            ax[i].plot([0] + g.severity.tolist(), [clean[m]] + g[m].tolist(), marker="o", label=name)
    for i, m in enumerate(["mAP50", "mAP50_95"]):
        ax[i].set_xticks([0, 1, 2, 3], ["clean", "mild", "moderate", "severe"])
        ax[i].set_ylabel(m); ax[i].set_title(f"{m} vs corruption severity"); ax[i].grid(alpha=.3)
    ax[1].legend(fontsize=8, loc="lower left")
    plt.tight_layout(); plt.savefig(out / "corruption_curves.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(1.1 * len(cls_drop.columns) + 3, 0.45 * len(cls_drop) + 1.5))
    im = ax.imshow(cls_drop.values, cmap="Reds", vmin=0)
    ax.set_xticks(range(len(cls_drop.columns)), cls_drop.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(cls_drop.index)), cls_drop.index)
    for i in range(cls_drop.shape[0]):
        for j in range(cls_drop.shape[1]):
            ax.text(j, i, f"{cls_drop.values[i, j]:.0f}", ha="center", va="center", fontsize=8)
    plt.colorbar(im, label="AP50 drop (pp)"); ax.set_title("Which defect types suffer under which corruption")
    plt.tight_layout(); plt.savefig(out / "per_class_drop_heatmap.png", dpi=150); plt.close()
    print((out / "corruption_report.md").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=False)
    ap.add_argument("--data", default="data/neu_yolo")
    ap.add_argument("--out", default="results/corruption")
    ap.add_argument("--work", default="/content/corrupt_sets", help="where corrupted images go (temporary)")
    ap.add_argument("--corruptions", nargs="*", default=list(SEVERITY))
    ap.add_argument("--severities", nargs="*", type=int, default=[1, 2, 3])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--dry-run", action="store_true", help="only build images + sample grid")
    ap.add_argument("--stem", default=None, choices=["fixedblur", "gauss", "median", "bilateral"],
                    help="TEST-TIME ONLY: put this filter in front of an already-trained model (no retraining)")
    a = ap.parse_args()

    data, out, work = Path(a.data), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    test_paths = [p for p in (data / "test.txt").read_text().split() if p]
    label_dir = data / "labels"
    print(f"{len(test_paths)} test images; corruptions={a.corruptions}; severities={a.severities}")
    sample_grid(test_paths, out / "corruption_examples.png", a.corruptions)

    model = None
    if not a.dry_run:
        from ultralytics import YOLO
        model = YOLO(a.model)
        if a.stem:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import robustlib
            robustlib.wrap_stem(model.model, a.stem)
            print(f"test-time filter added: {a.stem} -> {type(model.model.model[0]).__name__}")

    jobs = [("clean", 0)] + [(n, s) for n in a.corruptions for s in a.severities]
    rows, t0 = [], time.time()
    for name, sev in jobs:
        tag = "clean" if name == "clean" else f"{name}_s{sev}"
        dst = work / tag
        if dst.exists():
            shutil.rmtree(dst)
        yaml = build_set(test_paths, label_dir, dst, name, sev)
        row = {"corruption": name, "severity": sev,
               "param": None if name == "clean" else SEVERITY[name][sev - 1]}
        if model is not None:
            row.update(evaluate(model, yaml, a.imgsz, work, tag))
            print(f"[{time.time() - t0:5.0f}s] {tag:20s} mAP50={row['mAP50']:.3f}  mAP50-95={row['mAP50_95']:.3f}")
        rows.append(row)
        if model is not None:
            shutil.rmtree(dst)  # keep disk small; images can be rebuilt deterministically
    (out / "severity_settings.json").write_text(json.dumps(SEVERITY, indent=2))
    if model is not None:
        report(rows, out)
    print(f"Done. Results in {out}")


if __name__ == "__main__":
    main()
