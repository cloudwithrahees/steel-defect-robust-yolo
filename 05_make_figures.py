"""make all paper/thesis figures and tables from the saved results.

Run from /content/steel-defect-robust-yolo after all runs are finished:
  python 05_make_figures.py --runs /content/drive/MyDrive/fyp_runs --out /content/drive/MyDrive/fyp_runs/paper_figures

Each figure is made independently: if one fails, the others are still produced and the error is printed.

Outputs (in --out)
  table_main.csv / .md        clean, mPC, rPC, seen/unseen, every corruption: mean ± std over seeds
  table_per_class.md          per-class AP50 on clean images and averaged over all corruptions
  table_efficiency.md         params, GFLOPs, latency (batch 1) per model type
  fig1_damage_examples.png    one test image under every corruption (mild / severe)
  fig2_baseline_drop.png      baseline mAP50 vs severity, one line per corruption
  fig3_class_heatmap.png      baseline per-class AP50 drop under each corruption
  fig4_model_curves.png       mAP50 vs severity, 3 models, mean ± std band, one panel per corruption
  fig5_summary_bars.png       clean / mPC / noise per model, bars = mean, dots = seeds
  fig6_stem_gate.png          what the AS-stem does: input, gate map (smooth vs sharpen), output
  fig7_detections.png         baseline vs aug vs asstem detections on noisy test images
"""
import argparse
import glob
import traceback
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS = ["baseline", "aug", "fixedblur", "asstem"]
LABEL = {"baseline": "Baseline (YOLO11n)", "aug": "+ damaged-photo training",
         "fixedblur": "+ training + fixed blur", "asstem": "+ training + learned stem (ours)"}
COLOR = {"baseline": "#7b8794", "aug": "#2f6fb0", "fixedblur": "#e09f3e", "asstem": "#d1495b"}
CORR = ["gaussian_noise", "jpeg", "motion_blur", "defocus_blur", "low_contrast", "brighter", "darker", "uneven_light"]
NICE = {"gaussian_noise": "Gaussian noise", "jpeg": "JPEG compression", "motion_blur": "Motion blur",
        "defocus_blur": "Defocus blur", "low_contrast": "Low contrast", "brighter": "Over-exposure",
        "darker": "Under-exposure", "uneven_light": "Uneven lighting"}
SEEN = {"gaussian_noise", "motion_blur"}
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "savefig.bbox": "tight"})


def run_dirs(root, model):
    """corruption folders of one model type -> {seed: folder}"""
    out = {}
    if model == "baseline":
        if (root / "corruption_baseline").exists():
            out[0] = root / "corruption_baseline"
        for s in (1, 2, 3, 4):
            if (root / f"corruption_baseline_s{s}").exists():
                out[s] = root / f"corruption_baseline_s{s}"
    else:
        for p in sorted(root.glob(f"corruption_{model}_s*")):
            out[int(p.name.rsplit("_s", 1)[1])] = p
    return out


def weight_paths(root, model):
    out = {}
    if model == "baseline":
        cand = {0: root / "baseline", **{s: root / f"baseline_s{s}" for s in (1, 2, 3, 4)}}
    else:
        cand = {int(p.name.rsplit("_s", 1)[1]): p for p in root.glob(f"{model}_s*") if p.is_dir()}
    for s, d in cand.items():
        w = d / "weights" / "best.pt"
        if w.exists():
            out[s] = w
    return out


def load_all(root):
    frames = []
    for m in MODELS:
        for s, d in run_dirs(root, m).items():
            df = pd.read_csv(d / "corruption_results.csv")
            df["model"], df["seed"] = m, s
            frames.append(df)
    if not frames:
        raise SystemExit("No corruption_* folders found under " + str(root))
    return pd.concat(frames, ignore_index=True)


def pm(series):
    s = series.dropna()
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


# ------------------------------------------------------------------------------ tables
def tables(df, out):
    rows = []
    for (m, s), g in df.groupby(["model", "seed"]):
        clean = g[g.corruption == "clean"].mAP50.iloc[0]
        c = g[g.corruption != "clean"]
        r = {"model": m, "seed": s, "clean": clean, "mPC": c.mAP50.mean(),
             "seen": c[c.corruption.isin(SEEN)].mAP50.mean(), "unseen": c[~c.corruption.isin(SEEN)].mAP50.mean(),
             "clean_mAP50_95": g[g.corruption == "clean"].mAP50_95.iloc[0], "mPC_mAP50_95": c.mAP50_95.mean()}
        r["rPC_%"] = 100 * r["mPC"] / clean
        for k in CORR:
            r[k] = c[c.corruption == k].mAP50.mean()
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(out / "table_per_seed.csv", index=False)
    cols = ["clean", "clean_mAP50_95", "mPC", "mPC_mAP50_95", "rPC_%", "seen", "unseen"] + CORR
    present = [m for m in MODELS if m in set(per.model)]
    tab = pd.DataFrame({m: {c: pm(per[per.model == m][c]) for c in cols} for m in present}).T
    tab.insert(0, "seeds", [int((per.model == m).sum()) for m in present])
    tab.index = [LABEL[m] for m in present]
    tab.to_csv(out / "table_main.csv")

    # per-class
    pc = [f"AP50_{c}" for c in CLASSES if f"AP50_{c}" in df.columns]
    clean = df[df.corruption == "clean"].groupby("model")[pc].mean().reindex(present)
    corr = df[df.corruption != "clean"].groupby("model")[pc].mean().reindex(present)
    for t in (clean, corr):
        t.columns = [c.replace("AP50_", "") for c in t.columns]
        t.index = [LABEL[m] for m in t.index]

    with open(out / "table_main.md", "w") as f:
        f.write("# Main results (mAP50 unless stated; mean ± std over seeds)\n\n"
                "mPC = mean over 8 corruptions × 3 severities; rPC = mPC / clean. "
                "seen = corruptions used in training augmentation (noise, motion blur); unseen = the other 6.\n\n")
        f.write(tab.to_markdown() + "\n")
    with open(out / "table_per_class.md", "w") as f:
        f.write("# Per-class AP50 on clean test images (mean over seeds)\n\n" + clean.round(3).to_markdown() + "\n\n")
        f.write("# Per-class AP50 averaged over all corruptions (mean over seeds)\n\n" + corr.round(3).to_markdown() + "\n")
    return per


# ------------------------------------------------------------------------------ figures
def fig_damage_examples(root, data, out):
    import cv2
    import importlib.util
    spec = importlib.util.spec_from_file_location("cb", Path(__file__).parent / "02_corruption_benchmark.py")
    cb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cb)
    tests = (Path(data) / "test.txt").read_text().split()
    pick = next(p for p in tests if Path(p).stem.startswith("crazing"))
    img = cv2.imread(pick, cv2.IMREAD_GRAYSCALE)
    fig, axs = plt.subplots(2, 9, figsize=(16, 4.2))
    for r, sev in enumerate((1, 3)):
        axs[r, 0].imshow(img, cmap="gray", vmin=0, vmax=255)
        axs[r, 0].set_title("clean" if r == 0 else "", fontsize=9)
        for j, k in enumerate(CORR, 1):
            axs[r, j].imshow(cb.corrupt(img, k, sev, Path(pick).stem), cmap="gray", vmin=0, vmax=255)
            if r == 0:
                axs[r, j].set_title(NICE[k], fontsize=9)
        axs[r, 0].set_ylabel("mild" if sev == 1 else "severe", fontsize=10)
    for a in axs.flat:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    plt.suptitle(f"Test image {Path(pick).stem} under each corruption (top: severity 1, bottom: severity 3)")
    plt.savefig(out / "fig1_damage_examples.png", dpi=200); plt.close()


def fig_baseline_drop(df, out):
    b = df[df.model == "baseline"]
    clean = b[b.corruption == "clean"].mAP50.mean()
    order = sorted(CORR, key=lambda k: b[b.corruption == k].mAP50.mean())
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    cmap = plt.get_cmap("tab10")
    ends = {}
    for i, k in enumerate(order):
        cur = b[b.corruption == k].groupby("severity").mAP50.mean()
        ax.plot([0, 1, 2, 3], [clean] + list(cur.values), marker="o", color=cmap(i), label=NICE[k])
        ends[k] = (cur.values[-1], cmap(i))
    placed = []  # spread label positions so none overlap (min gap 0.042)
    for k, (y, col) in sorted(ends.items(), key=lambda kv: kv[1][0]):
        ly = max(y, placed[-1] + 0.042) if placed else y
        placed.append(ly)
        ax.annotate(NICE[k], (3, y), xytext=(3.12, ly), textcoords="data", va="center", fontsize=8, color=col,
                    arrowprops=dict(arrowstyle="-", color=col, lw=.5) if abs(ly - y) > .005 else None)
    ax.set_xticks([0, 1, 2, 3], ["clean", "mild", "moderate", "severe"])
    ax.set_xlim(-0.1, 3.9); ax.set_ylim(0, 0.85); ax.set_ylabel("mAP50 (test set)")
    ax.set_title("Baseline YOLO11n: accuracy collapses under fine-detail damage, not lighting changes")
    plt.savefig(out / "fig2_baseline_drop.png", dpi=200); plt.close()


def fig_class_heatmap(df, out):
    b = df[df.model == "baseline"]
    clean = b[b.corruption == "clean"][[f"AP50_{c}" for c in CLASSES]].mean()
    drop = pd.DataFrame({k: 100 * (clean.values - b[b.corruption == k][[f"AP50_{c}" for c in CLASSES]].mean().values)
                         for k in CORR}, index=CLASSES).T
    drop = drop.loc[drop.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    im = ax.imshow(drop.values, cmap="Reds", vmin=0, vmax=max(1, np.nanmax(drop.values)))
    ax.set_xticks(range(len(CLASSES)), [c.replace("_", " ") for c in CLASSES], rotation=25, ha="right")
    ax.set_yticks(range(len(drop)), [NICE[k] for k in drop.index]); ax.grid(False)
    for i in range(drop.shape[0]):
        for j in range(drop.shape[1]):
            v = drop.values[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 40 else "black")
    plt.colorbar(im, label="AP50 drop vs clean (percentage points)")
    ax.set_title("Baseline: which defect types suffer under which damage (mean over severities)")
    plt.savefig(out / "fig3_class_heatmap.png", dpi=200); plt.close()


def fig_model_curves(df, out):
    present = [m for m in MODELS if m in set(df.model)]
    fig, axs = plt.subplots(2, 4, figsize=(15, 6.6), sharey=True)
    for ax, k in zip(axs.flat, CORR):
        for m in present:
            g = df[df.model == m]
            per_seed = []
            for s, gs in g.groupby("seed"):
                clean = gs[gs.corruption == "clean"].mAP50.iloc[0]
                cur = gs[gs.corruption == k].sort_values("severity").mAP50.values
                per_seed.append([clean, *cur])
            a = np.array(per_seed)
            mu, sd = a.mean(0), (a.std(0, ddof=1) if len(a) > 1 else np.zeros(a.shape[1]))
            ax.plot(range(4), mu, marker="o", color=COLOR[m], label=LABEL[m])
            ax.fill_between(range(4), mu - sd, mu + sd, color=COLOR[m], alpha=.18, lw=0)
        ax.set_title(NICE[k] + ("  (seen in training)" if k in SEEN else "  (unseen)"), fontsize=10)
        ax.set_xticks(range(4), ["clean", "1", "2", "3"]); ax.set_ylim(0, 0.85)
    axs[0, 0].set_ylabel("mAP50"); axs[1, 0].set_ylabel("mAP50")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -0.02))
    plt.suptitle("mAP50 vs corruption severity (line = mean over seeds, band = ± 1 std)")
    plt.tight_layout(rect=(0, 0.04, 1, 1))
    plt.savefig(out / "fig4_model_curves.png", dpi=200); plt.close()


def fig_summary_bars(per, out):
    present = [m for m in MODELS if m in set(per.model)]
    metrics = [("clean", "Clean images"), ("mPC", "Mean over all corruptions (mPC)"), ("gaussian_noise", "Gaussian noise")]
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (col, title) in zip(axs, metrics):
        for i, m in enumerate(present):
            v = per[per.model == m][col].values
            ax.bar(i, v.mean(), color=COLOR[m], alpha=.85, width=.65)
            ax.scatter(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, color="black", s=14, zorder=3)
            ax.text(i, v.mean() + .015, f"{v.mean():.3f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(present)), [LABEL[m].replace(" + ", "\n+ ") for m in present], fontsize=8)
        ax.set_title(title); ax.set_ylim(0, 0.9)
    axs[0].set_ylabel("mAP50")
    plt.suptitle("Bars = mean over seeds, dots = individual seeds")
    plt.tight_layout(); plt.savefig(out / "fig5_summary_bars.png", dpi=200); plt.close()


def _prep(img_bgr, imgsz=640):
    import cv2
    import torch
    x = cv2.resize(img_bgr, (imgsz, imgsz))[:, :, ::-1].astype(np.float32) / 255.0
    return torch.from_numpy(x.copy()).permute(2, 0, 1)[None]


def fig_stem_gate(root, data, out):
    import cv2
    import importlib.util
    import sys
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    import robustlib  # noqa: F401  (needed to unpickle the stem)
    from ultralytics import YOLO
    spec = importlib.util.spec_from_file_location("cb", Path(__file__).parent / "02_corruption_benchmark.py")
    cb = importlib.util.module_from_spec(spec); spec.loader.exec_module(cb)
    w = weight_paths(root, "asstem")
    if not w:
        raise RuntimeError("no asstem weights found")
    net = YOLO(str(w[min(w)])).model.float().eval()
    stem = net.model[0][0]
    tests = (Path(data) / "test.txt").read_text().split()
    pick = next(p for p in tests if Path(p).stem.startswith("crazing"))
    grey = cv2.imread(pick, cv2.IMREAD_GRAYSCALE)
    cases = [("clean", grey), ("noise (moderate)", cb.corrupt(grey, "gaussian_noise", 2, Path(pick).stem)),
             ("motion blur (moderate)", cb.corrupt(grey, "motion_blur", 2, Path(pick).stem))]
    fig, axs = plt.subplots(3, 3, figsize=(10, 10))
    for r, (name, g) in enumerate(cases):
        x = _prep(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
        with torch.no_grad():
            a = stem.gate_map(x)[0, 0].numpy()
            y = stem(x)[0].permute(1, 2, 0).numpy().clip(0, 1)
        axs[r, 0].imshow(x[0].permute(1, 2, 0).numpy(), cmap="gray"); axs[r, 0].set_title(f"input: {name}", fontsize=9)
        im = axs[r, 1].imshow(a, cmap="RdBu_r", vmin=-1, vmax=1)
        axs[r, 1].set_title(f"gate a(x): mean {a.mean():+.2f}  (red = smooth, blue = sharpen)", fontsize=9)
        axs[r, 2].imshow(y, cmap="gray"); axs[r, 2].set_title("stem output (what YOLO sees)", fontsize=9)
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    fig.colorbar(im, ax=axs[:, 1], fraction=.046, pad=.02)
    plt.suptitle("What the Adaptive Smooth-or-Sharpen stem does (trained AS-stem model)")
    plt.savefig(out / "fig6_stem_gate.png", dpi=170); plt.close()


def fig_detections(root, data, out, conf=0.25):
    import cv2
    import importlib.util
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    import robustlib  # noqa: F401
    from ultralytics import YOLO
    spec = importlib.util.spec_from_file_location("cb", Path(__file__).parent / "02_corruption_benchmark.py")
    cb = importlib.util.module_from_spec(spec); spec.loader.exec_module(cb)
    present = [m for m in MODELS if weight_paths(root, m)]
    models = {m: YOLO(str(weight_paths(root, m)[min(weight_paths(root, m))])) for m in present}
    tests = (Path(data) / "test.txt").read_text().split()
    picks = []
    for c in ("crazing", "rolled-in_scale", "inclusion"):
        picks.append(next(p for p in tests if Path(p).stem.startswith(c)))
    fig, axs = plt.subplots(len(picks), len(present) + 1, figsize=(3.4 * (len(present) + 1), 3.4 * len(picks)))
    for r, p in enumerate(picks):
        stem = Path(p).stem
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        noisy = cb.corrupt(g, "gaussian_noise", 1, stem)
        bgr = cv2.cvtColor(noisy, cv2.COLOR_GRAY2BGR)
        H, W = g.shape
        lab = Path(data) / "labels" / f"{stem}.txt"
        gts = [list(map(float, l.split())) for l in lab.read_text().splitlines() if l.strip()] if lab.exists() else []
        axs[r, 0].imshow(noisy, cmap="gray", vmin=0, vmax=255)
        for c, xc, yc, w, h in gts:
            axs[r, 0].add_patch(plt.Rectangle(((xc - w / 2) * W, (yc - h / 2) * H), w * W, h * H, fill=False,
                                              ec="lime", lw=2.8))
        axs[r, 0].set_title(f"{stem} + mild noise\nground truth ({len(gts)})", fontsize=9)
        for j, m in enumerate(present, 1):
            res = models[m].predict(bgr, imgsz=640, conf=conf, verbose=False)[0]
            axs[r, j].imshow(noisy, cmap="gray", vmin=0, vmax=255)
            n = 0
            for (x1, y1, x2, y2), cl, sc in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                                res.boxes.conf.cpu().numpy()):
                axs[r, j].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=COLOR[m], lw=2.8))
                n += 1
            axs[r, j].set_title(f"{LABEL[m]}\n{n} detections (conf ≥ {conf})", fontsize=9)
    for ax in axs.flat:
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    plt.suptitle("Detections on noisy test images (seed-0 model of each type)")
    plt.tight_layout(); plt.savefig(out / "fig7_detections.png", dpi=170); plt.close()


def table_efficiency(root, out, imgsz=640):
    import copy
    import sys
    import time
    import torch
    sys.path.insert(0, str(Path(__file__).parent))
    import robustlib  # noqa: F401
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = []
    for m in MODELS:
        w = weight_paths(root, m)
        if not w:
            continue
        net = YOLO(str(w[min(w)])).model.float().eval()
        params = sum(p.numel() for p in net.parameters())
        gf = get_flops(net, imgsz)
        n2 = copy.deepcopy(net).to(dev)
        x = torch.zeros(1, 3, imgsz, imgsz, device=dev)
        with torch.no_grad():
            for _ in range(30):
                n2(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(200):
                n2(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        ms = (time.perf_counter() - t) / 200 * 1000
        rows.append({"model": LABEL[m], "params": f"{params:,}", "GFLOPs": round(gf, 2),
                     f"latency ms (bs1, fp32, {dev.type})": round(ms, 2), "FPS": round(1000 / ms)})
    t = pd.DataFrame(rows)
    (out / "table_efficiency.md").write_text("# Model cost\n\n" + t.to_markdown(index=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/content/drive/MyDrive/fyp_runs")
    ap.add_argument("--data", default="data/neu_yolo")
    ap.add_argument("--out", default="/content/drive/MyDrive/fyp_runs/paper_figures")
    ap.add_argument("--skip-models", action="store_true", help="only tables/plots from CSVs (no model loading)")
    a = ap.parse_args()
    root, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_all(root)
    print("runs found:", df.groupby("model").seed.unique().to_dict())

    per_holder = {}

    def _tables():
        per_holder["per"] = tables(df, out)
    jobs = [("tables", _tables),
            ("fig2 baseline drop", lambda: fig_baseline_drop(df, out)),
            ("fig3 class heatmap", lambda: fig_class_heatmap(df, out)),
            ("fig4 model curves", lambda: fig_model_curves(df, out)),
            ("fig5 summary bars", lambda: fig_summary_bars(per_holder["per"], out)),
            ("fig1 damage examples", lambda: fig_damage_examples(root, a.data, out))]
    if not a.skip_models:
        jobs += [("fig6 stem gate", lambda: fig_stem_gate(root, a.data, out)),
                 ("fig7 detections", lambda: fig_detections(root, a.data, out)),
                 ("efficiency table", lambda: table_efficiency(root, out))]
    ok = 0
    for name, fn in jobs:
        try:
            fn()
            ok += 1
            print(f"[ok]   {name}")
        except Exception:
            print(f"[FAIL] {name}")
            traceback.print_exc()
    print(f"\n{ok}/{len(jobs)} done. Files in {out}")
    print((out / "table_main.md").read_text() if (out / "table_main.md").exists() else "")


if __name__ == "__main__":
    main()
