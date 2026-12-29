"""Compare corruption-benchmark results of several models (output of 02_corruption_benchmark.py).

Usage:
  python 04_compare_robustness.py \
     --runs baseline=/content/drive/MyDrive/fyp_runs/corruption_baseline \
            aug=/content/drive/MyDrive/fyp_runs/corruption_aug_s0 \
            asstem=/content/drive/MyDrive/fyp_runs/corruption_asstem_s0 \
     --out /content/drive/MyDrive/fyp_runs/compare
Several seeds of the same model: give them the same label, e.g. aug=.../corruption_aug_s0 aug=.../corruption_aug_s1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SEEN = ["gaussian_noise", "motion_blur"]          # used in training augmentation
UNSEEN = ["defocus_blur", "jpeg", "low_contrast", "brighter", "darker", "uneven_light"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="label=folder")
    ap.add_argument("--out", default="results/compare")
    ap.add_argument("--metric", default="mAP50")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    M = a.metric

    frames = []
    for item in a.runs:
        label, folder = item.split("=", 1)
        d = pd.read_csv(Path(folder) / "corruption_results.csv")
        d["model"], d["run"] = label, Path(folder).name
        frames.append(d)
    df = pd.concat(frames)
    order = list(dict.fromkeys(df.model))

    # per run summary, then mean ± std across runs of the same model
    rows = []
    for (model, run), g in df.groupby(["model", "run"]):
        clean = g[g.corruption == "clean"][M].iloc[0]
        c = g[g.corruption != "clean"]
        r = {"model": model, "run": run, "clean": clean,
             "seen_mean": c[c.corruption.isin(SEEN)][M].mean(),
             "unseen_mean": c[c.corruption.isin(UNSEEN)][M].mean(),
             "all_corrupt_mean (mPC)": c[M].mean()}
        r["rPC_%"] = 100 * r["all_corrupt_mean (mPC)"] / clean
        for name, gg in c.groupby("corruption"):
            r[name] = gg[M].mean()
        rows.append(r)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(out / "per_run_summary.csv", index=False)
    num = per_run.drop(columns=["run"]).groupby("model")
    mean, std, n = num.mean().loc[order], num.std().loc[order], num.size().loc[order]
    fmt = mean.copy().astype(object)
    for c in mean.columns:
        for m in order:
            s = std.loc[m, c]
            fmt.loc[m, c] = f"{mean.loc[m, c]:.3f}" + (f" ± {s:.3f}" if n[m] > 1 and pd.notna(s) else "")
    fmt.insert(0, "seeds", n)
    cols = ["seeds", "clean", "seen_mean", "unseen_mean", "all_corrupt_mean (mPC)", "rPC_%"] + SEEN + UNSEEN
    fmt = fmt[[c for c in cols if c in fmt.columns]]

    # per-class average over all corruptions
    pc = [c for c in df.columns if c.startswith("AP50_")]
    cls = df[df.corruption != "clean"].groupby("model")[pc].mean().loc[order]
    cls.columns = [c.replace("AP50_", "") for c in cls.columns]
    cls_clean = df[df.corruption == "clean"].groupby("model")[pc].mean().loc[order]
    cls_clean.columns = cls.columns

    with open(out / "comparison.md", "w") as f:
        f.write(f"# Robustness comparison ({M})\n\nSeen in training augmentation: {SEEN}. "
                f"Held out (never seen): {UNSEEN}.\n\n")
        f.write("## Summary (mean over severities)\n\n" + fmt.to_markdown() + "\n\n")
        f.write("## Per-class AP50 on CLEAN images\n\n" + cls_clean.round(3).to_markdown() + "\n\n")
        f.write("## Per-class AP50, mean over ALL corruptions\n\n" + cls.round(3).to_markdown() + "\n")

    # curves: one panel per corruption, one line per model
    names = SEEN + UNSEEN
    fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    for ax, name in zip(axs.flat, names):
        for model in order:
            g = df[df.model == model]
            clean = g[g.corruption == "clean"][M].mean()
            cur = g[g.corruption == name].groupby("severity")[M].mean()
            ax.plot([0] + list(cur.index), [clean] + list(cur.values), marker="o", label=model)
        ax.set_title(name + (" (seen)" if name in SEEN else " (unseen)"), fontsize=10)
        ax.set_xticks([0, 1, 2, 3], ["clean", "1", "2", "3"]); ax.grid(alpha=.3)
    axs[0, 0].set_ylabel(M); axs[1, 0].set_ylabel(M); axs[0, 0].legend(fontsize=8)
    plt.suptitle(f"{M} vs corruption severity"); plt.tight_layout()
    plt.savefig(out / "comparison_curves.png", dpi=150); plt.close()
    print((out / "comparison.md").read_text())


if __name__ == "__main__":
    main()
