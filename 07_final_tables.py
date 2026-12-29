"""Collect EVERY corruption-benchmark result into the final thesis tables (mean ± std over seeds).

Finds all folders  <runs>/corruption_<name>[_s<seed>]  (corruption_baseline = baseline seed 0) and groups
them by <name>. Adds speed/size from <runs>/speed/speed_table.csv when it exists.

Tables written to --out:
  table_A_detectors.md     YOLO11n vs YOLOv8n vs YOLO11s, baseline and + our method
  table_B_filters.md       our fixed blur vs Gaussian / median / bilateral, trained and test-time (2b)
  table_C_all.md / .csv    every model: mAP50, mAP50-95, P, R, F1, mPC, rPC, each corruption, speed (2e)

Usage:  python 07_final_tables.py --runs /content/drive/MyDrive/fyp_runs --out /content/drive/MyDrive/fyp_runs/final_tables
"""
import argparse
import re
from pathlib import Path

import pandas as pd

CORR = ["gaussian_noise", "jpeg", "motion_blur", "defocus_blur", "low_contrast", "brighter", "darker", "uneven_light"]
NAMES = {
    "baseline": "YOLO11n baseline",
    "aug": "YOLO11n + damaged-photo training",
    "fixedblur": "YOLO11n + training + fixed blur (ours)",
    "asstem": "YOLO11n + training + learned filter",
    "gauss": "YOLO11n + training + Gaussian filter",
    "median": "YOLO11n + training + median filter",
    "bilateral": "YOLO11n + training + bilateral filter",
    "baseline-tt-fixedblur": "YOLO11n baseline + fixed blur at test time only",
    "baseline-tt-gauss": "YOLO11n baseline + Gaussian at test time only",
    "baseline-tt-median": "YOLO11n baseline + median at test time only",
    "baseline-tt-bilateral": "YOLO11n baseline + bilateral at test time only",
    "yolov8n_base": "YOLOv8n baseline",
    "yolov8n_fixedblur": "YOLOv8n + training + fixed blur (ours)",
    "yolo11s_base": "YOLO11s baseline",
    "yolo11s_fixedblur": "YOLO11s + training + fixed blur (ours)",
}
TABLE_A = ["baseline", "fixedblur", "yolov8n_base", "yolov8n_fixedblur", "yolo11s_base", "yolo11s_fixedblur"]
TABLE_B = ["baseline", "baseline-tt-gauss", "baseline-tt-median", "baseline-tt-bilateral", "baseline-tt-fixedblur",
           "aug", "gauss", "median", "bilateral", "fixedblur", "asstem"]
SPEED_KEY = {"baseline": "baseline"}  # speed table keys equal group names; test-time ones are baseline-tt-*


def collect(root):
    rows = []
    for d in sorted(Path(root).glob("corruption_*")):
        f = d / "corruption_results.csv"
        if not f.exists():
            continue
        m = re.match(r"corruption_(.+?)(?:_s(\d+))?$", d.name)
        name, seed = m.group(1), int(m.group(2) or 0)
        df = pd.read_csv(f)
        clean = df[df.corruption == "clean"].iloc[0]
        c = df[df.corruption != "clean"]
        r = {"group": name, "seed": seed, "mAP50": clean.mAP50, "mAP50_95": clean.mAP50_95, "P": clean.P, "R": clean.R}
        r["F1"] = 2 * r["P"] * r["R"] / (r["P"] + r["R"] + 1e-12)
        r["mPC"] = c.mAP50.mean()
        r["mPC_50_95"] = c.mAP50_95.mean()
        r["rPC_%"] = 100 * r["mPC"] / r["mAP50"]
        for k in CORR:
            r[k] = c[c.corruption == k].mAP50.mean()
        if "ms_inference" in df.columns:
            r["val_ms_inference"] = clean.get("ms_inference")
        rows.append(r)
    return pd.DataFrame(rows)


def summarise(per):
    num = [c for c in per.columns if c not in ("group", "seed")]
    g = per.groupby("group")
    mean, std, n = g[num].mean(), g[num].std(ddof=1), g.size()
    return mean, std, n


def fmt(mean, std, n, groups, cols, digits=3):
    out = []
    for gname in groups:
        if gname not in mean.index:
            continue
        row = {"Model": NAMES.get(gname, gname), "Seeds": int(n[gname])}
        for c in cols:
            m, s = mean.loc[gname, c], std.loc[gname, c]
            d = 1 if c == "rPC_%" else digits
            row[c] = f"{m:.{d}f}" + (f" ± {s:.{d}f}" if n[gname] > 1 and pd.notna(s) else "")
        out.append(row)
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/content/drive/MyDrive/fyp_runs")
    ap.add_argument("--out", default="/content/drive/MyDrive/fyp_runs/final_tables")
    a = ap.parse_args()
    root, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = collect(root)
    if per.empty:
        raise SystemExit("no corruption_* results found")
    per.to_csv(out / "per_seed.csv", index=False)
    mean, std, n = summarise(per)
    print("groups found:", {k: int(v) for k, v in n.items()})

    speed = None
    sp = root / "speed" / "speed_table.csv"
    if sp.exists():
        speed = pd.read_csv(sp).set_index("key")

    def add_speed(t, groups):
        if speed is None:
            return t
        cols = {"params": "Params", "GFLOPs": "GFLOPs", "GPU_fp16_ms": "GPU ms (fp16)", "GPU_fp16_FPS": "GPU FPS",
                "CPU_ms": "CPU ms", "CPU_FPS": "CPU FPS"}
        for k, lab in cols.items():
            if k in speed.columns:
                t[lab] = [speed.loc[g, k] if g in speed.index else "" for g in groups if g in mean.index]
        return t

    main_cols = ["mAP50", "mAP50_95", "P", "R", "F1", "mPC", "rPC_%"]
    gA = [g for g in TABLE_A if g in mean.index]
    tA = add_speed(fmt(mean, std, n, gA, main_cols), gA)
    gB = [g for g in TABLE_B if g in mean.index]
    tB = fmt(mean, std, n, gB, ["mAP50", "mAP50_95", "P", "R", "mPC", "rPC_%", "gaussian_noise", "jpeg",
                                "motion_blur", "defocus_blur", "low_contrast", "brighter"])
    order = list(NAMES) + sorted(set(mean.index) - set(NAMES))
    gC = [g for g in order if g in mean.index]
    tC = add_speed(fmt(mean, std, n, gC, main_cols + ["mPC_50_95"] + CORR), gC)

    note = ("Test set: 269 NEU-DET images. Clean metrics on undamaged images; mPC = mean mAP50 over 8 corruptions × "
            "3 severities; rPC = mPC / clean mAP50. mean ± std over seeds.")
    (out / "table_A_detectors.md").write_text("# A. Lightweight detectors, identical conditions\n\n" + note + "\n\n" + tA.to_markdown(index=False) + "\n")
    (out / "table_B_filters.md").write_text("# B. Our method vs conventional preprocessing filters\n\n" + note +
                                            "\n'test time only' = filter added to the trained baseline without retraining; "
                                            "'training + X' = damaged-photo training with filter X before YOLO.\n\n" + tB.to_markdown(index=False) + "\n")
    tC.to_csv(out / "table_C_all.csv", index=False)
    (out / "table_C_all.md").write_text("# C. All models\n\n" + note + "\n\n" + tC.to_markdown(index=False) + "\n")
    for f in ("table_A_detectors.md", "table_B_filters.md"):
        print("\n" + (out / f).read_text())


if __name__ == "__main__":
    main()
