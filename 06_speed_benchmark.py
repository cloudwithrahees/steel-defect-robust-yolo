"""Speed and size of every trained model.

For each model it measures, on the same machine and the same 269 test images:
  params, GFLOPs (640x640), weight-file size
  GPU latency, network only, batch 1, FP16 and FP32 (ms) and FPS
  GPU end-to-end per image from Ultralytics validation: preprocess + inference + NMS (ms)
  CPU latency, network only, batch 1, FP32 (ms)  -> what a factory PC without a GPU would see
  clean test accuracy: mAP50, mAP50-95, precision, recall

Usage (Colab, from /content/steel-defect-robust-yolo):
  R=/content/drive/MyDrive/fyp_runs
  python 06_speed_benchmark.py --runs $R --out $R/speed
Every trained model it finds (seed 0 of each type) is measured. Add --stem-tests to also time the
test-time filters (gauss / median / bilateral / fixedblur) on the baseline.
"""
import argparse
import copy
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import robustlib  # noqa: E402,F401  (needed to load models that contain a stem)

LABELS = {
    "baseline": "YOLO11n baseline", "aug": "YOLO11n + damaged-photo training",
    "fixedblur": "YOLO11n + training + fixed blur (ours)", "asstem": "YOLO11n + training + learned filter",
    "gauss": "YOLO11n + training + Gaussian filter", "median": "YOLO11n + training + median filter",
    "bilateral": "YOLO11n + training + bilateral filter",
    "yolov8n_base": "YOLOv8n baseline", "yolov8n_fixedblur": "YOLOv8n + training + fixed blur (ours)",
    "yolo11s_base": "YOLO11s baseline", "yolo11s_fixedblur": "YOLO11s + training + fixed blur (ours)",
}


def find_models(root):
    """seed-0 weights of every model type: label -> path"""
    out = {}
    for d in sorted(Path(root).iterdir()):
        w = d / "weights" / "best.pt"
        if not w.exists():
            continue
        name = d.name
        if name == "baseline":
            out["baseline"] = w
            continue
        m = re.match(r"(.+)_s0$", name)
        if m and not name.startswith("baseline"):
            out[m.group(1)] = w
    return out


def time_forward(net, x, n_warm, n_iter, cuda):
    import torch
    with torch.no_grad():
        for _ in range(n_warm):
            net(x)
        if cuda:
            torch.cuda.synchronize()
        ts = []
        for _ in range(n_iter):
            t = time.perf_counter()
            net(x)
            if cuda:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return float(np.median(ts)), float(np.percentile(ts, 90))


def measure(label, weights, data_yaml, imgsz, stem=None):
    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    yolo = YOLO(str(weights))
    if stem:
        robustlib.wrap_stem(yolo.model, stem)
    net = yolo.model.float().eval()
    row = {"key": label, "model": LABELS.get(label, label),
           "params": int(sum(p.numel() for p in net.parameters())),
           "GFLOPs": round(float(get_flops(net, imgsz)), 2),
           "weights_MB": round(Path(weights).stat().st_size / 1e6, 2)}

    # accuracy + end-to-end speed on the clean test set (Ultralytics validator, batch 1 for honest per-image time)
    r = yolo.val(data=data_yaml, split="test", imgsz=imgsz, batch=1, conf=0.001, iou=0.7, plots=False,
                 verbose=False, project="/content/_speed_val", name=label, exist_ok=True)
    row.update({"mAP50": round(float(r.box.map50), 3), "mAP50_95": round(float(r.box.map), 3),
                "P": round(float(r.box.mp), 3), "R": round(float(r.box.mr), 3)})
    sp = r.speed
    row["e2e_ms_GPU"] = round(sp.get("preprocess", 0) + sp.get("inference", 0) + sp.get("postprocess", 0), 2)
    row["NMS_ms"] = round(sp.get("postprocess", 0), 2)

    net = copy.deepcopy(yolo.model).float().eval()
    try:
        net = net.fuse()
    except Exception:
        pass
    if torch.cuda.is_available():
        g = copy.deepcopy(net).cuda()
        x = torch.zeros(1, 3, imgsz, imgsz, device="cuda")
        row["GPU_fp32_ms"], _ = time_forward(g, x, 50, 300, True)
        g = g.half()
        row["GPU_fp16_ms"], row["GPU_fp16_p90_ms"] = time_forward(g, x.half(), 50, 300, True)
        row["GPU_fp16_FPS"] = round(1000 / row["GPU_fp16_ms"], 1)
        row["GPU"] = torch.cuda.get_device_name(0)
    c = copy.deepcopy(net).cpu()
    x = torch.zeros(1, 3, imgsz, imgsz)
    row["CPU_ms"], _ = time_forward(c, x, 5, 30, False)
    row["CPU_FPS"] = round(1000 / row["CPU_ms"], 1)
    row["CPU_threads"] = torch.get_num_threads()
    for k in ("GPU_fp32_ms", "GPU_fp16_ms", "GPU_fp16_p90_ms", "CPU_ms"):
        if k in row:
            row[k] = round(row[k], 2)
    print(f"{row['model']:45s} {row['params']:>10,} params  {row['GFLOPs']:6.2f} GFLOPs  "
          f"GPU fp16 {row.get('GPU_fp16_ms', float('nan')):6.2f} ms  CPU {row['CPU_ms']:7.1f} ms  mAP50 {row['mAP50']:.3f}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/content/drive/MyDrive/fyp_runs")
    ap.add_argument("--data", default="data/neu_yolo/neu_det.yaml")
    ap.add_argument("--out", default="/content/drive/MyDrive/fyp_runs/speed")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stem-tests", action="store_true", help="also time test-time filters on the baseline")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    models = find_models(a.runs)
    print("models found:", ", ".join(models))
    rows = []
    for label, w in models.items():
        try:
            rows.append(measure(label, w, a.data, a.imgsz))
        except Exception as e:
            print(f"[FAIL] {label}: {e}")
    if a.stem_tests and "baseline" in models:
        for st in ("fixedblur", "gauss", "median", "bilateral"):
            try:
                rows.append(measure(f"baseline-tt-{st}", models["baseline"], a.data, a.imgsz, stem=st))
            except Exception as e:
                print(f"[FAIL] baseline-tt-{st}: {e}")
    df = pd.DataFrame(rows)
    df.to_csv(out / "speed_table.csv", index=False)
    cols = [c for c in ["model", "params", "GFLOPs", "weights_MB", "GPU_fp16_ms", "GPU_fp16_FPS", "GPU_fp32_ms",
                        "e2e_ms_GPU", "CPU_ms", "CPU_FPS", "mAP50", "mAP50_95", "P", "R"] if c in df.columns]
    note = (f"Batch 1, 640x640. GPU: {df['GPU'].iloc[0] if 'GPU' in df.columns and len(df) else 'n/a'}. "
            f"CPU threads: {df['CPU_threads'].iloc[0] if len(df) else 'n/a'}. Latency = median of 300 (GPU) / 30 (CPU) runs, "
            "network only; e2e = Ultralytics preprocess + inference + NMS per image. Accuracy = seed-0 model, clean test set.")
    (out / "speed_table.md").write_text("# Speed and size\n\n" + note + "\n\n" + df[cols].to_markdown(index=False) + "\n")
    print("\n" + (out / "speed_table.md").read_text())


if __name__ == "__main__":
    main()
