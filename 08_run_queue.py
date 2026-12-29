"""Run all comparison experiments in priority order. Safe to restart: finished jobs are skipped,
a training that was cut off is started again from the beginning.

Usage (Colab, from /content/steel-defect-robust-yolo, after the usual setup):
  python 08_run_queue.py --list          # show the queue and what is already done
  python 08_run_queue.py                 # run everything that is not done yet (stop any time)
  python 08_run_queue.py --only filters  # run one block: testtime | filters | yolov8n | yolo11s
  python 08_run_queue.py --quick         # SHORT VERSION (~4-5 GPU hours): seed 0 only, detectors as baseline only
After each finished job the final tables are refreshed (07_final_tables.py).
"""
import argparse
import subprocess
import sys
from pathlib import Path

R = Path("/content/drive/MyDrive/fyp_runs")
PY = sys.executable


def baseline_dir(seed):
    return R / ("baseline" if seed == 0 else f"baseline_s{seed}")


def trained(run_dir, epochs=100):
    """True when a training run finished all epochs."""
    res = run_dir / "results.csv"
    if not (run_dir / "weights" / "best.pt").exists() or not res.exists():
        return False
    lines = [l for l in res.read_text().splitlines() if l.strip()]
    return len(lines) - 1 >= epochs


def benchmarked(out_dir):
    return (out_dir / "corruption_results.csv").exists()


def jobs():
    J = []
    # 1. test-time filters on the existing baseline models (no training, ~5 min each)
    for st in ("gauss", "median", "bilateral", "fixedblur"):
        for s in (0, 1, 2):
            out = R / f"corruption_baseline-tt-{st}_s{s}"
            J.append(dict(block="testtime", name=f"baseline + {st} at test time, seed {s}", done=lambda o=out: benchmarked(o),
                          cmds=[[PY, "02_corruption_benchmark.py", "--model", str(baseline_dir(s) / "weights/best.pt"),
                                 "--stem", st, "--out", str(out)]]))
    # 2. damaged-photo training + conventional filter (~40 min training + 5 min test each)
    for st in ("gauss", "median", "bilateral"):
        for s in (0, 1, 2):
            J.append(train_job("filters", "yolo11n", st, s))
    # 3./4. other lightweight detectors: plain baseline and + our method
    for arch, block in (("yolov8n", "yolov8n"), ("yolo11s", "yolo11s")):
        for v in ("base", "fixedblur"):
            for s in (0, 1, 2):
                J.append(train_job(block, arch, v, s))
    return J


def train_job(block, arch, variant, seed):
    name = f"{variant}_s{seed}" if arch == "yolo11n" else f"{arch}_{variant}_s{seed}"
    run, out = R / name, R / f"corruption_{name}"
    cmds = []

    def done():
        return trained(run) and benchmarked(out)

    cmd_train = [PY, "03_train_robust.py", "--variant", variant, "--arch", arch, "--seeds", str(seed)]
    cmd_bench = [PY, "02_corruption_benchmark.py", "--model", str(run / "weights/best.pt"), "--out", str(out)]
    return dict(block=block, name=f"{arch} {variant} seed {seed}", done=done, cmds=[cmd_train, cmd_bench],
                skip_train=lambda: trained(run))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", choices=["testtime", "filters", "yolov8n", "yolo11s"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if not a.list:
        try:
            import torch
            gpu_ok = torch.cuda.is_available()
        except Exception:
            gpu_ok = False
        if not gpu_ok:
            print("\n*** NO GPU ***  This Colab session has no GPU (free GPU time is probably used up for today).\n"
                  "Training on CPU would take ~35 hours per job, so nothing was started.\n"
                  "Fix: Runtime > Change runtime type > T4 GPU > Save, then Runtime > Disconnect and delete runtime,\n"
                  "then Connect again. If Colab says no GPU is available, try again tomorrow.")
            return
        print("GPU:", torch.cuda.get_device_name(0))
    J = [j for j in jobs() if not a.only or j["block"] == a.only]
    if a.quick:
        # seed 0 only; for the other detectors only the plain baseline
        J = [j for j in J if j["name"].endswith(" 0")
             and not (j["block"] in ("yolov8n", "yolo11s") and "fixedblur" in j["name"])]
    n_done = sum(j["done"]() for j in J)
    print(f"{n_done}/{len(J)} jobs already done")
    if a.list:
        for j in J:
            print(f"  [{'x' if j['done']() else ' '}] {j['block']:9s} {j['name']}")
        return
    for j in J:
        if j["done"]():
            continue
        print(f"\n===== {j['block']}: {j['name']} =====", flush=True)
        cmds = j["cmds"]
        if "skip_train" in j and j["skip_train"]():
            cmds = cmds[1:]  # training finished earlier, only the damage test is missing
        for c in cmds:
            r = subprocess.run(c)
            if r.returncode != 0:
                print(f"[ERROR] command failed: {' '.join(c)}\nSend this output to Claude.")
                return
        subprocess.run([PY, "07_final_tables.py", "--runs", str(R), "--out", str(R / "final_tables")],
                       stdout=subprocess.DEVNULL)
        print(f"[done] {j['name']}  ({sum(x['done']() for x in J)}/{len(J)} jobs finished)", flush=True)
    print("\nALL JOBS FINISHED. Next: python 06_speed_benchmark.py --stem-tests  and  python 07_final_tables.py")


if __name__ == "__main__":
    main()
