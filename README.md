# Robust YOLO11n for Steel Surface Defect Detection under Image Degradation

Factory cameras rarely give perfect images: sensor noise, motion blur, JPEG compression and bad lighting are everyday problems on a steel production line. This project measures how much a lightweight real-time detector (**YOLO11n**) suffers from such degradations on the **NEU-DET** steel defect dataset, and shows a simple way to make it robust **without losing clean accuracy or GPU speed**.

This is the code for my M.S. thesis at Sun Moon University (2026), *Improving the Robustness of a Lightweight YOLO Detector to Image Degradation for Steel Surface Defect Detection*.

![Example degradations](docs/figures/corruptions.png)

## Main results

Mean ± standard deviation over 3 training seeds. **mPC** is the mean mAP50 over 8 degradation types × 3 severities. **rPC** is mPC divided by clean mAP50.

| Model | Clean mAP50 | mPC | rPC | Noise mAP50 | Motion blur mAP50 | GPU ms (FP16) |
|---|---|---|---|---|---|---|
| YOLO11n baseline | 0.785 ± 0.012 | 0.555 ± 0.006 | 70.7% | 0.197 | 0.391 | 11.95 |
| + degraded-image training | 0.788 ± 0.004 | 0.641 ± 0.005 | 81.4% | 0.365 | 0.714 | 10.11 |
| **+ training + fixed blur filter (proposed)** | **0.787 ± 0.005** | **0.652 ± 0.004** | **82.9%** | **0.450** | **0.724** | 12.35 |
| + training + learned filter | 0.781 ± 0.007 | 0.645 ± 0.009 | 82.6% | 0.464 | 0.708 | 11.82 |

- The baseline keeps only **70.7%** of its accuracy under degradation, and noise is the worst case (0.197 mAP50).
- The proposed method raises mean accuracy under degradation from **0.555 to 0.652** and **more than doubles** accuracy under noise, while clean accuracy stays the same.
- Improvements versus the baseline are statistically significant (Welch's t-test, p = 0.0001).
- 13 configurations were compared, including median, bilateral and Gaussian filters and the YOLOv8n and YOLO11s detectors. All results are in [`results/table_C_all.csv`](results/table_C_all.csv).

![Accuracy by degradation type](docs/figures/by_degradation.png)

![Robustness vs speed](docs/figures/tradeoff.png)

## Method

![Pipeline](docs/figures/pipeline.png)

1. **Corruption benchmark** (`02_corruption_benchmark.py`). Every test image is degraded with 8 factory-realistic types: Gaussian noise, JPEG, motion blur, defocus blur, low contrast, over-exposure, under-exposure and uneven lighting. Each type has 3 severities, giving 24 test sets (6,456 images). The randomness is seeded, so every model sees identical images.
2. **Degraded-image training at the native scale** (`03_train_robust.py --variant aug`). With probability 0.5, a training image receives Gaussian noise or motion blur. The degradation is applied at the camera's original 200 × 200 resolution, so that train and test degradations have the same physical size.
3. **Fixed smoothing filter** (`robustlib.py`, `--variant fixedblur`). A parameter-free Gaussian smoothing step, `y = x + α·(G_σ * x − x)` with σ = 2 px and α = 0.5, is placed in front of YOLO11n. It adds no trainable parameters.

## Repository structure

| File | Purpose |
|---|---|
| `01_prepare_data.py` | Converts NEU-DET (VOC XML) to YOLO format and makes a stratified 70/15/15 split (1,260 / 271 / 269 images) |
| `02_corruption_benchmark.py` | Builds the 24 degraded test sets and evaluates a model on all of them |
| `03_train_robust.py` | Trains the robust variants (`aug`, `fixedblur`, `asstem`, `gauss`, `median`, `bilateral`) and other architectures |
| `04_compare_robustness.py` | Compares benchmark results of several models |
| `05_make_figures.py` | Draws all figures |
| `06_speed_benchmark.py` | Measures parameters, GFLOPs, and GPU and CPU latency |
| `07_final_tables.py` | Collects every result into the final tables (mean ± std over seeds) |
| `08_run_queue.py` | Runs all comparison experiments in order, and can be restarted |
| `robustlib.py` | Degradation augmentation and the input filters (fixed blur, learned filter) |
| `common.py` | Class names and small helpers |
| `run_on_colab.ipynb` | Step-by-step notebook for Google Colab |
| `results/` | Final result tables from the thesis |

## How to run (Google Colab, free T4 GPU)

Open `run_on_colab.ipynb` in Colab, or run these commands:

```bash
git clone https://github.com/cloudwithrahees/steel-defect-robust-yolo.git
cd steel-defect-robust-yolo
pip install -r requirements.txt

# 1. Download NEU-DET and prepare the YOLO dataset
git clone --depth 1 --filter=blob:none --sparse https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection.git NEU-DET-repo
cd NEU-DET-repo && git sparse-checkout set IMAGES ANNOTATIONS Validation_Images Validation_Annotations && cd ..
python 01_prepare_data.py --repo NEU-DET-repo --out data/neu_yolo

# 2. Baseline: train YOLO11n and test it on the corruption benchmark
yolo detect train model=yolo11n.pt data=data/neu_yolo/neu_det.yaml epochs=100 imgsz=640 seed=0 project=runs name=baseline
python 02_corruption_benchmark.py --model runs/baseline/weights/best.pt --out runs/corruption_baseline

# 3. Proposed method: degraded-image training + fixed blur filter
python 03_train_robust.py --check
python 03_train_robust.py --variant fixedblur --seeds 0 --project runs
python 02_corruption_benchmark.py --model runs/fixedblur_s0/weights/best.pt --out runs/corruption_fixedblur_s0

# 4. Compare
python 04_compare_robustness.py --runs baseline=runs/corruption_baseline fixedblur=runs/corruption_fixedblur_s0 --out runs/compare
```

In Colab, the scripts save results to Google Drive (`/content/drive/MyDrive/fyp_runs`) by default. Use `--project`, `--runs` and `--out` to change this.

![Detections](docs/figures/detections.png)

## Dataset

NEU-DET (K. Song and Y. Yan, Northeastern University) contains 1,800 grey-scale 200 × 200 images of hot-rolled steel in 6 defect classes: crazing, inclusion, patches, pitted surface, rolled-in scale and scratches. It is downloaded from [this public mirror](https://github.com/siddhartamukherjee/NEU-DET-Steel-Surface-Defect-Detection). The dataset is not included in this repository.

## Citation

```
J. R. Khan, "Improving the Robustness of a Lightweight YOLO Detector to Image Degradation
for Steel Surface Defect Detection," M.S. thesis, Dept. of Computer Engineering,
Sun Moon University, Asan, Korea, 2026.
```

## Author

**Jadoon Rahees Khan**. M.S. in Computer Engineering, Sun Moon University (advisor: Prof. Seung-Jae Lee). Contact: raheees587@gmail.com

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
