<div align="center">

# 🛒 Vending-Machine Product Recognition

### YOLOv7 · 60 retail-product classes · multi-camera inventory fusion

**딥러닝 기반 무인판매대 상품인식 및 재고 변화 추적 프로젝트**

[![Python](https://img.shields.io/badge/Python-3.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv7](https://img.shields.io/badge/Detector-YOLOv7-00FFFF)](https://github.com/WongKinYiu/yolov7)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Classes](https://img.shields.io/badge/Product%20classes-60-2ea44f)](#product-space)
[![Code status](https://img.shields.io/badge/Source-original%20archive-orange)](#source-integrity)

*Developed for the 2025 대학생 딥러닝 기반 무인판매대 상품인식 인공지능 경진대회 — 장려상, 2025-07-21.*

</div>

---

## Overview

This repository preserves the original project scripts for a fixed-camera, unmanned-vending-machine vision system. The pipeline detects packaged retail products with YOLOv7, combines detections from five camera views, and converts changes in detected inventory into item-level stock and price records.

The project also includes a synthetic-data pipeline that composes foreground product cutouts onto real camera backgrounds or generated fractal backgrounds. The resulting YOLO-format images and labels can be added to the real-image training split.

## System pipeline

```mermaid
flowchart LR
    A[Product cutouts<br/>60 classes] --> C[Synthetic compositor]
    B1[Real camera backgrounds] --> C
    B2[Fractal backgrounds] --> C
    C --> D[YOLO images + labels]
    R[Real competition images] --> E[Train / validation lists]
    D --> E
    E --> F[YOLOv7 training]
    F --> G[Five-camera inference]
    G --> H[Cam-2-dominant event fusion]
    H --> I[Inventory TXT / CSV]
    P[Product-price table] --> H
```

## Core capabilities

- **60-class product detection** using YOLOv7.
- **Synthetic training-data generation** from segmented product images.
- **Two background strategies:** fixed-camera scenes and procedurally generated fractals.
- **Stratified train/validation list generation** with a fixed random seed.
- **Five-camera result aggregation** for each vending-machine event.
- **Inventory and value tracking** using a class-to-product price table.
- **Human-readable and CSV outputs** for downstream analysis.

## Repository contents

| File | Role |
|---|---|
| `StratifiedKFold.py` | Creates one 80/20 stratified train/validation fold from labeled real images. |
| `fractal_gen.py` | Generates Mandelbrot and Julia-set background images. |
| `synth_dataset.py` | Pastes product cutouts onto real camera backgrounds and writes YOLO labels. |
| `synth_dataset_fractal.py` | Pastes product cutouts onto fractal backgrounds and writes YOLO labels. |
| `add_synth_to_train.py` | Adds generated synthetic-image paths to the YOLO training list. |
| `event_directory.py` | Reads per-camera YOLO detections and organizes them by event. |
| `event_fusion.py` | Produces a readable inventory and item-in/item-out log. |
| `eventfusioncsv.py` | Exports fused event inventory to UTF-8 CSV. |
| `ORIGINAL_CODE_SHA256.txt` | SHA-256 manifest for the unchanged original Python files. |

## Product space

The detector targets 60 packaged-goods classes covering beverages, snacks, cereal, sauces, personal-care products, and household goods. The original class order is defined directly in the synthetic-data scripts and must match the YOLO dataset configuration used for training.

## Expected external project layout

The original workflow assumes a separate YOLOv7 checkout and locally stored competition data:

```text
project_root/
├── yolov7/
│   ├── train.py
│   ├── detect.py
│   ├── data/
│   │   ├── custom.yaml
│   │   └── hyp.main.yaml
│   └── runs/
│       ├── train/
│       └── detect/testset/
└── datasets/
    └── vending_machine/
        ├── 1.competition_trainset/
        ├── 2.backsub_images_100/
        ├── 3.Background_Images/
        ├── 5.eval_testset/
        ├── synth_cam0_output/
        ├── synth_cam1_output/
        ├── synth_cam2_output/
        ├── synth_cam3_output/
        ├── synth_cam4_output/
        └── synth_fractal_output/
```

> **Data and model weights are not included.** The competition images, product-price spreadsheet, YOLOv7 framework, and trained checkpoints remain external to this source archive.

## Environment

The original project was designed around:

- Ubuntu 22.04 or Windows with WSL2
- Python 3.8–3.10 (3.9 recommended)
- NVIDIA GPU and CUDA-compatible PyTorch
- YOLOv7
- OpenCV, NumPy, pandas, scikit-learn, matplotlib, tqdm, and openpyxl

A minimal environment setup is:

```bash
conda create -n vending-yolov7 python=3.9
conda activate vending-yolov7

# Install the PyTorch build appropriate for your CUDA version first.
pip install -r /path/to/yolov7/requirements.txt
pip install opencv-python-headless numpy pandas scikit-learn matplotlib tqdm openpyxl
```

## Original workflow

### 1. Create the real-image split

```bash
cd /home/majo/yolov7/data
python /path/to/vending-machine-product-recognition/StratifiedKFold.py
```

`StratifiedKFold.py` writes `train.txt` and `val.txt` into the **current working directory**. Running it from `/home/majo/yolov7/data` therefore puts the lists where the archived `add_synth_to_train.py` and the historical YOLOv7 data configuration expect them. If you run it elsewhere, copy both files into `yolov7/data/` before continuing. The split uses the first fold of a five-fold stratified splitter with `random_state=42`.

### 2. Generate optional fractal backgrounds

```bash
python fractal_gen.py
```

### 3. Generate synthetic samples

```bash
python synth_dataset.py
python synth_dataset_fractal.py
```

Each output image receives a corresponding YOLO label file.

The archived `synth_dataset.py` is a **single-camera template**, not an automatic five-camera loop. Its current constants point to the `cam0` background and `synth_cam0_output` directory. To reproduce the historical multi-camera preparation, run a separately configured copy for each camera after setting `BG_DIR`, `OUTPUT_DIR`, and the output filename prefix consistently. Note that the archived template writes filenames beginning with `synth_cam1_` even though its configured output directory is `synth_cam0_output`; that historical inconsistency is intentionally preserved in the unchanged source and should be corrected only on a new development branch.

### 4. Add synthetic data to training

```bash
python add_synth_to_train.py
```

The archived script reads and rewrites `/home/majo/yolov7/data/train.txt`. Synthetic samples are added only to that training list; `val.txt` remains real-image-only.

### 5. Train and infer with YOLOv7

Training and detection are performed from the external YOLOv7 checkout. The saved historical run configuration corresponds to the following representative training command:

```bash
cd /home/majo/yolov7
python train.py \
  --workers 8 --device 0 --batch-size 8 \
  --data data/custom.yaml \
  --img 480 480 \
  --cfg cfg/training/yolov7.yaml \
  --weights yolov7_training.pt \
  --name yolov7_model1 \
  --hyp data/hyp.main.yaml \
  --epochs 150
```

The referenced YOLOv7 configuration, hyperparameter file, and initial checkpoint are external artifacts and are not included in this source-only archive. A representative camera inference command is:

```bash
python detect.py \
  --weights runs/train/yolov7_model1/weights/best.pt \
  --source ../datasets/vending_machine/5.eval_testset/cam0 \
  --save-txt --save-conf \
  --project runs/detect/testset/old \
  --name cam0_results --exist-ok \
  --img-size 480
```

This command assumes it is run from the `yolov7/` directory in the sibling-folder layout shown above. Repeat it for `cam1` through `cam4`, changing both `--source` and `--name`.

### 6. Fuse detections and export inventory

Both fusion scripts expect the original price workbook at this exact archived path:

```text
/home/majo/yolov7/runs/detect/testset/60_product_prices_usd (2).xlsx
```

The workbook must contain these columns exactly:

| Column | Purpose |
|---|---|
| `Class Number` | YOLO class ID used by the detector. |
| `Product Name` | Display name used in inventory output. |
| `Price (USD)` | Unit price used to calculate inventory value. |

They also read the five detection-label directories below:

```text
/home/majo/yolov7/runs/detect/testset/old/cam0_results/labels/
/home/majo/yolov7/runs/detect/testset/old/cam1_results/labels/
/home/majo/yolov7/runs/detect/testset/old/cam2_results/labels/
/home/majo/yolov7/runs/detect/testset/old/cam3_results/labels/
/home/majo/yolov7/runs/detect/testset/old/cam4_results/labels/
```

After those prerequisites exist, run:

```bash
python event_fusion.py
python eventfusioncsv.py
```

The scripts write `event_inventory_cam2dominates.txt` and `event_inventory_cam2dominates.csv` into the current working directory. The original fusion rule starts with all detections from camera 2. A side camera can add one instance of a class only when camera 2 did not detect that class.

## Configuration notes

The archived scripts intentionally retain their original absolute Linux paths, such as `/home/majo/datasets/vending_machine`. Before running them on another machine, either:

1. recreate the expected folder layout;
2. mount or symlink your data at the expected locations; or
3. use a fork in which paths are moved into a configuration file.

The Python source in this repository has **not** been rewritten to make those paths portable.

## Evaluation and reproducibility note

The original split script stratifies individual images by the first class label. Images originating from the same camera/capture sequence can therefore appear in both training and validation. This is acceptable for reconstructing the historical run, but it can overestimate generalization when adjacent video frames are visually similar.

For a new benchmark-quality experiment, use:

- group-aware splitting by capture sequence or event;
- a separate untouched test set;
- validation of image/label pairs and class IDs;
- duplicate and near-duplicate checks across splits;
- multiple random seeds or cross-validation;
- ablations comparing real-only, camera-background synthetic, and fractal synthetic data.

## Source integrity

The eight Python files are copied byte-for-byte from the original final-code folder. Their SHA-256 hashes are recorded in [`ORIGINAL_CODE_SHA256.txt`](ORIGINAL_CODE_SHA256.txt). README and repository metadata are new; the project scripts are unchanged.

Verify locally with:

```bash
sha256sum -c <(tail -n +3 ORIGINAL_CODE_SHA256.txt)
```

## Collaboration

This repository is prepared for shared development. The initial Python files preserve the historical competition implementation; subsequent improvements should use focused branches so original behavior remains traceable.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the branch workflow, commit style, data-handling rules, and prioritized improvements. Recommended first branches are:

- `refactor/portable-configuration`
- `fix/group-aware-split`
- `feat/dataset-validator`
- `exp/synthetic-data-ablation`

## Rights and third-party materials

This is a public repository, but no open-source license has been selected. The original team retains its rights, and authorized collaborators may work in the repository under the contribution terms in [`RIGHTS.md`](RIGHTS.md). YOLOv7 remains an external GPL-3.0 dependency; competition data, model weights, and restricted tabular inputs are not included.

## Acknowledgements

- [YOLOv7](https://github.com/WongKinYiu/yolov7) by Wang, Bochkovskiy, and Liao, distributed under GPL-3.0.
- Seoul National University next-generation semiconductor innovation-convergence program and the 2025 unmanned-vending-machine product-recognition competition.

---

<div align="center">

**Computer vision for practical, multi-camera retail automation.**

</div>
