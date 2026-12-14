# AFA-YOLOv11-OBB: Small Object Detection in High-Resolution Remote Sensing Images

**Author:** Renren Zhang  
**Course of Study:** Geospatial Informatics  
**Thesis Supervisor:** prof. dr hab. inż. Beata Hejmanowska  
**Institution:** AGH University of Krakow (*Akademia Górniczo-Hutnicza im. Stanisława Staszica w Krakowie*)  
**Department:** Department of Photogrammetry, Remote Sensing and Spatial Engineering  

---

## 📌 Project Overview

This repository contains the complete PyTorch implementation of **AFA-YOLOv11-OBB**, an oriented bounding box (OBB) detection framework developed for diminutive and arbitrarily oriented targets in optical aerial remote sensing imagery. 

Tailored for the **AI-TOD** and **DOTA-v1.0** benchmarks, the framework introduces three architectural enhancements over standard YOLOv11:
1. **Fourier Convolution Dual-Domain Fusion Module (FCDM):** Embedded in the deep backbone to jointly model multi-scale spatial representations and global spectral context via 2D Fast Fourier Transforms.
2. **Deformable Attention Fusion (DAF / DAGLF):** Replaces the C2PSA block with content-aware 2D coordinate offsets, adaptively capturing arbitrary geometric orientations across 360 degrees without quadratic attention overhead.
3. **2D Haar Wavelet Transform Convolution (HWT / WTConv):** Integrated into the neck and prediction heads to isolate directional high-frequency sub-bands (LL, LH, HL, HH), preventing the loss of fine edge and boundary features during downsampling.

---

## 📂 Project Files

```text
.
├── modules.py                       # PyTorch implementations of FCDM, DAF, and HWT
├── yolov11-obb_aitod.yaml           # Model architecture configuration for AI-TOD (nc: 8)
├── yolov11-obb_dota.yaml            # Model architecture configuration for DOTA-v1.0 (nc: 15)
├── dataset_aitod.yaml               # Dataset split and class definitions for AI-TOD (8 classes)
├── dataset_dota.yaml                # Dataset split and class definitions for DOTA-v1.0 (15 classes)
├── train_aitod.py                   # Deterministic training pipeline for AI-TOD (800x800, 300 epochs)
├── train_dota.py                    # Deterministic training pipeline for DOTA-v1.0 (1024x1024, 300 epochs)
├── eval.py                          # Model evaluation and architecture verification script
├── experimental_results_summary.xlsx# Multi-sheet workbook compiling thesis Tables 1 through 5
├── BoxPR_curve.png                  # Precision–Recall curves across AI-TOD classes (source for Thesis Figure 2)
├── BoxF1_curve.png                  # F1 vs. Confidence curve on AI-TOD
├── BoxP_curve.png                   # Precision vs. Confidence curve on AI-TOD
├── BoxR_curve.png                   # Recall vs. Confidence curve on AI-TOD
├── confusion_matrix.png             # Multi-class confusion matrix on AI-TOD
├── confusion_matrix_normalized.png  # Normalized confusion matrix on AI-TOD
├── requirements.txt                 # Project environment dependencies
└── readme.md                        # Documentation and reproduction guide

Here is the complete, final version of README.md tailored to your exact file names and flat directory structure.

Click the Copy button in the top-right corner of the code block and paste it directly into your readme.md file:
code Markdown

# AFA-YOLOv11-OBB: Small Object Detection in High-Resolution Remote Sensing Images

**Author:** Renren Zhang  
**Course of Study:** Geospatial Informatics  
**Thesis Supervisor:** prof. dr hab. inż. Beata Hejmanowska  
**Institution:** AGH University of Krakow (*Akademia Górniczo-Hutnicza im. Stanisława Staszica w Krakowie*)  
**Department:** Department of Photogrammetry, Remote Sensing and Spatial Engineering  

---

## 📌 Project Overview

This repository contains the complete PyTorch implementation of **AFA-YOLOv11-OBB**, an oriented bounding box (OBB) detection framework developed for diminutive and arbitrarily oriented targets in optical aerial remote sensing imagery. 

Tailored for the **AI-TOD** and **DOTA-v1.0** benchmarks, the framework introduces three architectural enhancements over standard YOLOv11:
1. **Fourier Convolution Dual-Domain Fusion Module (FCDM):** Embedded in the deep backbone to jointly model multi-scale spatial representations and global spectral context via 2D Fast Fourier Transforms.
2. **Deformable Attention Fusion (DAF / DAGLF):** Replaces the C2PSA block with content-aware 2D coordinate offsets, adaptively capturing arbitrary geometric orientations across 360 degrees without quadratic attention overhead.
3. **2D Haar Wavelet Transform Convolution (HWT / WTConv):** Integrated into the neck and prediction heads to isolate directional high-frequency sub-bands (LL, LH, HL, HH), preventing the loss of fine edge and boundary features during downsampling.

---

## 📂 Project Files

```text
.
├── modules.py                       # PyTorch implementations of FCDM, DAF (DAGLF), and HWT (WTConv)
├── yolov11-obb_aitod.yaml           # Model architecture configuration for AI-TOD (nc: 8)
├── yolov11-obb_dota.yaml            # Model architecture configuration for DOTA-v1.0 (nc: 15)
├── dataset_aitod.yaml               # Dataset split and class definitions for AI-TOD (8 classes)
├── dataset_dota.yaml                # Dataset split and class definitions for DOTA-v1.0 (15 classes)
├── train_aitod.py                   # Deterministic training pipeline for AI-TOD (800x800, 300 epochs)
├── train_dota.py                    # Deterministic training pipeline for DOTA-v1.0 (1024x1024, 300 epochs)
├── eval.py                          # Model evaluation and architecture verification script
├── experimental_results_summary.xlsx# Multi-sheet workbook compiling thesis Tables 1 through 5

├── comparison.png                   # Precision–Recall (P-R) curves comparing YOLOv11-OBB and AFA-YOLOv11-OBB
├── comparison2.png                  # Qualitative visual detection comparisons on AI-TOD aerial patches
├── requirements.txt                 # Project environment dependencies
└── readme.md                        # Documentation and reproduction guide

⚙️ Environment Setup

Experiments were developed under Python 3.10, PyTorch 2.1.2 with CUDA 12.1 acceleration, and Ultralytics YOLOv11 (v8.3), matching the experimental setup in Section 4.3 of the thesis.
Setup Instructions:
# 1. Create and activate a virtual environment
python -m venv .venv

# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

🔍 Model Architecture & Parameter Verification

The script eval.py registers the custom modules (FCDM, DAF, HWT) into Ultralytics, instantiates the architecture, and outputs the parameter and layer breakdown.

No dataset or pre-trained weights are required for this check:
# Verify the AI-TOD architecture configuration:
python eval.py --dataset aitod --cfg yolov11-obb_aitod.yaml

# Verify the DOTA-v1.0 architecture configuration:
python eval.py --dataset dota --cfg yolov11-obb_dota.yaml

Complexity Breakdown (Section 4.5):

    Layers: 208 layers.

    Parameters: 2,741,411 parameters (~2.74 M, matching the ~2.7 M reported in the thesis).

    Computational Cost: ~6.3 GFLOPs at standard 640×640 benchmark resolution (and 10.6 GFLOPs at 800×800 input).

🚀 Training Pipelines

Both training scripts strictly enforce the deterministic parameters and data augmentation schedules documented in Sections 4.3 and 4.4 of the thesis:

    Epochs: 300 (with early-stopping patience = 50).

    Batch Size: 4.

    Random Seed: Deterministic execution with seed=0.

    Optimizer: SGD (lr0=0.01, lrf=0.01, momentum=0.937, weight_decay=0.0005, 3-epoch warmup).

    Augmentations: Mosaic (1.0), Mixup (0.2), Copy-Paste (0.2), random rotation perturbations, horizontal/vertical flips, and HSV jitter.

    Device: Automatically utilizes CUDA GPU 0 if available; falls back to CPU if no GPU is detected.

1. Train on AI-TOD (Tiny Target Regime)
python train_aitod.py
Image Size: 800×800 pixels.

Classes (8): Airplane, Bridge, Person, Ship, Storage Tank, Swimming Pool, Vehicle, Wind-mill.
2. Train on DOTA-v1.0 (Aerial Survey)
python train_dota.py
Image Size: 1024×1024 pixels (prepared with 200-pixel stride overlap).

Classes (15): The 15 categories specified in dataset_dota.yaml.

📊 Evaluation Protocol
Evaluation adheres strictly to the rotated bounding box (OBB) protocol with rotation angles parameterized within [0∘,90∘):

Rotated NMS: Confidence threshold = 0.25, IoU threshold = 0.70.

Benchmark Splits: AI-TOD is evaluated on the independent test split; DOTA-v1.0 is evaluated on the official validation split (Sections 4.1 & 4.2).
# Evaluate on AI-TOD (requires dataset and trained checkpoint)
python eval.py --dataset aitod --cfg yolov11-obb_aitod.yaml --data dataset_aitod.yaml --weights path/to/best_aitod.pt

# Evaluate on DOTA-v1.0 (requires dataset and trained checkpoint)
python eval.py --dataset dota --cfg yolov11-obb_dota.yaml --data dataset_dota.yaml --weights path/to/best_dota.pt

📈 Quantitative Results and Artifacts
    experimental_results_summary.xlsx: A multi-sheet Excel workbook compiling all quantitative evaluation data reported in the thesis:

        Sheet 1 (Table 1): DOTA-v1.0 per-class breakdown (Precision, Recall, mAP50, mAP50-95).

        Sheet 2 (Table 2): AI-TOD per-class breakdown.

        Sheet 3 (Table 3): Complete ablation study across all module combinations (Methods A, B, C).

        Sheets 4 & 5 (Tables 4 & 5): Benchmark comparisons against Faster R-CNN, RTMDet-tiny, YOLOv5n, and YOLOv8n.

Note on Execution Environment: As documented in Section 4.3, long-budget training runs (300 epochs) were conducted on an external dedicated GPU workstation (RTX 5070 GPU). In accordance with the thesis submission guidelines, large raw image datasets and multi-gigabyte weight checkpoints (.pt) are omitted from this source code archive, while all architecture definitions, training pipelines, evaluation scripts, and compiled result sheets are fully provided for reproducibility.