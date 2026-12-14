import argparse
import sys
import os
import torch
from ultralytics import YOLO
from ultralytics.nn import tasks

# ----------------------------------------------------------------------
# 1. Inject Custom Proposed Architectural Modules
# ----------------------------------------------------------------------
try:
    import modules
    print("🚀 Registering custom AFA-YOLO modules...")
    tasks.FCDM = modules.FCDM
    tasks.HWT = modules.HWT
    tasks.DAF = modules.DAF
    print("✅ Successfully registered FCDM, DAF, and HWT into Ultralytics tasks!\n")
except ImportError:
    print("⚠️ Warning: 'modules.py' not found in path. Ensure it is placed in the models/ or root directory.")


def parse_args():
    parser = argparse.ArgumentParser(description="AFA-YOLOv11-OBB Evaluation Pipeline")
    parser.add_argument('--dataset', type=str, default='aitod', choices=['aitod', 'dota'],
                        help="Benchmark dataset to evaluate: 'aitod' or 'dota'")
    parser.add_argument('--weights', type=str, default='',
                        help="Path to trained .pt weights checkpoint. If empty, runs architecture verification.")
    parser.add_argument('--cfg', type=str, default='',
                        help="Path to model architecture YAML (e.g., configs/afa_yolov11_aitod.yaml)")
    parser.add_argument('--data', type=str, default='',
                        help="Path to dataset configuration YAML (e.g., configs/ai_tod.yaml)")
    parser.add_argument('--device', type=str, default='',
                        help="Inference device: '0' for GPU or 'cpu'")
    parser.add_argument('--save_json', action='store_true', default=False,
                        help="Save results in standard COCO-style JSON format")
    return parser.parse_args()


def main():
    args = parse_args()

    # Determine Device
    if args.device:
        device = args.device
    else:
        device = 0 if torch.cuda.is_available() else 'cpu'

    # ------------------------------------------------------------------
    # 2. Benchmark-Specific Configurations (Thesis Sec 4.1 - 4.4)
    # ------------------------------------------------------------------
    if args.dataset == 'aitod':
        print("📌 Selected Benchmark: AI-TOD (8 classes, micro-target regime)")
        data_yaml = args.data if args.data else "dataset_aitod.yaml"
        model_cfg = args.cfg if args.cfg else "yolov11-obb_aitod.yaml"
        img_size = 800         # Mean target size 12.8px, normalized to 800x800 (Sec 4.1)
        split = "test"         # AI-TOD independent test set (Sec 4.1 & 4.2)
    else:
        print("📌 Selected Benchmark: DOTA-v1.0 (15 classes, aerial survey)")
        data_yaml = args.data if args.data else "dataset_dota.yaml"
        model_cfg = args.cfg if args.cfg else "yolov11-obb_dota.yaml"
        img_size = 1024        # Sliced 1024x1024 patches with 200px overlap (Sec 4.1 & 4.3)
        split = "val"          # Official DOTA-v1.0 validation set (Sec 4.1 & 4.2)

    # ------------------------------------------------------------------
    # 3. Model Loading & Architecture Verification
    # ------------------------------------------------------------------
    if args.weights and os.path.exists(args.weights):
        print(f"📦 Loading trained weights checkpoint: {args.weights}")
        model = YOLO(args.weights, task='obb')
    else:
        print(f"📄 No checkpoint provided. Initializing from architecture configuration: {model_cfg}")
        if not os.path.exists(model_cfg):
            # Fallback to local yaml if in current folder
            model_cfg = "afa_yolov11_aitod.yaml" if args.dataset == 'aitod' else "afa_yolov11_dota.yaml"
        model = YOLO(model_cfg, task='obb')

    # Print model parameter count and GFLOPs summary
    print("\n" + "="*50)
    print("🔍 Model Architecture & Complexity Summary:")
    model.info(detailed=False, imgsz=640)
    print("="*50 + "\n")

    # If no weights or dataset provided, stop after architecture verification
    if not args.weights or not os.path.exists(data_yaml):
        print(f"💡 Architecture verification complete. To execute full metric validation,")
        print(f"   provide the trained weights via '--weights best.pt' and valid dataset paths in '{data_yaml}'.\n")
        return

    # ------------------------------------------------------------------
    # 4. Execute Evaluation Pipeline (Strictly Thesis Settings)
    # ------------------------------------------------------------------
    print(f"🚀 Starting Rotated Bounding Box (OBB) Evaluation on {args.dataset.upper()}...")
    metrics = model.val(
        data=data_yaml,
        imgsz=img_size,
        split=split,
        batch=4,
        device=device,
        
        # Thesis Oriented NMS & Evaluation Protocols (Sec 4.3 & 4.4)
        conf=0.25,             # Confidence threshold = 0.25
        iou=0.70,              # NMS IoU threshold = 0.70
        plots=True,            # Generates PR curves, confusion matrices, and detection samples
        save_json=args.save_json
    )

    # ------------------------------------------------------------------
    # 5. Output Summary Metrics (Precision, Recall, mAP50, mAP50-95)
    # ------------------------------------------------------------------
    print("\n" + "="*50)
    print(f"📊 Quantitative Results on {args.dataset.upper()} ({split} split):")
    print(f"   - Precision (P):    {metrics.box.mp * 100:.2f}%")
    print(f"   - Recall (R):       {metrics.box.mr * 100:.2f}%")
    print(f"   - mAP@0.50:         {metrics.box.map50 * 100:.2f}%")
    print(f"   - mAP@0.50:0.95:    {metrics.box.map * 100:.2f}%")
    print("="*50 + "\n")


if __name__ == '__main__':
    main()