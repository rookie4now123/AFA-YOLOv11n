from ultralytics import YOLO
from ultralytics.nn import tasks
import modules

# INJECT CUSTOM MODULE INTO YOLOv11
tasks.FCDM = modules.FCDM
tasks.HWT = modules.HWT
tasks.DAF = modules.DAF
print("✅ Module successfully injected!\n")

print("🧠 STEP 2: Building Custom YOLOv11-OBB Architecture...")
model = YOLO("yolov11-obb_aitod.yaml") 

if __name__ == '__main__':
    print("🔥 STEP 3: Starting Training Process...")
    # NOTE: Ensure your dataset annotations are formatted for OBB!
    # Format: `class_id x1 y1 x2 y2 x3 y3 x4 y4`
    model.train(
        data="dataset_aitod.yaml", 
        epochs=300, 
        imgsz=800, 
        batch=4,
        device='cpu', # Use '0' for GPU or 'cpu' if no GPU available
        seed=0,
        deterministic=True,

        optimizer="SGD",       
        momentum=0.937,        
        weight_decay=0.0005,   
        lr0=0.01,              
        lrf=0.01,              
        patience=50,           
        
        copy_paste=0.2,
        mosaic=1.0,
        mixup=0.2,
        degrees=180.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4
    )