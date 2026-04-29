"""
Train YOLOv8 + ResBlock_CBAM (channel-spatial hybrid attention) on crack-det.
Uses the locally modified ultralytics from YOLOv8-AM/ which contains the
attention modules.
"""
import os
import sys
from pathlib import Path

# Make local YOLOv8-AM/ultralytics the active package (overrides pip install)
ROOT = Path(__file__).resolve().parent.parent
LOCAL_ULTRALYTICS_PARENT = ROOT / "YOLOv8-AM"
sys.path.insert(0, str(LOCAL_ULTRALYTICS_PARENT))
os.chdir(LOCAL_ULTRALYTICS_PARENT)

import warnings
warnings.filterwarnings("ignore")
from ultralytics import YOLO
import ultralytics
print(f"Using ultralytics from: {ultralytics.__file__}")
assert "YOLOv8-AM" in ultralytics.__file__, "Local modified ultralytics not loaded!"

DATA_YAML = "/Users/liuzhixin/Desktop/BT-657/system/datasets/crack-det/crack-det.yaml"
MODEL_YAML = "ultralytics/cfg/models/v8/yolov8_ResBlock_CBAM.yaml"
PROJECT = "/Users/liuzhixin/Desktop/BT-657/system/runs/cbam"

if __name__ == "__main__":
    print(f"Building model from {MODEL_YAML} ...")
    model = YOLO(MODEL_YAML)
    print("Loading pretrained yolov8n.pt weights as init ...")
    # Load pretrained weights (will skip layers that don't match due to attention)
    model = YOLO(MODEL_YAML).load("/Users/liuzhixin/Desktop/BT-657/system/yolov8n.pt")

    print("Starting training ...")
    results = model.train(
        data=DATA_YAML,
        epochs=1,
        imgsz=640,
        batch=8,
        device="mps",
        project=PROJECT,
        name="run_cbam",
        exist_ok=True,
        verbose=True,
        plots=True,
    )
    print("Training complete.")
    print(f"Best weights: {results.save_dir}/weights/best.pt")
