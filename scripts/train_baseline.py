"""
Train vanilla YOLOv8 (no attention) on crack-det as baseline for fair comparison
with the CBAM-augmented variant. Uses the same locally modified ultralytics
codebase to ensure apples-to-apples comparison.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL_ULTRALYTICS_PARENT = ROOT / "YOLOv8-AM"
sys.path.insert(0, str(LOCAL_ULTRALYTICS_PARENT))
os.chdir(LOCAL_ULTRALYTICS_PARENT)

import warnings
warnings.filterwarnings("ignore")
from ultralytics import YOLO
import ultralytics
print(f"Using ultralytics from: {ultralytics.__file__}")
assert "YOLOv8-AM" in ultralytics.__file__

DATA_YAML = "/Users/liuzhixin/Desktop/BT-657/system/datasets/crack-det/crack-det.yaml"
MODEL_YAML = "ultralytics/cfg/models/v8/yolov8.yaml"  # vanilla, no attention
PROJECT = "/Users/liuzhixin/Desktop/BT-657/system/runs/baseline"

if __name__ == "__main__":
    print(f"Building vanilla model from {MODEL_YAML} ...")
    model = YOLO(MODEL_YAML)
    print("Starting training (from scratch, 1 epoch, MPS) ...")
    results = model.train(
        data=DATA_YAML,
        epochs=1,
        imgsz=640,
        batch=8,
        device="mps",
        project=PROJECT,
        name="run_vanilla",
        exist_ok=True,
        verbose=True,
        plots=True,
    )
    print(f"Done. Best weights: {results.save_dir}/weights/best.pt")
