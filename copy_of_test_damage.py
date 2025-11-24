# test_damage.py

from ultralytics import YOLO
import torch
import subprocess
import os

def show_gpu_info():
    """Optional: print GPU info if nvidia-smi is available."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, check=True
        )
        print(result.stdout)
    except FileNotFoundError:
        print("nvidia-smi not found. Maybe no NVIDIA GPU or drivers not installed.")
    except subprocess.CalledProcessError as e:
        print("nvidia-smi returned an error:")
        print(e.stderr)

def main():
    # 1. (Optional) show GPU info
    show_gpu_info()

    # 2. Load base YOLOv8 model
    model = YOLO("yolov8l.pt")  # make sure yolov8l weights are downloaded automatically

    # 3. Set your local path to data.yaml
    data_yaml_path = r"/path/to/CarDent/data.yaml"  # TODO: change this

    # 4. Train
    model.train(
        task="detect",
        data=data_yaml_path,
        epochs=5,
        imgsz=640
    )

if __name__ == "__main__":
    main()