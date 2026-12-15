import os
import pathlib

# 1. Windows & offline fixes (keep before importing ultralytics)
pathlib.PosixPath = pathlib.WindowsPath
os.environ["YOLO_AUTOINSTALL"] = "False"

import torch
from ultralytics import YOLO


def export_model():
    model_path = r".\weights\model-pt-290426.pt"
    new_names = {0: "shelf"}

    # 2. Patch class name inside the .pt file
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    print("Old names:", ckpt["model"].names)
    ckpt["model"].names = new_names
    if ckpt.get("ema"):
        ckpt["ema"].names = new_names
    torch.save(ckpt, model_path)

    # 3. Export to .engine offline (skip onnxslim)
    model = YOLO(model_path)
    engine_path = model.export(
        format="engine",
        device=0,
        half=True,
        dynamic=False,
        batch=4,
        imgsz=736,
        simplify=False,
    )

    # 4. Verify the exported .engine has the new class name
    exported_model = YOLO(engine_path, task="detect")
    print("New engine names:", exported_model.names)


if __name__ == "__main__":
    export_model()