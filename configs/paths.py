import os
from src.utils.system_paths import PROJECT_ROOT

# Our model checkpoint
DUOMO_CAM = str(PROJECT_ROOT / "data/checkpoints/duomo_cam")
DUOMO_WORLD = str(PROJECT_ROOT / "data/checkpoints/duomo_world")
DENSE_KPT_DIR = str(PROJECT_ROOT / "data/checkpoints/dense_kpt")
CONVERTER_DIR = str(PROJECT_ROOT / "data/checkpoints/converter")

# Third party checkpoints (for inference)
YOLO_PATH = str(PROJECT_ROOT / "data/third_party/yolo/yolov8x.pt")
SPEC_PATH = str(PROJECT_ROOT / "data/third_party/camcalib_sa_biased_l2.ckpt")
VITPOSE_PATH = str(PROJECT_ROOT / "data/third_party/vitpose-h-multi-coco.pth")
PHMR_DIR = str(PROJECT_ROOT / "data/third_party/phmr")
