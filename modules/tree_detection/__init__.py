import os

import torch

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import MetadataCatalog
from detectron2.engine import DefaultPredictor
from detectron2.utils.logger import setup_logger

from config import TREE_DETECTOR_THRESHOLD

model_name = 'ResNext-101_fold_01.pth'

# Setup logger
setup_logger()

# Check device
if torch.cuda.is_available():
    device = 'cuda'
    print("CUDA device detected")
else:
    device = 'cpu'
    print("No CUDA detected, using CPU")

# Configuration setup

cfg = get_cfg()
cfg.INPUT.MASK_FORMAT = "bitmask"
cfg.merge_from_file(model_zoo.get_config_file("COCO-Keypoints/keypoint_rcnn_X_101_32x8d_FPN_3x.yaml"))

cfg.DATASETS.TRAIN = ()
cfg.DATASETS.TEST = ()
cfg.DATALOADER.NUM_WORKERS = 8
cfg.SOLVER.IMS_PER_BATCH = 8
cfg.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = 256
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1
cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 1
cfg.MODEL.ROI_KEYPOINT_HEAD.NUM_KEYPOINTS = 5
cfg.MODEL.MASK_ON = True
cfg.MODEL.DEVICE = device

cfg.OUTPUT_DIR = './modules/tree_detection'
cfg.MODEL.WEIGHTS = os.path.join(cfg.OUTPUT_DIR, model_name)
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = TREE_DETECTOR_THRESHOLD
# cfg.INPUT.MIN_SIZE_TEST = 0  # no resize at test time

# set detector
predictor = DefaultPredictor(cfg)

# set metadata
tree_metadata = MetadataCatalog.get("my_tree_dataset").set(thing_classes=["Tree"],
                                                           keypoint_names=["kpCP", "kpL", "kpR", "AX1", "AX2"])

from detectron2.utils.visualizer import Visualizer


def detect_trees(frame):
    outputs = predictor(frame)
    tree_ROI = outputs['instances'].get('pred_keypoints').to("cpu").numpy()[:, :, :-1]
    return outputs, tree_ROI


def draw_overlay(frame, outputs):
    cpuoutput = outputs["instances"].to("cpu")
    v = Visualizer(frame[:, :, ::-1], metadata=tree_metadata, scale=1.0)
    v = v.draw_instance_predictions(cpuoutput)
    frame_with_overlay = v.get_image()[:, :, ::-1]

    return frame_with_overlay
