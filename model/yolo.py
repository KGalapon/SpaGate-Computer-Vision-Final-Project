import copy

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

from config import DET_NUM_CLASSES, CLASS_NAMES, YOLO_WEIGHTS


class FogYolo(nn.Module):
    # the preprocessor in front of a frozen YOLO, only the preprocessor is trained

    def __init__(self, preproc, num_classes=DET_NUM_CLASSES):
        super().__init__()
        self.preproc = preproc

        # same architecture as the COCO model with a 5 class head
        pretrained = YOLO(YOLO_WEIGHTS).model
        self.yolo = DetectionModel(copy.deepcopy(pretrained.yaml), nc=num_classes, verbose=False)
        self.yolo.load(pretrained, verbose=False)

        # copy the COCO rows of our classes into the new classification layers
        coco_ids = [coco_id for name in CLASS_NAMES for coco_id, coco_name in pretrained.names.items() if coco_name == name]
        assert len(coco_ids) == len(CLASS_NAMES), "a class name was not found in the pretrained model's names"

        for new_branch, old_branch in zip(self.yolo.model[-1].cv3, pretrained.model[-1].cv3):
            new_conv, old_conv = new_branch[-1], old_branch[-1]
            assert new_conv.in_channels == old_conv.in_channels, "the classification branches have different widths"
            with torch.no_grad():
                new_conv.weight.copy_(old_conv.weight[coco_ids])
                new_conv.bias.copy_(old_conv.bias[coco_ids])

        self.yolo.names = dict(enumerate(CLASS_NAMES))
        self.yolo.args = get_cfg()

        for param in self.yolo.parameters():
            param.requires_grad_(False)
        self.yolo.eval()

    def train(self, mode=True):
        super().train(mode)
        # yolo stays in eval mode, otherwise its batchnorm statistics would keep changing
        self.yolo.eval()
        return self

    def enhance(self, images):
        return self.preproc(images)

    def compute_loss(self, images, batch):
        enhanced, _ = self.enhance(images)
        batch["img"] = enhanced
        loss, _ = self.yolo.loss(batch)
        return loss.sum() / images.shape[0]

    @torch.no_grad()
    def detect(self, images, conf_thres, iou_thres, max_det):
        enhanced, _ = self.enhance(images)
        preds = self.yolo(enhanced)
        return non_max_suppression(preds, conf_thres=conf_thres, iou_thres=iou_thres, max_det=max_det)

    def forward(self, images):
        enhanced, _ = self.enhance(images)
        return self.yolo(enhanced)