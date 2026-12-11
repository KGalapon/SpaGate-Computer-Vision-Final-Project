import numpy as np
import pandas as pd
import torch

from config import (
    DEVICE, CLASS_NAMES, DET_NUM_CLASSES, DET_BATCH_SIZE, FOG_TEST_SPLITS, MAIN_SCORES,
    EVAL_CONF, EVAL_NMS_IOU, EVAL_MAX_DET, EVAL_IOU,
)
from datasets.dataset_class import make_test_loader


def box_iou_numpy(box, boxes):
    # IoU = intersection / union, one box against many, all [x1, y1, x2, y2]
    inter_w = np.maximum(np.minimum(box[2], boxes[:, 2]) - np.maximum(box[0], boxes[:, 0]), 0)
    inter_h = np.maximum(np.minimum(box[3], boxes[:, 3]) - np.maximum(box[1], boxes[:, 1]), 0)
    inter_area = inter_w * inter_h

    box_area = (box[2] - box[0]) * (box[3] - box[1])
    boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter_area / np.maximum(box_area + boxes_area - inter_area, 1e-9)


def class_average_precision(detections, ground_truths, iou_threshold):
    """
    detections = list of (image_index, score, x1, y1, x2, y2) for one class, over all images
    ground_truths = image_index -> (K, 4) boxes of the same class
    """
    num_ground_truths = sum(len(boxes) for boxes in ground_truths.values())
    if num_ground_truths == 0:
        return None

    used = {i: np.zeros(len(boxes), dtype=bool) for i, boxes in ground_truths.items()}
    detections = sorted(detections, key=lambda detection: detection[1], reverse=True)

    true_positive = np.zeros(len(detections))
    false_positive = np.zeros(len(detections))
    for d, detection in enumerate(detections):
        image_index = detection[0]

        matched = False
        if image_index in ground_truths:
            ious = box_iou_numpy(np.array(detection[2:6]), ground_truths[image_index])
            best = int(np.argmax(ious))

            # each ground truth box can only be found once
            if ious[best] >= iou_threshold and not used[image_index][best]:
                used[image_index][best] = True
                matched = True

        if matched:
            true_positive[d] = 1
        else:
            false_positive[d] = 1

    cum_tp = np.cumsum(true_positive)
    cum_fp = np.cumsum(false_positive)
    recall = cum_tp / num_ground_truths
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[0.0], precision, [0.0]])

    # AP = area under the precision-recall curve, with precision made non-increasing
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])

    changed = np.where(recall[1:] != recall[:-1])[0]
    return float(np.sum((recall[changed + 1] - recall[changed]) * precision[changed + 1]))


def mean_average_precision(all_detections, all_ground_truths, iou_threshold=EVAL_IOU):
    """
    all_detections = one (n, 6) array per image, [x1, y1, x2, y2, confidence, class]
    all_ground_truths = one (m, 5) array per image, [x1, y1, x2, y2, class]
    """
    ap_per_class = {}

    for class_id in range(DET_NUM_CLASSES):
        class_detections = []
        class_ground_truths = {}

        for image_index in range(len(all_ground_truths)):
            ground_truth = all_ground_truths[image_index]
            class_boxes = ground_truth[ground_truth[:, 4] == class_id][:, :4]
            if len(class_boxes) > 0:
                class_ground_truths[image_index] = class_boxes

            detection = all_detections[image_index]
            for row in detection[detection[:, 5] == class_id]:
                class_detections.append((image_index, float(row[4]), row[0], row[1], row[2], row[3]))

        ap = class_average_precision(class_detections, class_ground_truths, iou_threshold)
        if ap is not None:
            ap_per_class[CLASS_NAMES[class_id]] = ap

    # mean over the classes that appear in the split
    return float(np.mean(list(ap_per_class.values()))), ap_per_class


@torch.no_grad()
def collect_predictions(model, loader):
    model.eval()
    all_detections, all_ground_truths = [], []

    for images, boxes_list in loader:
        detections = model.detect(images.to(DEVICE), EVAL_CONF, EVAL_NMS_IOU, EVAL_MAX_DET)
        for detection, boxes in zip(detections, boxes_list):
            all_detections.append(detection.float().cpu().numpy())
            all_ground_truths.append(boxes.numpy())
    return all_detections, all_ground_truths


def metrics_from_predictions(all_detections, all_ground_truths):
    map_value, ap_per_class = mean_average_precision(all_detections, all_ground_truths)

    metrics = {"map50": map_value}
    for class_name, ap in ap_per_class.items():
        metrics[f"ap50_{class_name}"] = ap
    return metrics


def evaluation(model, loader):
    return metrics_from_predictions(*collect_predictions(model, loader))


def evaluate_splits(model, splits=FOG_TEST_SPLITS, batch_size=DET_BATCH_SIZE):
    """
    splits = any of test_foggy, test_clean, rtts, and test_<weather> with the combined dataset
    returns one row per split and one row per main score (score_clean, score_foggy, score_bad_weather)
    """
    model = model.to(DEVICE)

    test_rows = []
    predictions = {}
    for split in splits:
        all_detections, all_ground_truths = collect_predictions(model, make_test_loader(split, batch_size))
        predictions[split] = (all_detections, all_ground_truths)
        metrics = metrics_from_predictions(all_detections, all_ground_truths)
        print(f"{split} | mAP@0.5 {metrics['map50']:.4f}")
        test_rows.append({"split": split, **metrics})

    # main scores pool the images of their splits, and are skipped if one of the splits was not evaluated
    main_values = {}
    for score_name, members in MAIN_SCORES.items():
        if len(members) == 0 or any(member not in predictions for member in members):
            continue
        pooled_detections, pooled_ground_truths = [], []
        for member in members:
            pooled_detections += predictions[member][0]
            pooled_ground_truths += predictions[member][1]
        metrics = metrics_from_predictions(pooled_detections, pooled_ground_truths)
        test_rows.append({"split": f"score_{score_name}", **metrics})
        main_values[score_name] = metrics["map50"]

    if main_values:
        print("main scores mAP@0.5 | " + " | ".join(f"{name} {value:.4f}" for name, value in main_values.items()))
    return pd.DataFrame(test_rows)