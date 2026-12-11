import json

import pandas as pd
import torch
import torch.nn as nn

from config import (
    SEEDS, FOG_TEST_SPLITS, DEVICE, RESULTS_DIR, RUN_TAG, DATASET, MAIN_SCORES, SAMPLING,
    YOLO_WEIGHTS, GATE_DETACH_FILTER, GATE_LR_MULT, AUG_GROUPS,
    DET_LR, DET_BATCH_SIZE, DET_NUM_EPOCHS, DET_GRAD_CLIP,
)
from datasets.dataset_class import FogDataset, make_train_loader, make_test_loaders
from model.spagate import SpaGate
from model.yolo import FogYolo
from train import train_model
from evaluate import evaluate_splits


class IdentityPreproc(nn.Module):
    # returns the image as it is, for the detector-only baseline

    def forward(self, x):
        return x, torch.zeros(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device)


def build_model(seed):
    torch.manual_seed(seed)
    return FogYolo(SpaGate())


#RUN NAME
# results go to results/run_<run_name>_<seed>
detector = YOLO_WEIGHTS.replace(".pt", "")
extra = (f"_ep{DET_NUM_EPOCHS}" if DET_NUM_EPOCHS != 30 else "") + ("" if DATASET == "fog_416" else f"_{DATASET}") + ("" if SAMPLING == "none" else f"_sampling-{SAMPLING}")
run_name = f"spagate_{detector}_{RUN_TAG}{extra}_lr{DET_LR:g}"
print(f"run name: {run_name} | seeds: {SEEDS}")
print(f"dataset: {DATASET} | sampling: {SAMPLING} | augmentation groups: {sorted(AUG_GROUPS)}")
print(f"test splits: {FOG_TEST_SPLITS}")
print("main scores: " + " | ".join(f"{name} = {splits if splits else 'not used with this dataset'}" for name, splits in MAIN_SCORES.items()))

out_dir = RESULTS_DIR / f"summary_{run_name}"
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "config.json", "w") as f:
    json.dump({
        "run_name": run_name, "dataset": DATASET, "sampling": SAMPLING, "aug_groups": sorted(AUG_GROUPS),
        "test_splits": FOG_TEST_SPLITS, "main_scores": MAIN_SCORES, "detector": YOLO_WEIGHTS,
        "gate_detach_filter": GATE_DETACH_FILTER, "lr": DET_LR, "gate_lr_mult": GATE_LR_MULT,
        "batch_size": DET_BATCH_SIZE, "epochs": DET_NUM_EPOCHS, "grad_clip": DET_GRAD_CLIP, "seeds": SEEDS,
    }, f, indent=2)


#DATA CHECK
train_set = FogDataset("train", use_flip=True)
image, boxes = train_set[0]
num_weather_train = len(train_set.can_fog) - sum(train_set.can_fog)
print(f"train images: {len(train_set)} (fog_416 {len(train_set) - num_weather_train}, bad weather {num_weather_train}) | image: {tuple(image.shape)} | boxes: {tuple(boxes.shape)}")
for split in FOG_TEST_SPLITS:
    print(f"{split}: {len(FogDataset(split))} images")

# train_model builds its own loaders, these are only a check
train_loader = make_train_loader(SEEDS[0])
images, boxes_list = next(iter(train_loader))
print(f"images: {tuple(images.shape)} | boxes in the first image: {tuple(boxes_list[0].shape)}")
print(f"steps/epoch: {len(train_loader)}")
for split, loader in make_test_loaders().items():
    print(f"{split}: {len(loader)} steps")


#BASELINES
model = build_model(SEEDS[0]).to(DEVICE)
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"trainable params: {trainable_params:,} | frozen params: {frozen_params:,}")

# the detector alone, this is the number training has to beat
trained_preproc = model.preproc
model.preproc = IdentityPreproc()
identity_metrics = evaluate_splits(model)
model.preproc = trained_preproc
print("identity baseline (no preproc):")
print(identity_metrics.to_string(index=False), flush=True)
identity_metrics.to_csv(out_dir / "identity_baseline.csv", index=False)

# untrained is not the identity, every gate starts at 0.2 so the six filters are averaged
untrained_metrics = evaluate_splits(model)
print("untrained preproc:")
print(untrained_metrics.to_string(index=False), flush=True)
untrained_metrics.to_csv(out_dir / "untrained_preproc.csv", index=False)


#TRAIN AND TEST, ONE MODEL PER SEED
all_metrics = []
for i, seed in enumerate(SEEDS):
    if i > 0:
        model = build_model(seed)
    test_metrics = train_model(model, seed, run_name).copy()
    test_metrics.insert(0, "seed", seed)
    all_metrics.append(test_metrics)
    print(f"seed {seed} done")
    print(test_metrics.to_string(index=False), flush=True)

    # saved after every seed
    pd.concat(all_metrics, ignore_index=True).to_csv(out_dir / "per_seed_test_metrics.csv", index=False)


#SUMMARY OVER SEEDS
results = pd.concat(all_metrics, ignore_index=True)
metric_cols = [c for c in results.columns if c.startswith("map50") or c.startswith("ap50")]
summary = results.groupby("split")[metric_cols].agg(["mean", "std"])
summary.to_csv(out_dir / "summary_over_seeds.csv")
print(f"mean and std over {len(SEEDS)} seed(s):")
print(summary["map50"].round(4).to_string())

# to test one split on its own with a saved preprocessor:
# model.preproc.load_state_dict(torch.load(f"results/run_{run_name}_42/checkpoints/preproc_last.pt", map_location="cuda"))
# print(evaluate_splits(model, splits=["rtts"]).to_string(index=False))