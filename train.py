import os
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.optim as optim

from config import (
    RESULTS_DIR, DEVICE,
    DET_BATCH_SIZE, DET_NUM_EPOCHS, DET_LR, DET_LR_MIN, DET_WEIGHT_DECAY, DET_GRAD_CLIP, GATE_LR_MULT,
)
from datasets.dataset_class import make_train_loader
from logger import logger
from evaluate import evaluate_splits

MB = 1024 ** 2
NUM_DIAG_BATCHES = 8


def make_yolo_batch(boxes_list, images):
    """
    boxes_list = one (N, 5) tensor per image, [x1, y1, x2, y2, class] in pixels
    images = (B, 3, H, W)
    returns the format of the ultralytics loss: every box in one list, normalised [x_center, y_center, w, h]
    """
    height, width = images.shape[2], images.shape[3]

    batch_idx, cls, bboxes = [], [], []
    for i, boxes in enumerate(boxes_list):
        if boxes.shape[0] == 0:
            continue
        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        batch_idx.append(torch.full((boxes.shape[0],), float(i)))
        cls.append(boxes[:, 4])
        bboxes.append(torch.stack([(x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height], dim=1))

    # a batch where no image has a box
    if len(bboxes) == 0:
        batch_idx, cls, bboxes = [torch.zeros(0)], [torch.zeros(0)], [torch.zeros(0, 4)]

    return {
        "batch_idx": torch.cat(batch_idx).to(images.device),
        "cls": torch.cat(cls).to(images.device),
        "bboxes": torch.cat(bboxes).to(images.device),
    }


def train_model(model, seed, model_name, lr=DET_LR, batch_size=DET_BATCH_SIZE, num_epochs=DET_NUM_EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = model.to(DEVICE)
    train_loader = make_train_loader(seed, batch_size)
    print(f"steps/epoch: {len(train_loader)} | batch_size: {batch_size} | lr: {lr}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0, "No trainable parameters: check requires_grad"
    print(f"trainable params: {sum(p.numel() for p in trainable):,}")

    # gates get a lower lr than the rest
    gate_ids = {id(p) for gate in model.preproc.gates for p in gate.parameters()}
    optimizer = optim.Adam([
        {"params": [p for p in trainable if id(p) not in gate_ids], "lr": lr},
        {"params": [p for p in trainable if id(p) in gate_ids], "lr": lr * GATE_LR_MULT},
    ], weight_decay=DET_WEIGHT_DECAY)

    # lr_t = eta_min + (lr - eta_min) * (1 + cos(pi * t / T)) / 2, stepped once per epoch
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=DET_LR_MIN)

    folder = f"run_{model_name}_{seed}"
    log = logger(folder, RESULTS_DIR)
    log.save()

    checkpoint_dir = Path(RESULTS_DIR) / folder / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    process = psutil.Process(os.getpid())
    use_cuda = torch.cuda.is_available()

    #DIAGNOSTICS
    # a few fixed batches, so the numbers can be compared between epochs
    diag_data = [(imgs, boxes) for _, (imgs, boxes) in zip(range(NUM_DIAG_BATCHES), train_loader)]

    def diag_eval(use_preproc):
        total_loss, total_diff, omega_sum = 0.0, 0.0, 0.0
        gate_mean_sum, gate_std_sum = 0.0, 0.0
        for d_imgs, d_boxes in diag_data:
            d_imgs = d_imgs.to(DEVICE)
            if use_preproc:
                enh, G = model.enhance(d_imgs)
                omega_sum += model.preproc.defog_omega(d_imgs)
                gate_mean_sum = gate_mean_sum + G.mean(dim=(0, 2, 3)).cpu().numpy()
                # std over the pixels, 0 means the gate is flat
                gate_std_sum = gate_std_sum + G.std(dim=(2, 3)).mean(dim=0).cpu().numpy()
                total_diff += (enh - d_imgs).abs().mean().item()
            else:
                enh = d_imgs
            d_batch = make_yolo_batch(d_boxes, enh)
            d_batch["img"] = enh
            d_loss, _ = model.yolo.loss(d_batch)
            total_loss += d_loss.sum().item() / enh.shape[0]
        n = len(diag_data)
        return total_loss / n, total_diff / n, gate_mean_sum / n, gate_std_sum / n, omega_sum / n

    model.eval()
    with torch.no_grad():
        baseline_loss = diag_eval(False)[0]
    model.train()
    print("gate order:", model.preproc.names, flush=True)
    print(f"identity baseline loss on {NUM_DIAG_BATCHES} fixed batches: {baseline_loss:.4f}", flush=True)

    #TRAIN
    for epoch in range(num_epochs):
        model.train()
        train_loss_sum, n_train = 0, 0
        gate_grad_sum = torch.zeros(len(model.preproc.gates), device=DEVICE)
        epoch_lr = optimizer.param_groups[0]["lr"]

        if use_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()

        for images, boxes_list in train_loader:
            images = images.to(DEVICE)
            batch = make_yolo_batch(boxes_list, images)
            n_train += images.size(0)

            train_loss = model.compute_loss(images, batch)

            optimizer.zero_grad()
            train_loss.backward()

            # a gate grad of exactly 0 means the gate is dead
            for g, gate in enumerate(model.preproc.gates):
                if gate.out.weight.grad is not None:
                    gate_grad_sum[g] += gate.out.weight.grad.norm()
            torch.nn.utils.clip_grad_norm_(trainable, DET_GRAD_CLIP)
            optimizer.step()

            train_loss_sum += train_loss.item() * images.size(0)

        scheduler.step()

        if use_cuda:
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - start
        train_loss = train_loss_sum / n_train
        peak = torch.cuda.max_memory_allocated() / MB if use_cuda else 0.0
        ram_mb = process.memory_info().rss / MB

        log.update({
            'epoch': [epoch + 1],
            'train_loss': [train_loss],
            's/epoch': [epoch_time],
            'lr': [epoch_lr],
            'batch_size': [batch_size],
            'vram_use': [peak],
            'ram_use': [ram_mb],
        })
        print(f"Epoch {epoch + 1}/{num_epochs} | train {train_loss:.4f} | lr {epoch_lr:.2e} | {epoch_time:.1f}s | VRAM {peak:.0f}MB | RAM {ram_mb:.0f}MB")

        model.eval()
        with torch.no_grad():
            enh_loss, enh_diff, gate_mean, gate_std, omega = diag_eval(True)
            print("gate mean:", gate_mean.round(4))
            print("gate std :", gate_std.round(4))
            print("gate grad:", (gate_grad_sum / len(train_loader)).cpu().numpy().round(6))
            print("mean |enhanced - input|:", round(enh_diff, 5), "| defog omega:", round(omega, 4))
            print(f"fixed-batch loss: enhanced {enh_loss:.4f} | identity {baseline_loss:.4f}", flush=True)
        model.train()

        # only the preprocessor is saved, yolo is reloaded from its weights file, the last epoch is kept
        torch.save(model.preproc.state_dict(), checkpoint_dir / "preproc_last.pt")

    #TEST
    test_metrics = evaluate_splits(model, batch_size=batch_size)
    log.save_test(test_metrics)
    return test_metrics