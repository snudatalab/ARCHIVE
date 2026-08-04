import json
import os
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from config import ArchiveConfig, CFG, DEVICE, SHELF_LABELS, SHELF_LABEL2ID, SHELF_ID2LABEL, FINAL_LABELS
from data import *
from models import *
from utils import *

# --- train_desk module ---


def evaluate_desk(model: nn.Module, loader: DataLoader) -> Dict[str, float]:
    model.eval()
    all_logits, all_targets = [], []
    total_loss = 0.0
    total_n = 0
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        targets = batch["labels"].to(DEVICE)

        logits, _ = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(logits, targets)

        all_logits.append(logits.detach().cpu())
        all_targets.append(targets.detach().cpu())
        total_loss += float(loss.item())
        total_n += targets.shape[0]

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    probs = torch.sigmoid(logits)

    metrics = binary_metrics_from_probs(
        probs, targets, threshold=CFG.surface_detectable_threshold
    )
    metrics["loss"] = total_loss / max(1, total_n)
    return metrics


def tune_desk_threshold(model: nn.Module, loader: DataLoader) -> float:
    """Sweep thresholds on the val set and return the one with the best binary F1.

    This is used post-training to select the routing cut-off for DESK without
    touching the frozen CFG.  CFG.surface_detectable_threshold is used as a
    fallback when the val set contains no positive examples.
    """
    model.eval()
    all_logits, all_targets = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            targets = batch["labels"].to(DEVICE)
            logits, _ = model(input_ids=input_ids, attention_mask=attention_mask)
            all_logits.append(logits.detach().cpu())
            all_targets.append(targets.detach().cpu())

    probs = torch.sigmoid(torch.cat(all_logits, dim=0))
    targets = torch.cat(all_targets, dim=0)

    best_f1 = -1.0
    best_thresholds = []

    print("\\n[DESK] Threshold sweep on val set:")
    print(f"  {'threshold':>9}  {'precision':>9}  {'recall':>6}  {'f1':>6}")
    for t in [round(v, 2) for v in torch.arange(0.05, 0.96, 0.05).tolist()]:
        m = binary_metrics_from_probs(probs, targets, threshold=t)
        
        if m["f1"] > best_f1 + 1e-6:
            best_f1 = m["f1"]
            best_thresholds = [t]
            mark = " <--"
        elif abs(m["f1"] - best_f1) <= 1e-6:
            best_thresholds.append(t)
            mark = " =="
        else:
            mark = ""
            
        print(f"  {t:>9.2f}  {m['precision']:>9.3f}  {m['recall']:>6.3f}  {m['f1']:>6.3f}{mark}")

    import statistics
    best_threshold = statistics.median(best_thresholds) if best_thresholds else CFG.surface_detectable_threshold

    print(f"[DESK] Tuned threshold: {best_threshold:.2f}  (val F1={best_f1:.3f})\\n")
    return best_threshold


def train_desk(
    model: nn.Module, train_loader: DataLoader, val_loader: DataLoader
) -> nn.Module:
    # Freeze encoder — only train the linear classifier head
    for p in model.encoder.parameters():
        p.requires_grad = False
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params, lr=CFG.desk_lr, weight_decay=CFG.desk_weight_decay
    )

    loss_fn = nn.BCEWithLogitsLoss()
    best_val_f1 = -1.0
    best_state = None

    for epoch in range(1, CFG.desk_epochs + 1):
        model.train()
        model.encoder.eval()  # keep encoder in eval mode (frozen BN/dropout)
        running_loss = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            targets = batch["labels"].to(DEVICE)

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = loss_fn(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG.desk_max_grad_norm)
            optimizer.step()
            running_loss += float(loss.item())

        val_metrics = evaluate_desk(model, val_loader)
        train_loss = running_loss / max(1, len(train_loader))
        print(
            f"[DESK] epoch {epoch}/{CFG.desk_epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | val_acc={val_metrics['accuracy']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state)
    return model
