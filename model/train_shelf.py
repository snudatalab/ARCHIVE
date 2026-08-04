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
from nli import encode_queries_for_shelf
from utils import *

# --- train_shelf module ---




def configure_shelf_optimizers(desk_model: DESKModel, shelf_head: SHELFHead):
    for p in desk_model.classifier.parameters():
        p.requires_grad = False
    for p in desk_model.encoder.parameters():
        p.requires_grad = False
    optimizer = torch.optim.AdamW(
        list(shelf_head.parameters()),
        lr=CFG.shelf_head_lr,
        weight_decay=CFG.shelf_weight_decay,
    )
    return optimizer


def train_shelf_epoch(
    desk_model: DESKModel,
    shelf_head: SHELFHead,
    loader: DataLoader,
    optimizer,
    precomputed_matrices: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    desk_tokenizer,
    lambda_inv: float = None,
):
    _lambda_inv = CFG.lambda_inv if lambda_inv is None else lambda_inv
    desk_model.eval()
    shelf_head.train()
    total_loss = 0.0
    total_batches = 0
    for batch in loader:
        queries, labels = [], []
        S_list, S_aug_list, replace_idx_list = [], [], []
        for item in batch:
            sid = str(item["id"])
            S, S_aug, replace_idx = precomputed_matrices[sid]
            queries.append(item["query"])
            labels.append(item["label_id"])
            S_list.append(S)
            S_aug_list.append(S_aug)
            replace_idx_list.append(replace_idx)
        y = torch.tensor(labels, dtype=torch.long, device=DEVICE)
        S_batch = torch.stack(S_list).to(DEVICE)
        S_aug_batch = torch.stack(S_aug_list).to(DEVICE)
        h_q = encode_queries_for_shelf(queries, desk_model, desk_tokenizer)
        logits, cell_logits, S_tilde_probs = shelf_head(h_q, S_batch)

        # --- Classification-level invariance loss ---
        # Run forward pass on augmented S matrices
        logits_aug, _, _ = shelf_head(h_q, S_aug_batch)

        # KL(softmax(logits_aug) || softmax(logits).detach())
        has_aug = any(len(r) > 0 for r in replace_idx_list)
        if has_aug:
            p_clean = F.softmax(logits.detach(), dim=-1)
            log_p_aug = F.log_softmax(logits_aug, dim=-1)
            L_inv = F.kl_div(log_p_aug, p_clean, reduction="batchmean")
        else:
            L_inv = torch.tensor(0.0, device=DEVICE)

        L_ce = F.cross_entropy(logits, y)
        loss = L_ce + _lambda_inv * L_inv
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        total_batches += 1
    return total_loss / max(1, total_batches)


def eval_shelf_acc(
    desk_model: DESKModel,
    shelf_head: SHELFHead,
    loader: DataLoader,
    precomputed_matrices: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    desk_tokenizer,
):
    desk_model.eval()
    shelf_head.eval()
    correct = 0
    count = 0
    for batch in loader:
        queries, labels, S_list = [], [], []
        for item in batch:
            sid = str(item["id"])
            S, _, _ = precomputed_matrices[sid]
            queries.append(item["query"])
            labels.append(item["label_id"])
            S_list.append(S)
        y = torch.tensor(labels, dtype=torch.long, device=DEVICE)
        S_batch = torch.stack(S_list).to(DEVICE)
        h_q = encode_queries_for_shelf(queries, desk_model, desk_tokenizer)
        logits, _, _ = shelf_head(h_q, S_batch)
        preds = logits.argmax(dim=-1)
        correct += int((preds == y).sum().item())
        count += len(labels)
    return correct / max(1, count)
