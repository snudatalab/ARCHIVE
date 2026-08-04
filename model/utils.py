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

# --- utils module ---


def binary_metrics_from_probs(
    probs: torch.Tensor, targets: torch.Tensor, threshold: float = 0.75
) -> Dict[str, float]:
    preds = (probs >= threshold).to(torch.int64).squeeze(-1)
    t = targets.to(torch.int64).squeeze(-1)

    tp = float(((preds == 1) & (t == 1)).sum().item())
    fp = float(((preds == 1) & (t == 0)).sum().item())
    fn = float(((preds == 0) & (t == 1)).sum().item())
    tn = float(((preds == 0) & (t == 0)).sum().item())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def multiclass_metrics(
    preds: List[str], targets: List[str], labels: List[str]
) -> Dict[str, float]:
    eps = 1e-12
    per_class = {}
    correct = 0
    for p, t in zip(preds, targets):
        if p == t:
            correct += 1

    for c in labels:
        tp = sum((p == c and t == c) for p, t in zip(preds, targets))
        fp = sum((p == c and t != c) for p, t in zip(preds, targets))
        fn = sum((p != c and t == c) for p, t in zip(preds, targets))
        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = 2.0 * precision * recall / (precision + recall + eps)
        per_class[c] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
        }

    macro_precision = float(np.mean([per_class[c]["precision"] for c in labels]))
    macro_recall = float(np.mean([per_class[c]["recall"] for c in labels]))
    macro_f1 = float(np.mean([per_class[c]["f1"] for c in labels]))
    accuracy = correct / max(1, len(targets))

    return {
        "accuracy": float(accuracy),
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }


def _to_easy(label: str) -> str:
    if label in {"closed-unambiguous", "open-unambiguous"}:
        return "unambiguous"
    if label in {"surface-detectable ambiguity", "knowledge-dependent ambiguity"}:
        return "ambiguous"
    return label


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def mean_pool_hidden_states(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom
