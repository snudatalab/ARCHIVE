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

# --- data module ---


def label_to_surface_detectable(label) -> float:
    if isinstance(label, list):
        return 1.0 if "surface-detectable ambiguity" in label else 0.0
    return 1.0 if label == "surface-detectable ambiguity" else 0.0


def normalize_shelf_label(sample: Dict) -> Optional[str]:
    label = sample.get("label", "")
    if label == "knowledge-dependent ambiguity":
        return "knowledge-dependent ambiguity"
    if label == "closed unambiguity":
        return "closed-unambiguous"
    if label == "open unambiguity":
        return "open-unambiguous"
    return None


def normalize_final_label(sample: Dict) -> Optional[str]:
    if label_to_surface_detectable(sample.get("label", "")) > 0.5:
        return "surface-detectable ambiguity"
    return normalize_shelf_label(sample)


def format_contexts(interpretations: List[Dict]) -> str:
    if not interpretations:
        return ""
    doc_to_texts = {}
    for interp in interpretations:
        for ctx in interp.get("context", []):
            doc_title = ctx.get("doc_title", "Unknown")
            text = ctx.get("text", "")
            if not text:
                continue
            if doc_title not in doc_to_texts:
                doc_to_texts[doc_title] = []
            if text not in doc_to_texts[doc_title]:
                doc_to_texts[doc_title].append(text)
    out_parts = []
    for doc_title, texts in doc_to_texts.items():
        if not texts:
            continue
        comp = f"[Source: {doc_title}]\n"
        comp += " [...]\n".join(texts)
        out_parts.append(comp)
    return "\n\n".join(out_parts)


def build_shelf_items(split_raw: List[Dict]) -> List[Dict]:
    items = []
    for idx, s in enumerate(split_raw):
        if label_to_surface_detectable(s.get("label", "")) > 0.5:
            continue

        mapped = normalize_shelf_label(s)
        if mapped is None:
            continue

        clarifs = []
        gt_answers = []
        for x in s.get("interpretations", []):
            c = x.get("clarification", "")
            if c is not None:
                clarifs.append(c)
                gt_answers.append(x.get("answers", []))
        if not clarifs:
            clarifs = ["other"]
            gt_answers = [[]]

        ctx = format_contexts(s.get("interpretations", []))
        if not ctx and s.get("passages"):
            ctx = "\n\n".join(s.get("passages"))

        items.append(
            {
                "id": str(s.get("id", idx)),
                "query": s.get("query", ""),
                "clarifications": clarifs,
                "gt_answers": gt_answers,
                "context": ctx,
                "label_id": SHELF_LABEL2ID[mapped],
                "label": mapped,
            }
        )
    return items


class DeskDataset(Dataset):
    def __init__(
        self, examples: Sequence[Dict], tokenizer: AutoTokenizer, max_length: int
    ):
        self.examples = list(examples)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ex = self.examples[idx]
        q = (ex.get("query") or "").strip()
        y = torch.tensor(
            [label_to_surface_detectable(ex.get("label", ""))], dtype=torch.float32
        )
        enc = self.tokenizer(
            q,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = y
        return item


class ShelfDataset(Dataset):
    def __init__(self, items: List[Dict]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def shelf_collate_fn(batch):
    return batch
