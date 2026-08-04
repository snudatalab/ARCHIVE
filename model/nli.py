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




# --- nli module ---


def load_frozen_nli(name: str):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForSequenceClassification.from_pretrained(name)
    for p in mdl.parameters():
        p.requires_grad = False
    mdl.eval().to(DEVICE)

    id2label = {int(k): v.lower() for k, v in mdl.config.id2label.items()}
    entailment_ids = [i for i, v in id2label.items() if "entail" in v]
    if not entailment_ids:
        raise ValueError("Could not find entailment label id in NLI model config")
    entailment_id = entailment_ids[0]
    return tok, mdl, entailment_id


def batched_nli(a_list, b_list, nli_tok, nli_model):
    batch_size = 64
    probs_list = []
    import torch

    for i in range(0, len(a_list), batch_size):
        a_batch = a_list[i : i + batch_size]
        b_batch = b_list[i : i + batch_size]
        with torch.no_grad():
            batch = nli_tok(
                a_batch,
                b_batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256,
            ).to(nli_model.device)
            logits = nli_model(**batch).logits
            probs = torch.softmax(logits, dim=-1)
            probs_list.append(probs.cpu())
    if probs_list:
        return torch.cat(probs_list, dim=0)
    return torch.empty(0, 3)


def build_conflict_matrix_S(
    answers: List[str], nli_tok, nli_model, entailment_id: int
) -> torch.Tensor:
    k = len(answers)
    nli_classes = len(nli_model.config.id2label)
    S = torch.zeros((k, k, nli_classes), dtype=torch.float32)

    pairs_list = []
    indices = []
    for i in range(k):
        for j in range(k):
            if i == j:
                continue
            if answers[i] == "Unknown" or answers[j] == "Unknown":
                continue
            pairs_list.append((answers[i], answers[j]))
            indices.append((i, j))

    if pairs_list:
        a_list = [p[0] for p in pairs_list]
        b_list = [p[1] for p in pairs_list]
        probs = batched_nli(a_list, b_list, nli_tok, nli_model)
        for offset, prob in enumerate(probs):
            i, j = indices[offset]
            S[i, j] = prob

    return S


def precompute_shelf_matrices(
    items: List[Dict],
    answer_cache: Dict[str, Dict],
    nli_tok,
    nli_model,
    entailment_id: int,
    n_replace: int = 1,
):
    from tqdm.auto import tqdm

    print(f"Precomputing S matrices for {len(items)} items (n_replace={n_replace})...")
    cache = {}
    for item in tqdm(items):
        sid = str(item["id"])
        item_dict = answer_cache[sid]
        answers = item_dict["answers"]
        distractors = item_dict.get("distractors_U", [])

        A_aug = answers.copy()
        replace_indices = []
        if distractors and n_replace > 0:
            counts = Counter(answers)
            # Prefer duplicate slots (answers that appear more than once)
            dup_indices = [i for i, ans in enumerate(answers) if counts[ans] > 1]
            # Fall back to any index if not enough duplicates
            all_indices = list(range(len(answers)))
            available = dup_indices if len(dup_indices) >= n_replace else all_indices

            n_actual = min(n_replace, len(available), len(distractors))
            chosen_indices = random.sample(available, n_actual)
            chosen_distractors = random.sample(distractors, n_actual)

            for idx, dist in zip(chosen_indices, chosen_distractors):
                A_aug[idx] = dist
                replace_indices.append(idx)

        S = build_conflict_matrix_S(answers, nli_tok, nli_model, entailment_id)
        if A_aug != answers:
            S_aug = build_conflict_matrix_S(A_aug, nli_tok, nli_model, entailment_id)
        else:
            S_aug = S.clone()

        cache[sid] = (S, S_aug, replace_indices)
    return cache

def encode_queries_for_shelf(
    queries: List[str], desk_model: DESKModel, desk_tokenizer
) -> torch.Tensor:
    tok = desk_tokenizer(
        queries,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=CFG.shelf_max_length,
    ).to(DEVICE)
    with torch.no_grad():
        h_q = desk_model.encode(tok["input_ids"], tok["attention_mask"])
    return h_q
