"""
models.py — ARCHIVE model components.

Contains:
  - DESKModel: binary detectability classifier (Stage 1)
  - ProjectionMLP: query embedding projection
  - QueryGatedRefiner: query-gated NLI relation refiner (Stage 2 core)
  - ClassifyMLP: ambiguity type classifier (Stage 2 output)
  - SHELFHead: full Stage 2 head combining the above
"""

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
from utils import mean_pool_hidden_states


# ── DESK (Stage 1) ───────────────────────────────────────────────────────────


class DESKModel(nn.Module):
    def __init__(
        self, model_name: str, dropout_p: float = 0.1, local_files_only: bool = False
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout_p)
        self.classifier = nn.Linear(hidden, 1)

    def encode(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pool_hidden_states(out.last_hidden_state, attention_mask)
        return self.dropout(pooled)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        pooled = self.encode(input_ids, attention_mask)
        logits = self.classifier(pooled)
        return logits, pooled


# ── Shared building blocks ───────────────────────────────────────────────────


class ProjectionMLP(nn.Module):
    """Single linear projection with ReLU — reduces query embedding to pool_proj_dim
    before fusion with the answer conflict matrix S."""
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ClassifyMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


# ── SHELF (Stage 2) ─────────────────────────────────────────────────────────


class QueryGatedRefiner(nn.Module):
    """Query-gated per-cell NLI relation refiner (gate-only).

    Raw NLI models evaluate answer pairs without question context, causing
    context-blind labeling — diverse valid answers to open-ended questions
    are incorrectly marked as contradictions.

    A single multiplicative gate learns per-channel scaling from the query:
      S̃_ij = softmax(log(S_ij + ε) ⊙ g(h_q))

    Where g(h_q) = 2·σ(MLP(h_q_proj)) ∈ (0,2)³ acts as a power transform:
      - g > 1: sharpen (amplify dominant signal)
      - g < 1: flatten (suppress)
      - g = 1: identity (S̃ = S)
    """

    def __init__(self, h_q_proj_dim: int, hidden: int = 32, nli_classes: int = 3):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(h_q_proj_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, nli_classes),
        )

    def forward(self, S: torch.Tensor, h_q_proj: torch.Tensor) -> torch.Tensor:
        """
        Args:
            S:        (B, k, k, 3)  raw NLI probability grid
            h_q_proj: (B, d)        projected query embedding

        Returns:
            logits:   (B*k*k, 3)    raw logits (pre-softmax)
        """
        B, k, _, nli_c = S.shape

        S_logits = torch.log(S + 1e-8)                       # (B, k, k, 3)
        gate = 2.0 * torch.sigmoid(self.gate_net(h_q_proj))  # (B, 3)
        gate = gate[:, None, None, :]                        # (B, 1, 1, 3)
        gated_logits = (S_logits * gate).reshape(-1, nli_c)  # (B*k*k, 3)
        return gated_logits


class SHELFHead(nn.Module):
    """SHELF classification head: gate-only refinement + query concat.

    Flow:
      1. h_q → ProjectionMLP         → h_q_proj (pool_proj_dim)
      2. log(S_ij) · gate(h_q_proj)  → S̃ logits → softmax → S̃ probs
      3. [S̃_flat || h_q_proj]       → ClassifyMLP → class logits
    """

    def __init__(
        self,
        h_q_dim: int,
        k: int,
        gate_hidden: int,
        head_hidden: int,
        pool_proj_dim: int = 128,
        num_classes: int = 3,
        nli_classes: int = 3,
    ):
        super().__init__()
        self.k = k
        self.nli_classes = nli_classes

        self.projection_mlp = ProjectionMLP(h_q_dim, pool_proj_dim)
        self.relation_mlp = QueryGatedRefiner(
            h_q_proj_dim=pool_proj_dim,
            hidden=gate_hidden,
            nli_classes=nli_classes,
        )

        s_dim = k * k * nli_classes
        fused_dim = s_dim + pool_proj_dim
        self.classify_mlp = ClassifyMLP(fused_dim, head_hidden, num_classes)

    def forward(self, h_q: torch.Tensor, S: torch.Tensor):
        B = S.size(0)
        k = S.size(1)
        nli_c = self.nli_classes

        h_q_proj = self.projection_mlp(h_q)
        cell_logits = self.relation_mlp(S, h_q_proj)
        S_tilde_probs = F.softmax(cell_logits, dim=-1)

        # Zero out the diagonal: self-relations carry no per-sample signal
        # and the paper's S̃ figures are drawn under this convention.
        S_tilde_4d = S_tilde_probs.reshape(B, k, k, nli_c).clone()
        diag_zero = torch.zeros(nli_c, device=S.device)
        for i in range(k):
            S_tilde_4d[:, i, i, :] = diag_zero
        S_tilde_probs = S_tilde_4d.reshape(-1, nli_c)

        S_tilde_for_cls = S_tilde_probs.reshape(B, -1)
        fused = torch.cat([S_tilde_for_cls, h_q_proj], dim=-1)
        class_logits = self.classify_mlp(fused)

        return class_logits, cell_logits, S_tilde_probs
