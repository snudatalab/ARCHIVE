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

# --- config module ---


@dataclass(frozen=True)
class ArchiveConfig:
    data_path: str = "data/data.json"
    generation_log_dir: str = "archive/shelf_generations"
    generation_log_path: str = ""
    evaluations_dir: str = "archive/evaluations"

    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1
    seed: int = 42

    model_name: str = "microsoft/deberta-v3-base"
    nli_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    llm_model: str = "gpt-4o"

    def __post_init__(self):
        # Auto-build generation log path from selected LLM model.
        if not self.generation_log_path:
            safe_model = self.llm_model.replace("/", "-")
            auto_path = os.path.join(
                self.generation_log_dir, f"{safe_model}_shelf_generations.json"
            )
            object.__setattr__(self, "generation_log_path", auto_path)

    llm_temperature: float = 0.7

    max_length: int = 64
    local_files_only: bool = False
    shelf_max_length: int = 256

    desk_batch_size: int = 16
    shelf_batch_size: int = 16
    num_workers: int = 2

    desk_epochs: int = 8
    desk_lr: float = 2e-4
    desk_weight_decay: float = 0.01
    desk_max_grad_norm: float = 1.0

    k_answers: int = 10
    gate_hidden_dim: int = 64
    shelf_head_hidden: int = 128
    shelf_pool_proj_dim: int = 128
    shelf_epochs: int = 200
    shelf_head_lr: float = 1e-4
    shelf_weight_decay: float = 0.01
    lambda_inv: float = 1.0
    surface_detectable_threshold: float = 0.25

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CFG = ArchiveConfig()

SHELF_LABELS = ["knowledge-dependent ambiguity", "open-unambiguous", "closed-unambiguous"]
SHELF_LABEL2ID = {k: i for i, k in enumerate(SHELF_LABELS)}
SHELF_ID2LABEL = {i: k for k, i in SHELF_LABEL2ID.items()}
FINAL_LABELS = ["surface-detectable ambiguity"] + SHELF_LABELS
