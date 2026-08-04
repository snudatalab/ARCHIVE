#!/usr/bin/env python3
"""
ARCHIVE — Llama-2 backbone variant
====================================
Llama-2 backbone variant of the DESK → SHELF pipeline; uses a local Llama-2
HF model for SHELF answer generation. See the Qwen counterpart at
experiments/run_archive_qwen.py.

Produces three sets of results per seed corresponding to Table 1b's three
partitions:

  overall  — oracle context where available (CG prompt), CF prompt where not.
              All SHELF items.  → Table 1b "Overall" row.

  cf       — context stripped for all items (CF prompt throughout).
              Case-b answers reused from overall cache;
              case-a answers regenerated with CF prompt.
              All SHELF items.  → Table 1b "CF Partition" row.

  cg       — only case-a (context-grounded) SHELF items.
              Answers from the overall cache.
              SHELF trained & evaluated on CG-only items.
              → Table 1b "CG Partition" row.

Notes on the Llama-2 path
──────────────────────────────
• SHELF answer generations are produced by a local text-generation pipeline
  (batched, temperature=0.7, 5 rounds) rather than 5 sequential API calls.
• Completion-prefix prompt trick keeps outputs in well-formed JSON.
• Distractor generation also uses --model (loaded into vLLM during the
  `distractors` stage and freed before SHELF training).
• Separate overall and CF generation caches per backbone.
• One DESK per seed; three SHELF training+eval passes per seed.

Usage
──────
    CUDA_VISIBLE_DEVICES=0,1,2,3 python experiments/run_archive_llama2.py \\
        --model meta-llama/Llama-2-7b-chat-hf \\
        --seeds 42 123 456 \\
        --batch_size 8 \\
        2>&1 | tee experiments/logs/run_archive_llama2.log
"""

# ── Set CUDA_VISIBLE_DEVICES BEFORE importing torch ──────────────────────────
import argparse as _argparse
import sys as _sys

def _parse_device_ids():
    for i, arg in enumerate(_sys.argv):
        if arg == "--device_ids" and i + 1 < len(_sys.argv):
            return _sys.argv[i + 1]
    return None

_device_ids = _parse_device_ids()
if _device_ids is not None:
    import os as _os
    _os.environ["CUDA_VISIBLE_DEVICES"] = _device_ids
    print(f"[CUDA] CUDA_VISIBLE_DEVICES={_device_ids}")
# ─────────────────────────────────────────────────────────────────────────────

import json
import os
import random
from dataclasses import asdict
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
)

import sys
_repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_repo_root, "model"))


from config import CFG, DEVICE, SHELF_LABELS, SHELF_LABEL2ID, SHELF_ID2LABEL, FINAL_LABELS
from data import (
    DeskDataset, ShelfDataset, build_shelf_items,
    label_to_surface_detectable, normalize_final_label,
    normalize_shelf_label, format_contexts, shelf_collate_fn,
)
from generate_distractors import generate_all_distractors
from generation_llama2 import generate_k_answers_llama2
from models import DESKModel, SHELFHead
from nli import (
    build_conflict_matrix_S, load_frozen_nli,
    precompute_shelf_matrices, encode_queries_for_shelf, batched_nli,
)
from train_desk import train_desk, tune_desk_threshold
from train_shelf import (
    configure_shelf_optimizers, train_shelf_epoch, eval_shelf_acc,
)
from utils import _to_easy, _pct, binary_metrics_from_probs, multiclass_metrics
from torch.utils.data import DataLoader


# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_PATH       = CFG.data_path
EVALUATIONS_DIR = CFG.evaluations_dir
GEN_LOG_DIR     = CFG.generation_log_dir


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _sid_sort_key(rec: Dict):
    sid = rec.get("sample_id")
    try:    return (0, int(sid))
    except: return (1, str(sid))


def _write_sorted(logs: List[Dict], path: str, note: str):
    sorted_logs = sorted(logs, key=_sid_sort_key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(sorted_logs, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    print(f"{note}: wrote {len(sorted_logs)} records → {path}")


def _load_cache(path: str, k: int) -> Tuple[Dict[str, Dict], List[Dict]]:
    """Returns (cache_dict, raw_log_list)."""
    cache, logs = {}, []
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as f:
                logs = json.load(f)
            if not isinstance(logs, list):
                logs = []
        except Exception:
            logs = []
    for rec in logs:
        sid     = rec.get("sample_id")
        answers = rec.get("answers")
        if sid is not None and isinstance(answers, list) and len(answers) == k:
            cache[str(sid)] = {"answers": answers, "distractors_U": rec.get("distractors_U", [])}
    return cache, logs


def build_or_load_overall_cache(
    items: List[Dict],
    llm_pipe,
    gen_log_path: str,
    k: int, batch_size: int, temperature: float,
    gen_stages: bool,
) -> Dict[str, Dict]:
    """
    Case a (context non-empty) → CG prompt.
    Case b (context empty)     → CF prompt.
    All missing items generated in a single batched pipeline call.
    """
    cache, logs = _load_cache(gen_log_path, k)
    needed      = {str(item["id"]): item for item in items}
    missing     = [sid for sid in needed if sid not in cache]
    print(f"[Overall cache] {len(needed)-len(missing)}/{len(needed)} cached, "
          f"{len(missing)} missing → {gen_log_path}")
    if missing and not gen_stages:
        raise RuntimeError(f"{len(missing)} missing and 'gen' not in stages.")

    if missing:
        new_logs = []
        for i, sid in enumerate(missing, 1):
            item = needed[sid]
            q   = item["query"]
            ctx = item.get("context", "")
            mode_tag = "CG" if ctx.strip() else "CF"
            print(f"  [{i}/{len(missing)}] overall | id={sid} | [{mode_tag}] {q[:80]}", flush=True)
            answers = generate_k_answers_llama2(q, ctx, k, llm_pipe, batch_size, temperature)
            cache[str(sid)] = {"answers": answers, "distractors_U": []}
            new_logs.append({"sample_id": sid, "label": item["label"],
                             "query": q, "answers": answers, "distractors_U": []})
            _write_sorted(logs + new_logs, gen_log_path,
                          f"Checkpoint [{i}/{len(missing)}]")
        _write_sorted(logs + new_logs, gen_log_path, f"Final overall cache ({len(new_logs)} new)")
    return cache


def build_or_load_cf_cache(
    items: List[Dict],
    overall_cache: Dict[str, Dict],
    llm_pipe,
    gen_log_path: str,
    k: int, batch_size: int, temperature: float,
    gen_stages: bool,
) -> Dict[str, Dict]:
    """
    Case b items (no context): reuse from overall_cache (same CF prompt).
    Case a items (with context): regenerate with force_cf=True.
    All missing case-a items generated in a single batched pipeline call.
    """
    cache, logs = _load_cache(gen_log_path, k)

    for item in items:
        sid = str(item["id"])
        if sid in cache:
            continue
        if not item.get("context", "").strip() and sid in overall_cache:
            cache[sid] = overall_cache[sid]

    needed  = {str(item["id"]): item for item in items}
    missing = [sid for sid in needed if sid not in cache]
    print(f"[CF cache]      {len(needed)-len(missing)}/{len(needed)} cached, "
          f"{len(missing)} missing (case-a re-generation) → {gen_log_path}")
    if missing and not gen_stages:
        raise RuntimeError(f"{len(missing)} missing and 'gen' not in stages.")

    if missing:
        new_logs = []
        for i, sid in enumerate(missing, 1):
            item = needed[sid]
            q   = item["query"]
            ctx = item.get("context", "")
            print(f"  [{i}/{len(missing)}] CF      | id={sid} | {q[:80]}", flush=True)
            answers = generate_k_answers_llama2(q, ctx, k, llm_pipe, batch_size, temperature,
                                                force_cf=True)
            cache[str(sid)] = {"answers": answers, "distractors_U": []}
            new_logs.append({"sample_id": sid, "label": item["label"],
                             "query": q, "answers": answers, "distractors_U": []})
            _write_sorted(logs + new_logs, gen_log_path,
                          f"Checkpoint [{i}/{len(missing)}]")
        _write_sorted(logs + new_logs, gen_log_path, f"Final CF cache ({len(new_logs)} new)")
    return cache


# ── Data split helper ─────────────────────────────────────────────────────────

def make_splits(data: List[Dict], seed: int):
    idxs = list(range(len(data)))
    random.Random(seed).shuffle(idxs)
    n_train = int(len(data) * CFG.train_frac)
    n_val   = int(len(data) * CFG.val_frac)
    return ([data[i] for i in idxs[:n_train]],
            [data[i] for i in idxs[n_train:n_train + n_val]],
            [data[i] for i in idxs[n_train + n_val:]])


def _is_case_a(item: Dict) -> bool:
    """True if the SHELF item has a non-empty oracle context (case a / CG)."""
    return bool(item.get("context", "").strip())


# ── SHELF mode runner ─────────────────────────────────────────────────────────

def _f1_simple(tp: int, fp: int, fn: int) -> float:
    """Simple F1 from TP/FP/FN counts."""
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def run_shelf_mode(
    mode: str,
    desk_model,
    active_threshold: float,
    desk_tokenizer,
    shelf_items_train: List[Dict],
    shelf_items_val:   List[Dict],
    shelf_items_test:  List[Dict],
    answer_cache:      Dict[str, Dict],
    nli_tok, nli_model, entailment_id,

    args,
    run_dir: str,
    seed: int,
    raw_test: Optional[List[Dict]] = None,
) -> Dict:
    """
    Train a SHELFHead on shelf_items_train using answer_cache,
    select best epoch on shelf_items_val, evaluate on shelf_items_test.
    If raw_test is provided, also evaluates DESK on SD items.
    Returns per-mode metrics dict.
    """
    print(f"\n  ── [{mode.upper()}] SHELF: "
          f"train={len(shelf_items_train)} val={len(shelf_items_val)} test={len(shelf_items_test)}")

    all_mode_shelf = shelf_items_train + shelf_items_val + shelf_items_test

    train_loader = DataLoader(ShelfDataset(shelf_items_train), batch_size=CFG.shelf_batch_size,
                              shuffle=True,  collate_fn=shelf_collate_fn) if shelf_items_train else None
    val_loader   = DataLoader(ShelfDataset(shelf_items_val),   batch_size=CFG.shelf_batch_size,
                              shuffle=False, collate_fn=shelf_collate_fn) if shelf_items_val else None

    head_kwargs = dict(
        h_q_dim=desk_model.encoder.config.hidden_size,
        k=CFG.k_answers,
        gate_hidden=CFG.gate_hidden_dim,
        head_hidden=CFG.shelf_head_hidden,
        pool_proj_dim=CFG.shelf_pool_proj_dim,
        num_classes=len(SHELF_LABELS),
    )
    shelf_head = SHELFHead(**head_kwargs).to(DEVICE)

    precomputed = precompute_shelf_matrices(
        all_mode_shelf, answer_cache, nli_tok, nli_model, entailment_id,
    )
    shelf_opt = configure_shelf_optimizers(desk_model, shelf_head)

    if getattr(args, "current_shelf_ckpt", None) and os.path.exists(args.current_shelf_ckpt):
        ckpt = torch.load(args.current_shelf_ckpt, map_location=DEVICE)
        shelf_head.load_state_dict(ckpt["state_dict"])
        print(f"    [{mode.upper()}] Loaded SHELF checkpoint from {args.current_shelf_ckpt}")
    elif train_loader is not None and val_loader is not None:
        best_val_acc, best_shelf_state, best_enc_state = -1.0, None, None
        for epoch in range(1, CFG.shelf_epochs + 1):
            t_loss = train_shelf_epoch(
                desk_model, shelf_head, train_loader, shelf_opt,
                precomputed, desk_tokenizer,
                lambda_inv=args.lambda_inv,
            )
            v_acc = eval_shelf_acc(desk_model, shelf_head, val_loader,
                                   precomputed, desk_tokenizer)
            print(f"    [{mode.upper()}] epoch {epoch}/{CFG.shelf_epochs} "
                  f"| train_loss={t_loss:.4f} | val_acc={v_acc:.4f}")
            if v_acc > best_val_acc:
                best_val_acc     = v_acc
                best_shelf_state = {k: v.detach().cpu().clone() for k, v in shelf_head.state_dict().items()}
                best_enc_state   = {k: v.detach().cpu().clone() for k, v in desk_model.encoder.state_dict().items()}

        if best_shelf_state:
            shelf_head.load_state_dict(best_shelf_state)
        if best_enc_state:
            desk_model.encoder.load_state_dict(best_enc_state)
    else:
        print(f"    [{mode.upper()}] No train/val data and no checkpoint — SHELF head is untrained!")

    torch.save(
        {"model_name": CFG.model_name, "k_answers": CFG.k_answers,
         "state_dict": shelf_head.state_dict(), "config": asdict(CFG)},
        os.path.join(run_dir, f"archive_shelf_{mode}.pt"),
    )

    # ── Evaluation ────────────────────────────────────────────────────────────
    import time
    desk_model.eval()
    shelf_head.eval()

    final_preds, final_targets = [], []
    per_sample = []
    total_llm_calls = 0
    total_llm_calls = 0
    latency_desk_total = latency_shelf_total = 0.0
    desk_in_tok_total = nli_in_tok_total = nli_out_tok_total = 0

    for ex in tqdm(shelf_items_test, desc=f"  eval [{mode}] seed={seed}", leave=False):
        query      = (ex.get("query") or "").strip()
        true_final = ex.get("label")
        if true_final is None:
            continue

        t0 = time.perf_counter()
        tok = desk_tokenizer(
            query, return_tensors="pt", truncation=True,
            padding="max_length", max_length=CFG.max_length,
        ).to(DEVICE)
        desk_in_tok_total += int(tok["attention_mask"].sum().item())
        with torch.no_grad():
            desk_logit, pooled = desk_model(tok["input_ids"], tok["attention_mask"])
        desk_prob    = float(torch.sigmoid(desk_logit)[0, 0].item())
        pred_surface = desk_prob >= active_threshold
        latency_desk_total += time.perf_counter() - t0

        if pred_surface:
            pred_final  = "knowledge-dependent ambiguity"
            source      = "desk_misfire"
            answers     = []
            shelf_probs = {}
        else:
            sid    = str(ex.get("id"))
            cached = answer_cache.get(sid)
            answers = cached["answers"] if cached else ["Unknown"] * CFG.k_answers
            source  = "cache" if cached else "missing_cache"
            total_llm_calls += 5

            # NLI token counting
            for ans in answers:
                encoded = nli_tok(query, ans, truncation=True, return_tensors="pt")
                nli_in_tok_total  += int(encoded["input_ids"].shape[1])
                nli_out_tok_total += 3

            t1 = time.perf_counter()
            S = build_conflict_matrix_S(answers, nli_tok, nli_model, entailment_id).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                logits_3, _, _ = shelf_head(pooled, S)
            shelf_probs_t = F.softmax(logits_3, dim=-1)[0]
            shelf_probs   = {SHELF_ID2LABEL[i]: round(float(shelf_probs_t[i].item()), 4)
                             for i in range(len(SHELF_LABELS))}
            pred_final    = SHELF_ID2LABEL[int(logits_3.argmax(dim=-1).item())]
            latency_shelf_total += time.perf_counter() - t1

        final_preds.append(pred_final)
        final_targets.append(true_final)
        per_sample.append({
            "id": ex.get("id"), "query": query, "true_label": true_final,
            "has_context": bool(ex.get("context", "").strip()),
            "desk_prob": round(desk_prob, 4), "pred_label": pred_final,
            "shelf_answer_source": source, "shelf_answers": answers,
            "shelf_probs": shelf_probs, "correct": bool(pred_final == true_final),
        })

    n = len(final_targets)
    shelf_metrics = multiclass_metrics(final_preds, final_targets, SHELF_LABELS) if final_targets else {}

    # ── Include SD items from raw test split for complete 4-way metrics ────
    sd_per_sample = []
    sd_preds, sd_targets = [], []
    n_sd_correct = 0
    if raw_test is not None:
        desk_model.eval()
        sd_items = [s for s in raw_test
                    if label_to_surface_detectable(s.get("label", "")) > 0.5]
        for ex in sd_items:
            query = (ex.get("query") or "").strip()
            tok = desk_tokenizer(
                query, return_tensors="pt", truncation=True,
                padding="max_length", max_length=CFG.max_length,
            ).to(DEVICE)
            with torch.no_grad():
                desk_logit, _ = desk_model(tok["input_ids"], tok["attention_mask"])
            desk_prob = float(torch.sigmoid(desk_logit)[0, 0].item())
            pred_sd = desk_prob >= active_threshold
            pred_label = "surface-detectable ambiguity" if pred_sd else "closed-unambiguous"
            true_label = "surface-detectable ambiguity"
            sd_preds.append(pred_label)
            sd_targets.append(true_label)
            if pred_label == true_label:
                n_sd_correct += 1
            sd_per_sample.append({
                "id": ex.get("id"), "query": query,
                "true_label": true_label,
                "has_context": False,
                "desk_prob": round(desk_prob, 4),
                "pred_label": pred_label,
                "shelf_answer_source": "desk_sd",
                "shelf_answers": [], "shelf_probs": {},
                "correct": bool(pred_label == true_label),
            })
        if sd_items:
            sd_f1 = _f1_simple(n_sd_correct, len(sd_items) - n_sd_correct, 0)
            print(f"    [{mode.upper()}] DESK SD: {n_sd_correct}/{len(sd_items)} correct  "
                  f"F1={sd_f1*100:.1f}")

    # Combine SHELF + SD for 4-way metrics
    all_preds   = final_preds + sd_preds
    all_targets = final_targets + sd_targets
    all_per_sample = per_sample + sd_per_sample
    combined_labels = list(SHELF_LABELS) + ["surface-detectable ambiguity"]
    combined_metrics = multiclass_metrics(all_preds, all_targets, combined_labels) if all_targets else {}

    # ── Binary metrics (all queries) ──────────────────────────────────────────
    _AMB = {"surface-detectable ambiguity", "knowledge-dependent ambiguity"}
    def _to_bin(lbl): return "ambiguous" if lbl in _AMB else "unambiguous"
    all_preds_bin   = [_to_bin(p) for p in all_preds]
    all_targets_bin = [_to_bin(t) for t in all_targets]
    all_bin_metrics = multiclass_metrics(all_preds_bin, all_targets_bin,
                                         ["ambiguous", "unambiguous"]) if all_targets else {}
    all_f1a = all_bin_metrics.get("per_class", {}).get("ambiguous",   {}).get("f1")
    all_f1u = all_bin_metrics.get("per_class", {}).get("unambiguous", {}).get("f1")

    # ── Binary metrics (factoid-only: has_context=True, fallback to all if OOD) ───
    factoid_items = [s for s in all_per_sample if s.get("has_context")]
    if not any(s.get("has_context") for s in all_per_sample):
        factoid_items = all_per_sample
    if factoid_items:
        f_preds_bin   = [_to_bin(s["pred_label"]) for s in factoid_items]
        f_targets_bin = [_to_bin(s["true_label"])  for s in factoid_items]
        factoid_bin   = multiclass_metrics(f_preds_bin, f_targets_bin,
                                           ["ambiguous", "unambiguous"])
        factoid_f1a = factoid_bin.get("per_class", {}).get("ambiguous",   {}).get("f1")
        factoid_f1u = factoid_bin.get("per_class", {}).get("unambiguous", {}).get("f1")
    else:
        factoid_f1a = factoid_f1u = None

    result = {
        "mode":                   mode,
        "seed":                   seed,
        "n_shelf_test":           n,
        "n_sd_test":              len(sd_preds),
        "n_total_test":           len(all_targets),
        "n_factoid_test":         len(factoid_items),
        "shelf_acc":              shelf_metrics.get("accuracy"),
        "shelf_macro_f1":         shelf_metrics.get("macro_f1"),
        "shelf_per_class":        shelf_metrics.get("per_class"),
        "combined_acc":           combined_metrics.get("accuracy"),
        "combined_macro_f1":      combined_metrics.get("macro_f1"),
        "combined_per_class":     combined_metrics.get("per_class"),
        "all_f1a":                all_f1a,
        "all_f1u":                all_f1u,
        "factoid_f1a":            factoid_f1a,
        "factoid_f1u":            factoid_f1u,
        "total_llm_calls":        total_llm_calls,
        "llm_calls_per_query":    round(total_llm_calls / max(1, len(all_targets)), 3),
        "latency_desk_s_mean":    round(latency_desk_total  / max(1, n), 4),
        "latency_shelf_s_mean":   round(latency_shelf_total / max(1, total_llm_calls // 5), 4)
                                  if total_llm_calls > 0 else 0.0,
        "latency_total_s_mean":   round((latency_desk_total + latency_shelf_total) / max(1, n), 4),
        "avg_desk_input_tok":     round(desk_in_tok_total / max(1, n), 1),
        "avg_nli_input_tok":      round(nli_in_tok_total  / max(1, n), 1),
        "avg_nli_output_tok":     round(nli_out_tok_total / max(1, n), 1),
    }
    print(f"    [{mode.upper()}] SHELF Acc={_pct(shelf_metrics.get('accuracy', 0))}  "
          f"MacroF1={_pct(shelf_metrics.get('macro_f1', 0))}  n={n}")
    if combined_metrics:
        print(f"    [{mode.upper()}] COMBINED 4-way Acc={_pct(combined_metrics.get('accuracy', 0))}  "
              f"MacroF1={_pct(combined_metrics.get('macro_f1', 0))}  n={len(all_targets)}")

    mode_dir = os.path.join(run_dir, f"shelf_{mode}")
    os.makedirs(mode_dir, exist_ok=True)
    with open(os.path.join(mode_dir, "preds.json"), "w", encoding="utf-8") as f:
        json.dump({"summary": result, "per_sample": all_per_sample}, f, indent=2, ensure_ascii=False)

    return result


# ── Per-seed runner ───────────────────────────────────────────────────────────

def run_seed(
    seed: int,
    all_data: List[Dict],
    args,
    llm_pipe,
    nli_tok, nli_model, entailment_id,

    run_root: str,
    ood_data: Optional[List[Dict]] = None,
) -> Dict:
    print(f"\n{'─'*60}\n  Seed {seed}\n{'─'*60}")

    backbone_tag     = args.model.replace("/", "_").replace("-", "_").lower()
    # Generation caches are seed-independent (same 1335 SHELF items across seeds;
    # only the train/val/test partition changes).
    overall_log_path = os.path.join(GEN_LOG_DIR, f"{backbone_tag}_shelf_generations_overall{args.cache_suffix}.json")
    cf_log_path      = os.path.join(GEN_LOG_DIR, f"{backbone_tag}_shelf_generations_cf{args.cache_suffix}.json")
    os.makedirs(GEN_LOG_DIR, exist_ok=True)

    if ood_data is not None:
        # OOD eval: train/val from ARCHIVE splits, test = all OOD samples (no retraining on OOD)
        train_raw, val_raw, _ = make_splits(all_data, seed)
        test_raw = ood_data
    elif getattr(args, "eval_ood", False):
        train_raw, val_raw, test_raw = [], [], all_data
    else:
        train_raw, val_raw, test_raw = make_splits(all_data, seed)
    print(f"  Split: train={len(train_raw)}  val={len(val_raw)}  test={len(test_raw)}")

    # ── DESK datasets ─────────────────────────────────────────────────────
    desk_tokenizer = AutoTokenizer.from_pretrained(
        CFG.model_name, use_fast=False, local_files_only=CFG.local_files_only,
    )
    train_desk_ds = DeskDataset(train_raw, desk_tokenizer, CFG.max_length)
    val_desk_ds   = DeskDataset(val_raw,   desk_tokenizer, CFG.max_length)

    ldr_kw = dict(num_workers=CFG.num_workers, pin_memory=torch.cuda.is_available())
    train_desk_loader = DataLoader(train_desk_ds, batch_size=CFG.desk_batch_size, shuffle=True,  **ldr_kw) if len(train_desk_ds) > 0 else None
    val_desk_loader   = DataLoader(val_desk_ds,   batch_size=CFG.desk_batch_size, shuffle=False, **ldr_kw) if len(val_desk_ds) > 0 else None

    # ── SHELF item sets ───────────────────────────────────────────────────
    train_shelf_all = build_shelf_items(train_raw)
    val_shelf_all   = build_shelf_items(val_raw)
    test_shelf_all  = build_shelf_items(test_raw)
    all_shelf_all   = train_shelf_all + val_shelf_all + test_shelf_all

    train_shelf_cg = [x for x in train_shelf_all if _is_case_a(x)]
    val_shelf_cg   = [x for x in val_shelf_all   if _is_case_a(x)]
    test_shelf_cg  = [x for x in test_shelf_all  if _is_case_a(x)]

    print(f"  SHELF all: train={len(train_shelf_all)} val={len(val_shelf_all)} test={len(test_shelf_all)}")
    print(f"  SHELF CG:  train={len(train_shelf_cg)} val={len(val_shelf_cg)} test={len(test_shelf_cg)}")

    # ── DESK model ────────────────────────────────────────────────────────
    desk_model = DESKModel(CFG.model_name, dropout_p=0.1,
                           local_files_only=CFG.local_files_only).to(DEVICE)

    if args.desk_ckpt:
        ckpt = torch.load(args.desk_ckpt, map_location=DEVICE)
        desk_model.load_state_dict(ckpt["state_dict"])
        print(f"  [DESK] Loaded checkpoint from {args.desk_ckpt}")
    elif "desk" in args.stages and train_desk_loader is not None:
        desk_model = train_desk(desk_model, train_desk_loader, val_desk_loader)

    if val_desk_loader is not None:
        active_threshold = tune_desk_threshold(desk_model, val_desk_loader)
    else:
        active_threshold = 0.5  # default threshold for OOD eval (no val set)
        print(f"  [DESK] No val set — using default threshold={active_threshold}")

    ts      = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(run_root, f"seed_{seed}_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    torch.save({"model_name": CFG.model_name, "state_dict": desk_model.state_dict(), "config": asdict(CFG)},
               os.path.join(run_dir, "archive_desk.pt"))
    print(f"  [DESK]  saved → {run_dir}/archive_desk.pt")

    # ── Answer generation ─────────────────────────────────────────────────
    needs_cache = any(s in args.stages for s in ["gen", "shelf", "distractors"])
    overall_cache = build_or_load_overall_cache(
        items=all_shelf_all,
        llm_pipe=llm_pipe,
        gen_log_path=overall_log_path,
        k=CFG.k_answers, batch_size=args.batch_size, temperature=args.temperature,
        gen_stages="gen" in args.stages,
    ) if needs_cache else {}

    cf_cache = build_or_load_cf_cache(
        items=all_shelf_all,
        overall_cache=overall_cache,
        llm_pipe=llm_pipe,
        gen_log_path=cf_log_path,
        k=CFG.k_answers, batch_size=args.batch_size, temperature=args.temperature,
        gen_stages="gen" in args.stages,
    ) if needs_cache and "cf" in args.modes else {}

    # ── Distractor generation (local vLLM) ────────────────────────────────
    # Distractors are generated by the same model as --model, loaded into vLLM
    # for this stage only (the HF pipeline used for answer generation is not
    # well-suited to the chat-style distractor prompt). Each cache gets its
    # own distractors based on the valid answers actually produced in that
    # mode (overall vs. cf).
    if "distractors" in args.stages:
        from vllm import LLM as _DistractorLLM
        distractor_tp = max(1, torch.cuda.device_count())
        print(f"  [Distractors] Loading {args.model} (tp={distractor_tp}) for distractor generation ...")
        distractor_llm = _DistractorLLM(
            model=args.model,
            tensor_parallel_size=distractor_tp,
            trust_remote_code=True,
            gpu_memory_utilization=0.85,
            max_model_len=4096,
            enforce_eager=True,
        )
        for cache_path in [overall_log_path, cf_log_path]:
            if os.path.exists(cache_path):
                generate_all_distractors(
                    llm=distractor_llm,
                    model_name=args.model,
                    gen_path=cache_path,
                    final_data_path=DATA_PATH,
                )
        del distractor_llm
        torch.cuda.empty_cache()
        print("  [Distractors] Distractor model freed from GPU.")

        overall_cache, _ = _load_cache(overall_log_path, CFG.k_answers)
        cf_cache,     _  = _load_cache(cf_log_path,      CFG.k_answers)
        # Re-populate CF cache with case-b items (no-context) from overall_cache
        # that were only held in memory and not written to the CF file.
        for item in all_shelf_all:
            sid = str(item["id"])
            if sid not in cf_cache and not item.get("context", "").strip() and sid in overall_cache:
                cf_cache[sid] = overall_cache[sid]

    cg_ids   = {str(x["id"]) for x in (train_shelf_cg + val_shelf_cg + test_shelf_cg)}
    cg_cache = {sid: v for sid, v in overall_cache.items() if sid in cg_ids}

    if "eval" not in args.stages:
        return {}

    # ── Distractor coverage check ────────────────────────────────────────
    # Warn if any train items are missing distractors — SHELF will silently
    # drop them, which can degrade training quality.
    if "shelf" in args.stages or args.shelf_ckpt:
        for _mode_tag, _cache, _train_items in [
            ("overall", overall_cache, train_shelf_all),
            ("cf",      cf_cache,      train_shelf_all),
        ]:
            _missing = [
                it for it in _train_items
                if not _cache.get(str(it["id"]), {}).get("distractors_U")
            ]
            if _missing:
                print(
                    f"\n  ⚠️  [SHELF/{_mode_tag.upper()}] {len(_missing)}/{len(_train_items)} "
                    f"train items have no distractors and will be dropped from SHELF training.\n"
                    f"     Re-run the 'distractors' stage to populate missing entries."
                )
            else:
                print(f"  ✓  [SHELF/{_mode_tag.upper()}] All {len(_train_items)} train items have distractors.")

    # ── Two SHELF mode runs ──────────────────────────────────────────────
    # overall = oracle context where available (Table 2 + Table 6 "Oracle Context")
    # cf      = all context stripped           (Table 6 "No Context")
    mode_results: Dict[str, Dict] = {}

    for mode, cache, tr, va, te in [
        ("overall", overall_cache, train_shelf_all, val_shelf_all, test_shelf_all),
        ("cf",      cf_cache,      train_shelf_all, val_shelf_all, test_shelf_all),
    ]:
        if not args.shelf_ckpt and "shelf" not in args.stages:
            continue
        if getattr(args, "modes", None) and mode not in args.modes:
            continue
        
        mode_shelf_ckpt = None
        if getattr(args, "shelf_ckpt", None):
            if os.path.isdir(args.shelf_ckpt):
                mode_shelf_ckpt = os.path.join(args.shelf_ckpt, f"archive_shelf_{mode}.pt")
            else:
                mode_shelf_ckpt = args.shelf_ckpt
        
        args.current_shelf_ckpt = mode_shelf_ckpt

        mode_results[mode] = run_shelf_mode(
            mode=mode,
            desk_model=desk_model,
            active_threshold=active_threshold,
            desk_tokenizer=desk_tokenizer,
            shelf_items_train=tr, shelf_items_val=va, shelf_items_test=te,
            answer_cache=cache,
            nli_tok=nli_tok, nli_model=nli_model, entailment_id=entailment_id,

            args=args,
            run_dir=run_dir,
            seed=seed,
            raw_test=test_raw,
        )

    seed_summary = {"seed": seed, "threshold": active_threshold, "modes": mode_results}
    with open(os.path.join(run_dir, "seed_summary.json"), "w", encoding="utf-8") as f:
        json.dump(seed_summary, f, indent=2, ensure_ascii=False)
    print(f"  [Seed {seed}] summary → {run_dir}/seed_summary.json")

    return seed_summary


# ── Aggregation ───────────────────────────────────────────────────────────────

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = _argparse.ArgumentParser()
    parser.add_argument("--device_ids",          default=None)
    parser.add_argument("--model",               default="meta-llama/Llama-2-7b-chat-hf",
                        help="HF model id or local path for answer generation")
    parser.add_argument("--seeds",               nargs="+", type=int, default=[42],
                        help="Random seeds for data splits; one full run per seed")
    parser.add_argument("--stages",              nargs="+",
                        default=["desk", "gen", "distractors", "shelf", "eval"],
                        choices=["desk", "gen", "distractors", "shelf", "eval"])
    parser.add_argument("--eval_split",          choices=["val", "test"], default="test")
    parser.add_argument("--eval_ood",            action="store_true", help="Evaluate entirely on all provided data (no training splits)")
    parser.add_argument("--modes",               nargs="+", default=["overall", "cf"], choices=["overall", "cf"])
    parser.add_argument("--batch_size",          type=int,   default=8,
                        help="Batch size for the LLaMA-2 generation pipeline")
    parser.add_argument("--temperature",         type=float, default=0.7)

    parser.add_argument("--lambda_inv",          type=float, default=CFG.lambda_inv)
    parser.add_argument("--desk_ckpt",           default=None)
    parser.add_argument("--shelf_ckpt",          default=None,
                        help="Pre-trained SHELF checkpoint (applied to all three modes if provided)")
    parser.add_argument("--data_path",           default=CFG.data_path)
    parser.add_argument("--output_dir",          default=CFG.evaluations_dir)
    parser.add_argument("--cache_suffix",        default="", help="Suffix to append to cache file names to keep them separate (e.g. '_dpr')")
    parser.add_argument("--ood_data_path",       default=None,
                        help="Path to OOD evaluation data (e.g. ambig_triviaqa.json). "
                             "Train/val splits taken from --data_path (ARCHIVE); "
                             "all OOD samples used as test set. No retraining on OOD data.")
    args = parser.parse_args()

    global DATA_PATH, EVALUATIONS_DIR
    DATA_PATH = args.data_path
    EVALUATIONS_DIR = args.output_dir

    backbone_tag = args.model.replace("/", "_").replace("-", "_").lower()
    run_root     = os.path.join(EVALUATIONS_DIR, f"llama2_{backbone_tag}{args.cache_suffix}")
    os.makedirs(run_root, exist_ok=True)
    os.makedirs(GEN_LOG_DIR, exist_ok=True)

    print(f"[Data]  Loading {DATA_PATH}")
    with open(DATA_PATH, encoding="utf-8") as f:
        all_data = json.load(f)
    for i, item in enumerate(all_data):
        if "id" not in item:
            item["id"] = str(i)
    print(f"[Data]  {len(all_data)} samples  seeds={args.seeds}")

    ood_data = None
    if args.ood_data_path:
        print(f"[Data]  Loading OOD data from {args.ood_data_path}")
        with open(args.ood_data_path, encoding="utf-8") as f:
            ood_data = json.load(f)
        for i, item in enumerate(ood_data):
            if "id" not in item:
                item["id"] = f"ood_{i}"
        print(f"[Data]  {len(ood_data)} OOD samples (test-only, no retraining)")

    # ── Load LLaMA-2 ─────────────────────────────────────────────────────
    need_llm = "gen" in args.stages
    llm_pipe = None
    if need_llm:
        print(f"\n[LLM]   Loading {args.model} ...")
        print(f"[CUDA]  {torch.cuda.device_count()} GPU(s) visible")
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.padding_side = "left"
        lm = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.float16, device_map="auto",
        )
        lm.eval()
        llm_pipe = pipeline(
            "text-generation", model=lm, tokenizer=tokenizer, device_map="auto",
        )
        print("[LLM]   Ready.\n")

    # ── Frozen NLI and BEM ────────────────────────────────────────────────
    print(f"[NLI]   Loading {CFG.nli_name} ...")
    nli_tok, nli_model, entailment_id = load_frozen_nli(CFG.nli_name)
    print("[NLI]   Ready.\n")

    # ── Multi-seed loop ───────────────────────────────────────────────────
    per_seed_results: Dict[int, Dict] = {}
    for seed in args.seeds:
        per_seed_results[seed] = run_seed(
            seed=seed, all_data=all_data, args=args,
            llm_pipe=llm_pipe,
            nli_tok=nli_tok, nli_model=nli_model, entailment_id=entailment_id,

            run_root=run_root,
            ood_data=ood_data,
        )

    print(f"\n[Done]  Per-seed preds written under {run_root}")
    print(f"        Aggregate: python experiments/compute_metrics.py --run_dir {run_root}")


if __name__ == "__main__":
    main()
