# ARCHIVE: A Two-Stage Framework for Ambiguity Detection and Classification in Open-Domain Question Answering

> **Anonymous code and data release for double-blind review.**
> Author names, institutional paths, and credentials have been removed.


This repository provides the official implementation, dataset, and reproduction
scripts for **ARCHIVE**, a two-stage framework for ambiguity detection and
classification in open-domain question answering. ARCHIVE first detects
surface-detectable ambiguity from the query alone, then classifies the remaining
queries by modeling logical relations among candidate answers with natural
language inference (NLI).

> **Module naming.** The paper uses descriptive names for clarity:
> **early-exit module** and **conflict modeling module**. In code, we use the
> shorter implementation names **DESK** and **SHELF**:
>
> - **DESK** = early-exit module
> - **SHELF** = conflict modeling module
>
> These names appear in file names, CLI flags, and checkpoints
> (e.g., `--desk_ckpt`, `--shelf_ckpt`, `archive_desk.pt`,
> `archive_shelf_cf.pt`). They refer to the same modules described in the paper.

We also release **QuireQA** (**Q**ueries with **U**nstructured and
**I**ncomplete **R**eal-world **E**xpressions), a 4,703-query benchmark for
four-way ambiguity detection and classification.

## Content
1. [Repository Layout](#repository-layout)
2. [Dataset Contents](#dataset-contents)
    * [QuireQA](#quireqa)
    * [Per-record fields](#per-record-fields)
3. [Setup](#setup)
4. [Evaluation Script](#evaluation-script)
5. [Reproducing the Paper](#reproducing-the-paper)

## Repository Layout

| Path | Description |
|---|---|
| [`model/`](model/) | ARCHIVE implementation: early-exit module (DESK), conflict modeling module (SHELF), generation utilities, and training entry points |
| [`data/data.json`](data/data.json) | QuireQA benchmark with gold labels, interpretations, answer sets, and provenance metadata |
| [`experiments/`](experiments/) | End-to-end drivers and metric aggregation |
| [`experiments/compute_metrics.py`](experiments/compute_metrics.py) | Computes all reported metric tables from prediction files |

## Dataset Contents

### QuireQA

QuireQA contains **4,703** open-domain queries drawn from four source corpora
and re-annotated under a four-way taxonomy. The annotation procedure first
identifies surface-level defects handled by the early-exit module (DESK),
then checks whether world knowledge yields incompatible interpretations
handled by the conflict modeling module (SHELF).

|  | Ambiguous |  | Unambiguous |  |  |
|---|---:|---:|---:|---:|---:|
| **Source** | **SDAmb** | **KDAmb** | **Closed** | **Open** | **Total** |
| ORCAS (2020) | 1,512 | 2 | 60 | 37 | 1,611 |
| AmbigNQ (2020) | 0 | 414 | 1,254 | 11 | 1,679 |
| AmbER (2021) | 0 | 317 | 83 | 0 | 400 |
| Dolly-15K (2023) | 0 | 4 | 61 | 948 | 1,013 |
| **Total** | **1,512** | **737** | **1,458** | **996** | **4,703** |

*SDAmb*: surface-detectable ambiguity. *KDAmb*: knowledge-dependent
ambiguity. *Closed* / *Open*: closed / open unambiguous.


### Per-record fields

[`data/data.json`](data/data.json) is a list of dictionaries, one per query.
Records are stored in a fixed order; the training and evaluation scripts use
the row index as the sample identifier (see e.g.
[`experiments/run_archive_qwen.py`](experiments/run_archive_qwen.py)).

Each record has the following top-level fields:

| Field | Description |
|---|---|
| `query` (string) | Raw user query, as released by the source corpus. |
| `label` (string) | Gold four-way ambiguity label. One of `surface-detectable ambiguity`, `knowledge-dependent ambiguity`, `closed unambiguity`, `open unambiguity`. |
| `interpretations` (list of dicts) | All gold interpretations of the query and the corresponding answer sets. |
| `metadata` (dict) | Source dataset, provenance, and any subtype tags. |

Each entry of `interpretations` is a dictionary with:

| Field | Description |
|---|---|
| `iid` (string) | Stable index for the interpretation within this record (`i1`, `i2`, ...). |
| `clarification` (string) | A natural-language clarification of this interpretation. Empty for unambiguous queries. |
| `answers` (list of strings) | All acceptable answer strings for this interpretation. |
| `context` (list of dicts) | Supporting passages for this interpretation. Each entry has `doc_title` (Wikipedia page title) and `text` (passage). May be empty when no oracle context is available. |

The `metadata` dictionary contains:

| Field | Description |
|---|---|
| `source` (string) | Source corpus: `AmbigNQ`, `ORCAS`, `dolly-15k`, `AmbER (Human)`, or `AmbER (Nonhuman)`. |
| `subtype` (list of strings) | Fine-grained subtype tags for the record. For `open unambiguity` records this contains one or more of `General Knowledge`, `List Answer`, `Recommendation`. For other labels this list is empty unless the record carries the `Time-Dependent` tag (indicating that the gold answer may decay over time). |
| `original_id` (string) | The identifier of the record in its source corpus, for traceability back to the original dataset. |

## Setup

### Conda environment

[`environment.yml`](environment.yml) pins Python 3.10 with PyTorch ≥2.1,
Transformers ≥4.40, vLLM ≥0.5, and the supporting libraries used by the run
scripts. Create and activate the env with:

```bash
conda env create -f environment.yml
conda activate archive
```

### Hugging Face token (Llama-2 only)

The Qwen backbone uses publicly available Hugging Face weights and typically needs no token. The Llama-2 backbone uses gated weights — request access on the
[meta-llama Hugging Face page](https://huggingface.co/meta-llama) and export
your token before running:

```bash
export HF_TOKEN=<your_hf_token>
```

### Hardware

ARCHIVE assumes a CUDA-capable GPU. The paper experiments use 2× NVIDIA B200
GPUs (`--tensor_parallel_size 2` for the Qwen backbone). A setup with ≥24 GB of GPU memory per GPU is recommended for the Qwen-14B backbone at `tp=2`; smaller GPUs
may require lower `--batch_size` or a smaller backbone.

### Troubleshooting

If vLLM crashes with `ImportError: ... failed to map segment from shared object`,
your `/tmp` is mounted `noexec`. Redirect the cache:

```bash
export TRITON_CACHE_DIR=$HOME/.cache/triton
export TORCHINDUCTOR_CACHE_DIR=$HOME/.cache/torchinductor
```

Add the two `export` lines to your `~/.bashrc` to make the fix permanent.

## Evaluation Script

The evaluation script is at
[`experiments/compute_metrics.py`](experiments/compute_metrics.py).
It reads one or more `preds.json` files produced by the run scripts
(`experiments/run_archive_*.py`) and prints macro F1, per-class F1, binary
F1-amb / F1-unamb, latency, and LLM calls/query for four blocks:
factoid × {context-free, context-grounded} and all-queries × {context-free,
context-grounded}.

Run it with:

```bash
# Aggregate every seed inside a run directory
python experiments/compute_metrics.py \
    --run_dir archive/evaluations/<run_name>

# Or pass explicit preds.json files
python experiments/compute_metrics.py \
    --overall_preds seed_*/shelf_overall/preds.json \
    --cf_preds      seed_*/shelf_cf/preds.json
```

The `--run_dir` form expects the directory layout produced by the run scripts:
`<run_dir>/seed_<n>/shelf_{overall,cf}/preds.json`.

Example output structure (illustrative numbers only):

```
================================================================
  ARCHIVE   (3 seed(s))
================================================================
  Factoid subset    : 218 items with oracle context

──  Factoid subset  ────────────────────────────────────────────

  Context-free:
    N                 : 218
    Macro F1          : 75.34 ± 1.23
    Per-class F1:
      SDAmb           : N/A (0 items)
      KDAmb           : 78.12 ± 1.45
      Open            : 65.40 ± 3.55
      Closed          : 71.20 ± 2.10
    F1-amb            : 80.55 ± 1.10
    F1-unamb          : 76.20 ± 1.85
    Latency (s)       : 4.521 ± 0.123
    LLM calls/query   : 2.85 ± 0.04

  Context-grounded:
    ...

──  All queries  ───────────────────────────────────────────────

  Context-free:
    ...

  Context-grounded:
    ...
================================================================
```

A `preds.json` file is a JSON object with two fields, `summary` and
`per_sample`. Each entry in `per_sample` is a dictionary with:

| Field | Description |
|---|---|
| `id` | The QuireQA record identifier (row index in [`data/data.json`](data/data.json)). |
| `pred_label` | The predicted four-way label. |
| `true_label` | The gold four-way label, copied from `data/data.json` at evaluation time. |

Predicted and gold labels follow the four-way taxonomy (surface-detectable,
knowledge-dependent, closed, open); the exact label strings are emitted by the
run scripts and consumed by [`compute_metrics.py`](experiments/compute_metrics.py)
without further normalization. `summary` carries aggregate run statistics —
total LLM calls, mean latency, and the number of records that reached the
SHELF stage — used to compute the LLM-calls/query and latency lines in each
output block.

## Reproducing the Paper

Reproduction runs in two phases per backbone: a one-time **cache-building**
phase (generate candidate answers + distractors with vLLM) and a
**train + evaluate** phase that trains DESK and SHELF and writes
`preds.json` files used by `compute_metrics.py`.

### Phase 1 — Generate answer candidates and distractors (run once per backbone)

**Qwen2.5-14B-Instruct**

```bash
CUDA_VISIBLE_DEVICES=0,1 python experiments/run_archive_qwen.py \
    --stages gen distractors \
    --model Qwen/Qwen2.5-14B-Instruct \
    --tensor_parallel_size 2 \
    --attention_backend FLASH_ATTN \
    2>&1 | tee experiments/logs/run_archive_qwen.log
```

**Llama-2-7B-chat**

```bash
python experiments/run_archive_llama2.py \
    --device_ids 0,1 \
    --stages gen distractors \
    2>&1 | tee experiments/logs/run_archive_llama2.log
```

### Phase 2 — Train DESK + SHELF and evaluate

**Qwen2.5-14B-Instruct**

```bash
CUDA_VISIBLE_DEVICES=0,1 python experiments/run_archive_qwen.py \
    --stages desk shelf eval \
    --model Qwen/Qwen2.5-14B-Instruct \
    --seeds 42 123 456 \
    --tensor_parallel_size 2 \
    2>&1 | tee experiments/logs/run_archive_qwen_eval.log
```

**Llama-2-7B-chat**

```bash
python experiments/run_archive_llama2.py \
    --device_ids 0,1 \
    --seeds 42 123 456 \
    --stages desk shelf eval \
    2>&1 | tee experiments/logs/run_archive_llama2_eval.log
```

### Phase 3 — Aggregate metrics

```bash
python experiments/compute_metrics.py --run_dir archive/evaluations/<run_name>
```

See [Evaluation Script](#evaluation-script) for output format.
