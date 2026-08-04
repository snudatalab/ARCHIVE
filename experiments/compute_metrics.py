#!/usr/bin/env python3
"""
ARCHIVE — Metric Aggregator
============================
Reads preds.json files from one or more ARCHIVE eval run directories and
prints 4-way macro F1, per-class F1, binary F1 (ambiguous / unambiguous),
and mean generation latency for four (subset × prompt-mode) blocks:

    factoid queries  × context-free
    factoid queries  × context-grounded
    all queries      × context-free
    all queries      × context-grounded

Factoid subset = items that have non-empty oracle context in data/data.json.

Usage
-----
    # All seeds inside one run directory:
    python experiments/compute_metrics.py --run_dir model/evaluations/<run_name>

    # Or explicit preds.json files:
    python experiments/compute_metrics.py \\
        --overall_preds seed_42_*/shelf_overall/preds.json \\
        --cf_preds      seed_42_*/shelf_cf/preds.json

Label space (must match the run scripts' output)
------------------------------------------------
    "surface-detectable ambiguity"
    "knowledge-dependent ambiguity"
    "open-unambiguous"
    "closed-unambiguous"
"""

import argparse
import glob
import json
import os
import statistics
from typing import Dict, List, Optional, Tuple

# ── Label constants ───────────────────────────────────────────────────────────

KD   = "knowledge-dependent ambiguity"
SD   = "surface-detectable ambiguity"
OPEN = "open-unambiguous"
CU   = "closed-unambiguous"

FOUR_WAY_LABELS = [SD, KD, OPEN, CU]
SHORT_NAME = {SD: "SDAmb", KD: "KDAmb", OPEN: "Open", CU: "Closed"}

AMB_LABELS = {SD, KD}
UNAMB_LABELS = {OPEN, CU}

DATA_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "data.json",
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _f1(tp: int, fp: int, fn: int) -> float:
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    return 2 * p * r / (p + r) if p + r > 0 else 0.0


def _f1_for_class(preds: List[str], targets: List[str], cls: str) -> float:
    tp = sum(p == cls and t == cls for p, t in zip(preds, targets))
    fp = sum(p == cls and t != cls for p, t in zip(preds, targets))
    fn = sum(p != cls and t == cls for p, t in zip(preds, targets))
    return _f1(tp, fp, fn)


def _to_binary(label: str) -> Optional[str]:
    if label in AMB_LABELS:
        return "ambiguous"
    if label in UNAMB_LABELS:
        return "unambiguous"
    return None


def _build_has_context_set(data_path: str) -> set:
    """Return set of sample IDs that have non-empty oracle context."""
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    ctx_ids = set()
    for i, item in enumerate(data):
        sid = str(item.get("id", i))
        has_ctx = any(
            ctx.get("text", "").strip()
            for interp in item.get("interpretations", [])
            for ctx in interp.get("context", [])
        )
        if has_ctx:
            ctx_ids.add(sid)
    return ctx_ids


# ── preds.json reader ─────────────────────────────────────────────────────────

def load_preds(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def preds_arrays(data: Dict) -> Tuple[List[str], List[str], List[str]]:
    preds   = [s["pred_label"] for s in data["per_sample"]]
    targets = [s["true_label"] for s in data["per_sample"]]
    ids     = [str(s["id"])    for s in data["per_sample"]]
    return preds, targets, ids


# ── Per-run metrics ───────────────────────────────────────────────────────────

def metrics_one_run(
    preds: List[str],
    targets: List[str],
    ids: List[str],
    subset_ids: Optional[set] = None,
) -> Optional[Dict]:
    """Compute all reportable metrics for one (preds, targets) array.

    If subset_ids is provided, restricts to items whose id ∈ subset_ids.
    Returns None if the resulting set is empty.
    """
    if subset_ids is not None:
        keep = [i for i, sid in enumerate(ids) if sid in subset_ids]
        preds   = [preds[i] for i in keep]
        targets = [targets[i] for i in keep]

    n = len(preds)
    if n == 0:
        return None

    per_class = {c: _f1_for_class(preds, targets, c) * 100 for c in FOUR_WAY_LABELS}
    macro_f1  = sum(per_class.values()) / len(FOUR_WAY_LABELS)

    bin_p = [_to_binary(p) or "unambiguous" for p in preds]
    bin_t = [_to_binary(t) or "unambiguous" for t in targets]
    f1_amb   = _f1_for_class(bin_p, bin_t, "ambiguous")   * 100
    f1_unamb = _f1_for_class(bin_p, bin_t, "unambiguous") * 100

    # Per-class support, so we can flag classes with no items
    support = {c: sum(t == c for t in targets) for c in FOUR_WAY_LABELS}

    return {
        "n": n,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "support": support,
        "f1_amb": f1_amb,
        "f1_unamb": f1_unamb,
    }


# ── Mean ± std across seeds ───────────────────────────────────────────────────

def _ms(vals: List[float], decimals: int = 2) -> str:
    vals = [v for v in vals if v == v]   # drop NaN
    if not vals:
        return "N/A"
    mean = sum(vals) / len(vals)
    std  = statistics.stdev(vals) if len(vals) > 1 else 0.0
    fmt  = f"{{:.{decimals}f}}"
    return f"{fmt.format(mean)} ± {fmt.format(std)}"


def _aggregate(per_seed: List[Optional[Dict]]) -> Optional[Dict]:
    valid = [m for m in per_seed if m is not None]
    if not valid:
        return None
    return {
        "n": valid[0]["n"],
        "macro_f1": [m["macro_f1"] for m in valid],
        "per_class": {
            c: [m["per_class"][c] for m in valid] for c in FOUR_WAY_LABELS
        },
        "support": valid[0]["support"],
        "f1_amb":   [m["f1_amb"]   for m in valid],
        "f1_unamb": [m["f1_unamb"] for m in valid],
    }


def _latencies(preds_list: List[Dict]) -> List[float]:
    out = []
    for data in preds_list:
        s = data.get("summary", {})
        v = s.get("latency_total_s_mean", float("nan"))
        if v == v:
            out.append(v)
    return out


def _llm_calls_per_query(preds_list: List[Dict]) -> List[float]:
    out = []
    for data in preds_list:
        s = data.get("summary", {})
        n = len(data.get("per_sample", []))
        total_calls = s.get("total_llm_calls")
        if total_calls is None or n == 0:
            continue
        out.append(total_calls / n)
    return out


# ── Block printer ─────────────────────────────────────────────────────────────

def _print_block(
    title: str,
    agg: Optional[Dict],
    latencies: List[float],
    llm_calls: List[float],
) -> None:
    print(f"\n  {title}:")
    if agg is None:
        print("    (no items in this subset)")
        return
    print(f"    N                 : {agg['n']}")
    print(f"    Macro F1          : {_ms(agg['macro_f1'])}")
    print(f"    Per-class F1:")
    for c in FOUR_WAY_LABELS:
        if agg["support"][c] == 0:
            print(f"      {SHORT_NAME[c]:7s}         : N/A (0 items)")
        else:
            print(f"      {SHORT_NAME[c]:7s}         : {_ms(agg['per_class'][c])}")
    print(f"    F1-amb            : {_ms(agg['f1_amb'])}")
    print(f"    F1-unamb          : {_ms(agg['f1_unamb'])}")
    print(f"    Latency (s)       : {_ms(latencies, decimals=3)}")
    print(f"    LLM calls/query   : {_ms(llm_calls, decimals=2)}")


# ── File discovery ────────────────────────────────────────────────────────────

def find_preds(run_dir: str, mode: str) -> List[str]:
    pattern = os.path.join(run_dir, "seed_*", f"shelf_{mode}", "preds.json")
    return sorted(glob.glob(pattern))


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Compute ARCHIVE metrics over factoid/all × CF/CG."
    )
    parser.add_argument("--run_dir", default=None,
                        help="Root run directory containing seed_*/ subdirs.")
    parser.add_argument("--overall_preds", nargs="*", default=None,
                        help="Explicit paths to context-grounded (overall) preds.json files.")
    parser.add_argument("--cf_preds", nargs="*", default=None,
                        help="Explicit paths to context-free preds.json files.")
    parser.add_argument("--label", default="ARCHIVE",
                        help="Header label, e.g. 'ARCHIVE Qwen2.5-14B seed=42'.")
    args = parser.parse_args()

    if args.run_dir:
        overall_paths = find_preds(args.run_dir, "overall")
        cf_paths      = find_preds(args.run_dir, "cf")
    else:
        overall_paths = sorted(args.overall_preds or [])
        cf_paths      = sorted(args.cf_preds or [])

    if not overall_paths and not cf_paths:
        parser.error("No preds.json files found. Provide --run_dir or --overall_preds/--cf_preds.")

    overall_runs = [load_preds(p) for p in overall_paths]
    cf_runs      = [load_preds(p) for p in cf_paths]

    factoid_ids = _build_has_context_set(DATA_PATH)
    n_seeds = max(len(overall_runs), len(cf_runs))

    print(f"\n{'=' * 64}")
    print(f"  {args.label}   ({n_seeds} seed(s))")
    print(f"{'=' * 64}")
    print(f"  Factoid subset    : {len(factoid_ids)} items with oracle context")

    # Aggregate per-seed metrics for each (mode, subset) combo
    def _agg(runs: List[Dict], subset: Optional[set]) -> Optional[Dict]:
        per_seed = []
        for run in runs:
            p, t, ids = preds_arrays(run)
            per_seed.append(metrics_one_run(p, t, ids, subset_ids=subset))
        return _aggregate(per_seed)

    cf_factoid      = _agg(cf_runs,      factoid_ids)
    cg_factoid      = _agg(overall_runs, factoid_ids)
    cf_all          = _agg(cf_runs,      None)
    cg_all          = _agg(overall_runs, None)

    cf_latencies      = _latencies(cf_runs)
    overall_latencies = _latencies(overall_runs)
    cf_calls          = _llm_calls_per_query(cf_runs)
    overall_calls     = _llm_calls_per_query(overall_runs)

    print("\n──  Factoid subset  ────────────────────────────────────────────")
    _print_block("Context-free",     cf_factoid, cf_latencies,      cf_calls)
    _print_block("Context-grounded", cg_factoid, overall_latencies, overall_calls)

    print("\n──  All queries  ───────────────────────────────────────────────")
    _print_block("Context-free",     cf_all, cf_latencies,      cf_calls)
    _print_block("Context-grounded", cg_all, overall_latencies, overall_calls)

    print(f"\n{'=' * 64}\n")


if __name__ == "__main__":
    main()
