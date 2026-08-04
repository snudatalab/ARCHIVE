"""
generation_qwen.py — Local-vLLM answer generation and caching.

Provides `generate_k_answers_qwen` and `build_or_load_answer_cache_qwen`,
both backed by a vllm.LLM object.
"""

import collections
import json
import os
import time
from typing import Dict, List, Optional, Tuple

from vllm import LLM, SamplingParams

from config import CFG


def _clean_answer_text(text: str) -> str:
    t = text.strip().strip('"').strip("'")
    while True:
        changed = False
        if len(t) >= 3 and t[0].isdigit() and t[1] in {".", ")"} and t[2] == " ":
            t = t[3:]
            changed = True
        if t.startswith("- "):
            t = t[2:]
            changed = True
        if not changed:
            break
    return t.strip()


# ── Prompt builders (mirror the appendix prompt tables) ────────────────────────

_CG_SYSTEM_PROMPT = (
    "Task: You will receive a question and grounding context. "
    "Produce a JSON list of candidate answers.\n\n"
    "Rules:\n"
    "1. Identify all plausible candidate answers supported by the context.\n"
    "2. If the context supports multiple dates, locations, entities, or facets, "
    "extract each as a separate candidate answer.\n"
    "3. Each answer must be a short, independent, declarative sentence.\n"
    '4. Return only valid JSON: {"answers": ["...", "...", ...]}.\n'
    '5. The answers list must contain at least one string.\n'
    "6. Do not include meta-commentary such as "
    "\"The context does not provide...\" or \"I am unable to determine...\".\n\n"

    "Examples:\n\n"

    "Example 1:\n"
    "Question: What is the capital of Georgia?\n"
    "Context: [Source: Georgia (U.S. state)] Georgia is a state in the southeastern region of the United States. [...] Atlanta, a global city, is both the state's capital and its largest city. [Source: Tbilisi] Tbilisi is the capital and largest city of Georgia [...]\n"
    'Answers: {"answers": ["The capital of Georgia is Atlanta.", "The capital of Georgia is Tbilisi."]}\n\n'

    "Example 2:\n"
    "Question: When did the first Avatar film come out?\n"
    "Context: [Source: Avatar (2009 film)] Avatar premiered in London on December 10, 2009, and was released theatrically worldwide from December 16 to 18. [...] The Special Edition re-release of Avatar was released in theaters on August 27, 2010.\n"
    'Answers: {"answers": ["The first Avatar film premiered in London on December 10, 2009.", "The first Avatar film was released worldwide from December 16 to 18, 2009.", "The Special Edition of the first Avatar film was re-released on August 27, 2010."]}\n\n'

    "Example 3:\n"
    "Question: What area is Jimmy Carter known for?\n"
    "Context: [Source: Jimmy Carter] James Earl Carter Jr. was an American politician and humanitarian who served as the 39th president from 1977 to 1981. [...] [Source: Jimmy Carter (boxer)] James Walter Carter was a three-time Undisputed World Lightweight Champion between 1951 and 1955.\n"
    'Answers: {"answers": ["James Earl Carter Jr. was an American politician.", "James Earl Carter Jr. was a humanitarian.", "James Earl Carter Jr. served as the 39th president of the United States from 1977 to 1981.", "James Walter Carter was a three-time Undisputed World Lightweight Champion between 1951 and 1955."]}\n\n'

    "Now answer the following.\n"
)

_CF_SYSTEM_PROMPT = (
    "Task: You will receive a question. "
    "Produce a JSON list of candidate answers.\n\n"
    "Rules:\n"
    "1. Identify all plausible candidate answers using world knowledge.\n"
    "2. For list-type queries, give each item as a separate candidate answer.\n"
    "3. Each answer must be a short, independent, declarative sentence.\n"
    '4. Return only valid JSON: {"answers": ["...", "...", ...]}.\n'
    '5. The answers list must contain at least one string.\n'
    "6. Do not include meta-commentary such as "
    "\"This is subjective...\" or \"I cannot determine...\".\n\n"

    "Examples:\n\n"

    "Example 1:\n"
    "Question: What is the capital of Georgia?\n"
    'Answers: {"answers": ["The capital of Georgia is Atlanta.", "The capital of Georgia is Tbilisi."]}\n\n'

    "Example 2:\n"
    "Question: What are some common programming languages?\n"
    'Answers: {"answers": ["Python is a common programming language.", '
    '"JavaScript is a common programming language.", '
    '"Java is a common programming language."]}\n\n'

    "Example 3:\n"
    "Question: What area is Jimmy Carter known for?\n"
    'Answers: {"answers": ["Jimmy Carter is known as a politician who served as the 39th president.", '
    '"Jimmy Carter is known as a humanitarian and diplomat."]}\n\n'

    "Now answer the following.\n"
)


def _build_prompt(query: str, context: str = "") -> str:
    """Build a single completion prompt for answer generation."""
    has_context = bool(context and context.strip())

    if has_context:
        system = _CG_SYSTEM_PROMPT
        user = (
            f"Question: {query}\n"
            f"Context: {context}\n"
            "Answers:"
        )
    else:
        system = _CF_SYSTEM_PROMPT
        user = (
            f"Question: {query}\n"
            "Answers:"
        )

    # Format as chat-style prompt for Qwen (uses ChatML template)
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ── Core generation ──────────────────────────────────────────────────────────

def generate_k_answers_qwen(
    query: str,
    k: int,
    llm: LLM,
    context: str = "",
) -> Tuple[List[str], float]:
    """Generate multiple plausible answers by calling vLLM 5 times (m=5), same logic as generate_k_answers().
    Returns (answers, generation_time_s).
    """

    prompt = _build_prompt(query, context)
    params = SamplingParams(temperature=CFG.llm_temperature, max_tokens=450)

    all_answers = []

    gen_start = time.perf_counter()
    for _ in range(5):
        outputs = llm.generate([prompt], params, use_tqdm=False)
        out = outputs[0]
        raw = out.outputs[0].text.strip()

        try:
            payload = json.loads(raw)
            answers = payload.get("answers", [])
            call_answers = []
            for item in answers:
                ans = _clean_answer_text(str(item))
                if ans and ans not in call_answers:
                    call_answers.append(ans)
                    all_answers.append(ans)
        except Exception:
            pass
    gen_time = time.perf_counter() - gen_start

    counts = collections.Counter(all_answers)
    unique_sorted = sorted(counts.keys(), key=lambda a: (-counts[a], a))

    final_answers = unique_sorted[:k]
    remaining = k - len(final_answers)
    if remaining > 0 and unique_sorted:
        total_count = sum(counts[ans] for ans in unique_sorted)
        quotas = [(counts[ans] / total_count) * remaining for ans in unique_sorted]
        floors = [int(q) for q in quotas]
        leftover = remaining - sum(floors)
        remainders = sorted(
            range(len(unique_sorted)), key=lambda i: -(quotas[i] - floors[i])
        )
        for i in range(leftover):
            floors[remainders[i]] += 1
        for i, ans in enumerate(unique_sorted):
            final_answers.extend([ans] * floors[i])
    elif not unique_sorted:
        final_answers = ["Unknown"] * k

    return final_answers, gen_time


# ── Cache builder ─────────────────────────────────────────────────────────────

def build_or_load_answer_cache_qwen(
    items: List[Dict],
    llm: Optional[LLM],
) -> Dict[str, Dict]:
    """Same as build_or_load_answer_cache() but uses local vLLM."""
    cache: Dict[str, Dict] = {}
    existing_logs = []

    def _sid_sort_key(rec: Dict):
        sid = rec.get("sample_id")
        try:
            return (0, int(sid))
        except Exception:
            return (1, str(sid))

    def _write_sorted_logs(logs: List[Dict], note: str):
        sorted_logs = sorted(logs, key=_sid_sort_key)
        with open(CFG.generation_log_path, "w", encoding="utf-8") as f:
            json.dump(sorted_logs, f, indent=2, ensure_ascii=False)
        print(f"{note}: wrote {len(sorted_logs)} records to {CFG.generation_log_path}")

    if os.path.exists(CFG.generation_log_path):
        try:
            with open(CFG.generation_log_path, "r", encoding="utf-8") as f:
                existing_logs = json.load(f)
                if not isinstance(existing_logs, list):
                    existing_logs = []
        except Exception:
            existing_logs = []

    for rec in existing_logs:
        sid = rec.get("sample_id")
        answers = rec.get("answers")
        distractors_U = rec.get("distractors_U", [])
        if (
            sid is not None
            and isinstance(answers, list)
            and len(answers) == CFG.k_answers
        ):
            cache[str(sid)] = {
                "answers": answers,
                "distractors_U": distractors_U,
                "generation_time_s": rec.get("generation_time_s", 0.0),
            }

    needed = {str(item["id"]): item for item in items}
    missing_ids = [sid for sid in needed if sid not in cache]

    print(
        f"Answer cache: {len(needed) - len(missing_ids)}/{len(needed)} cached, {len(missing_ids)} missing"
    )

    if missing_ids and llm is None:
        print(
            f"WARNING: {len(missing_ids)} missing cached generations and no vLLM model loaded. "
            f"Eval will use fallback for uncached items."
        )
        return cache

    new_logs = []
    for i, sid in enumerate(missing_ids, start=1):
        item = needed[sid]
        q = item["query"]
        print(f"[{i}/{len(missing_ids)}] generating answers for id={sid}")
        answers, gen_time = generate_k_answers_qwen(
            q,
            CFG.k_answers,
            llm,
            context=item.get("context", ""),
        )
        cache[str(sid)] = {"answers": answers, "distractors_U": [], "generation_time_s": round(gen_time, 4)}
        new_logs.append(
            {
                "sample_id": sid,
                "label": item["label"],
                "query": q,
                "answers": answers,
                "generation_time_s": round(gen_time, 4),
            }
        )

        # Save after each newly generated sample.
        merged_checkpoint = existing_logs + new_logs
        _write_sorted_logs(merged_checkpoint, note=f"Checkpoint ({len(new_logs)} new)")

    merged_final = existing_logs + new_logs
    if merged_final:
        _write_sorted_logs(merged_final, note="Final cache save")

    return cache
