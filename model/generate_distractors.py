"""
generate_distractors.py — Backbone-agnostic local distractor generation.

Uses a local vLLM model (Qwen, Llama-2, or any other chat model) to generate
adversarial distractors. The chat prompt is formatted via the model's own
tokenizer chat template, so the same module works for any backbone.
"""

import json
import re
from typing import Dict, List

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


_SYSTEM_PROMPT = (
    "Task: Generate three distractor answers for the given question. "
    "Each should be plausible, but verifiably invalid with respect to the provided valid answers and, when available, context.\n\n"
    "Allowed distractor types:\n"
    "1. Partial answer: Omit a required component from a multi-part valid answer.\n"
    "2. Role swap or misattribution: Reassign entities from the context to incorrect roles or relationships.\n"
    "3. Controlled perturbation: Modify a date, number, name, or attribute appearing in the context or valid answers.\n\n"
    "Constraints:\n"
    "- Do not introduce real-world entities, items, or facts absent from the provided information.\n"
    "- Do not generate paraphrases, close synonyms, or valid subsets of the valid answers.\n"
    "- Each distractor must be grounded in the provided information but altered so that it is invalid.\n"
    "- Match the style, tone, and sentence structure of the valid answers.\n"
    "- Use at least two distinct distractor types across the three outputs.\n"
    '- Return only valid JSON: {"distractors": ["...", "...", "..."]}.\n'
)


def _build_user_prompt(query: str, valid_answers: List[str], context: str) -> str:
    lines = [f"Question: {query}"]
    if context and context.strip():
        lines.append(f"Context: {context}")
    lines.append(f"Generated Valid Answers: {json.dumps(valid_answers)}")
    lines.append("Distractors:")
    return "\n".join(lines)


_COMPLETION_PREFIX = '{"distractors": ["'


def _format_prompt(tokenizer, query: str, valid_answers: List[str], context: str) -> str:
    """Format the distractor prompt for whichever backbone the tokenizer belongs to."""
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user",   "content": _build_user_prompt(query, valid_answers, context)},
    ]
    base = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return base + _COMPLETION_PREFIX


def _parse_distractors(raw: str) -> List[str]:
    """Extract a list of distractor strings from a model response."""
    if not raw.lstrip().startswith(("{", "[")):
        raw = _COMPLETION_PREFIX + raw

    obj_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if obj_match:
        try:
            payload = json.loads(obj_match.group(0))
            items = payload.get("distractors")
            if isinstance(items, list):
                return [str(d) for d in items]
        except Exception:
            pass
    list_match = re.search(r"\[.*\]", raw, re.DOTALL)
    if list_match:
        try:
            items = json.loads(list_match.group(0))
            if isinstance(items, list):
                return [str(d) for d in items]
        except Exception:
            pass
    return []


def generate_distractors(
    llm: LLM,
    tokenizer,
    query: str,
    valid_answers: List[str],
    context: str = "",
) -> List[str]:
    """Generate 3 adversarial distractors using a local vLLM model."""
    prompt = _format_prompt(tokenizer, query, valid_answers, context)
    params = SamplingParams(temperature=0.8, max_tokens=300)

    for attempt in range(3):
        try:
            outputs = llm.generate([prompt], params, use_tqdm=False)
            raw = outputs[0].outputs[0].text.strip()
            distractors = _parse_distractors(raw)
            if len(distractors) >= 3:
                return distractors[:3]
        except Exception as e:
            if attempt == 2:
                print(f"Failed distractor generation for '{query[:60]}': {e}")
    return []


def generate_all_distractors(
    llm: LLM,
    model_name: str,
    gen_path: str,
    final_data_path: str,
    regenerate: bool = False,
) -> int:
    """
    Populate distractors_U in the generation log at gen_path using local vLLM.
    Works with any chat-tuned backbone (Qwen, Llama-2, ...) — prompt formatting
    is delegated to the backbone's own tokenizer chat template.
    Returns the number of items updated.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    print(f"[Distractors] Loading data from {final_data_path}...")
    with open(final_data_path, "r", encoding="utf-8") as f:
        final_data = json.load(f)

    query_to_context: Dict[str, str] = {}
    for entry in final_data:
        ctx_texts = []
        for interp in entry.get("interpretations", []):
            for ctx in interp.get("context", []):
                title = ctx.get("doc_title", "")
                text  = ctx.get("text", "")
                if title and text:
                    ctx_texts.append(f"[Source: {title}] {text}")
                elif text:
                    ctx_texts.append(text)
        query_to_context[entry["query"]] = "\n".join(ctx_texts)

    print(f"[Distractors] Loading generations from {gen_path}...")
    with open(gen_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    save_count = 0
    total = len(data)
    print(f"[Distractors] {total} items to check...")

    for i, item in enumerate(data):
        needs = (
            regenerate
            or "distractors_U" not in item
            or not isinstance(item["distractors_U"], list)
            or len(item["distractors_U"]) < 3
        )
        if not needs:
            continue

        query         = item["query"]
        context       = query_to_context.get(query, "")
        valid_answers = list(dict.fromkeys(item.get("answers", [])))[:5]

        print(f"  [{i+1}/{total}] {query[:55]}...")
        distractors = generate_distractors(llm, tokenizer, query, valid_answers, context)
        if distractors and isinstance(distractors, list) and len(distractors) >= 3:
            item["distractors_U"] = distractors[:3]
            save_count += 1
        else:
            print(f"  [{i+1}/{total}] Failed to generate 3 distractors — skipping.")

        if save_count > 0 and save_count % 10 == 0:
            with open(gen_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"  --- Checkpoint: {save_count} updated ---")

    if save_count > 0:
        with open(gen_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"[Distractors] Done — {save_count}/{total} items updated → {gen_path}")
    else:
        print(f"[Distractors] All items already have distractors_U — {gen_path}")

    return save_count
