"""
generation_llama2.py — Local Llama-2 answer generation.

Provides `generate_k_answers_llama2`, backed by a Hugging Face text-generation
pipeline. Uses the completion-prefix trick because the runner targets Llama-2
base (not chat-tuned), so chat templates do not apply.
"""

import collections
import json
import re
from typing import List

from datasets import Dataset as HFDataset
from transformers.pipelines.pt_utils import KeyDataset


_CG_SYSTEM_PREAMBLE = (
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
    'Question: What is the capital of Georgia?\n'
    "Context: [Source: Georgia (U.S. state)] Georgia is a state in the southeastern region of the United States. [...] Atlanta, a global city, is both the state's capital and its largest city. [Source: Tbilisi] Tbilisi is the capital and largest city of Georgia [...]\n"
    'Answers: {"answers": ["The capital of Georgia is Atlanta.", "The capital of Georgia is Tbilisi."]}\n\n'

    "Example 2:\n"
    'Question: When did the first Avatar film come out?\n'
    'Context: [Source: Avatar (2009 film)] Avatar premiered in London on December 10, 2009, and was released theatrically worldwide from December 16 to 18. [...] The Special Edition re-release of Avatar was released in theaters on August 27, 2010.\n'
    'Answers: {"answers": ["The first Avatar film premiered in London on December 10, 2009.", "The first Avatar film was released worldwide from December 16 to 18, 2009.", "The Special Edition of the first Avatar film was re-released on August 27, 2010."]}\n\n'

    "Example 3:\n"
    'Question: What area is Jimmy Carter known for?\n'
    'Context: [Source: Jimmy Carter] James Earl Carter Jr. was an American politician and humanitarian who served as the 39th president from 1977 to 1981. [...] [Source: Jimmy Carter (boxer)] James Walter Carter was a three-time Undisputed World Lightweight Champion between 1951 and 1955.\n'
    'Answers: {"answers": ["James Earl Carter Jr. was an American politician.", "James Earl Carter Jr. was a humanitarian.", "James Earl Carter Jr. served as the 39th president of the United States from 1977 to 1981.", "James Walter Carter was a three-time Undisputed World Lightweight Champion between 1951 and 1955."]}\n\n'

    "Now answer the following.\n"
)

_CF_SYSTEM_PREAMBLE = (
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
    'Question: What is the capital of Georgia?\n'
    'Answers: {"answers": ["The capital of Georgia is Atlanta.", "The capital of Georgia is Tbilisi."]}\n\n'

    "Example 2:\n"
    'Question: What are some common programming languages?\n'
    'Answers: {"answers": ["Python is a common programming language.", '
    '"JavaScript is a common programming language.", '
    '"Java is a common programming language."]}\n\n'

    "Example 3:\n"
    'Question: What area is Jimmy Carter known for?\n'
    'Answers: {"answers": ["Jimmy Carter is known as a politician who served as the 39th president.", '
    '"Jimmy Carter is known as a humanitarian and diplomat."]}\n\n'

    "Now answer the following.\n"
)


def _build_completion_prompt(query: str, context: str = "", force_cf: bool = False) -> str:
    """
    Build a completion-style prompt for Llama-2.
    Mirrors the appendix prompt tables, with a `{"answers": [` completion
    prefix appended after `Answers:` so the model finishes well-formed JSON.
    force_cf=True uses the CF prompt even when context is non-empty.
    """
    has_ctx = bool(context and context.strip()) and not force_cf
    if has_ctx:
        return (
            _CG_SYSTEM_PREAMBLE
            + f"Question: {query}\n"
            + f"Context: {context[:800]}\n"
            + 'Answers: {"answers": ['
        )
    else:
        return (
            _CF_SYSTEM_PREAMBLE
            + f"Question: {query}\n"
            + 'Answers: {"answers": ['
        )


def _parse_answers(raw: str) -> List[str]:
    """
    Best-effort JSON parse for LLaMA-2 completion output.
    raw is the model output AFTER the prefix '{"answers": [' was appended to the prompt;
    the model completes the list.  We reconstruct the full JSON and parse it.
    """
    raw = raw.strip()
    if raw.startswith('{"answers":'):
        full = raw
    else:
        full = '{"answers": [' + raw

    brace_depth = 0
    end_idx = len(full)
    for ci, ch in enumerate(full):
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0:
                end_idx = ci + 1
                break

    candidate = full[:end_idx]
    try:
        payload = json.loads(candidate)
        answers = payload.get("answers", [])
        if isinstance(answers, list):
            return [str(a).strip().strip('"').strip("'") for a in answers if str(a).strip()]
    except Exception:
        pass

    found = re.findall(r'"([^"]{5,})"', raw)
    return [f.strip() for f in found if len(f.strip()) > 4]


def _dedup_and_pad(all_answers: List[str], k: int) -> List[str]:
    """Dedup + frequency-sort a raw answer list, pad/truncate to exactly k."""
    counts        = collections.Counter(all_answers)
    unique_sorted = sorted(counts.keys(), key=lambda a: (-counts[a], a))
    final         = unique_sorted[:k]
    remaining     = k - len(final)
    if remaining > 0 and unique_sorted:
        total    = sum(counts[a] for a in unique_sorted)
        quotas   = [(counts[a] / total) * remaining for a in unique_sorted]
        floors   = [int(q) for q in quotas]
        leftover = remaining - sum(floors)
        order    = sorted(range(len(unique_sorted)), key=lambda i: -(quotas[i] - floors[i]))
        for i in range(leftover):
            floors[order[i]] += 1
        for i, a in enumerate(unique_sorted):
            final.extend([a] * floors[i])
    elif not unique_sorted:
        final = ["Unknown"] * k
    return final[:k]


def generate_k_answers_llama2(
    query: str,
    context: str,
    k: int,
    llm_pipe,
    batch_size: int,
    temperature: float,
    force_cf: bool = False,
    n_rounds: int = 5,
) -> List[str]:
    """
    Generate answers for a single item by running n_rounds prompts batched
    together on the GPU.  Returns exactly k answers.
    """
    prompt = _build_completion_prompt(query, context, force_cf=force_cf)
    prompts = [prompt] * n_rounds

    gen_kwargs = dict(
        max_new_tokens=128, do_sample=True,
        temperature=temperature, top_p=0.95,
        return_full_text=False,
        pad_token_id=llm_pipe.tokenizer.eos_token_id,
    )

    ds = HFDataset.from_dict({"text": prompts})
    raw_answers: List[str] = []
    for result in llm_pipe(KeyDataset(ds, "text"), batch_size=batch_size, **gen_kwargs):
        item = result[0] if isinstance(result, list) else result
        raw_answers.extend(a for a in _parse_answers(item["generated_text"]) if a)

    return _dedup_and_pad(raw_answers, k)
