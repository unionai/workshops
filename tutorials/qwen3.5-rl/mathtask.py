"""The task: competition math with a verifiable answer. Everything task-specific lives here.

    train   MATH (EleutherAI/hendrycks_math), levels 1-3, every subject
    eval    MATH-500 (HuggingFaceH4/MATH-500), the standard 500-problem test slice, levels 1-3
    reward  1.0 if the \\boxed{} answer is equivalent to the gold (math-verify), else 0.0;
            plus 0.2 for putting the answer in a \\boxed{} at all (the format reward)

Swap this module (load, prompt, reward) to post-train the same model on something else; the
pipeline in workflow.py does not know what a math problem is.

The budget is the point. Thinking is off and attempts are capped at a few hundred tokens, so the
model cannot buy accuracy with a 4,000-token monologue. What GRPO teaches under that cap is to get
to a boxed answer, and to be right more often when it does.
"""

from __future__ import annotations

import re

SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus")

SYSTEM_PROMPT = (
    "Solve the math problem. Reason briefly and concretely, in at most 200 words, then give the final answer "
    "as \\boxed{...} on its own line. Do not restate the problem."
)


def messages(problem: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": problem}]


def level_of(text: str | int) -> int:
    """'Level 3' -> 3; MATH-500 already stores the int."""
    if isinstance(text, int):
        return text
    m = re.search(r"\d", str(text))
    return int(m.group(0)) if m else 0


def boxed(text: str) -> str | None:
    """The content of the last \\boxed{...} in the text, with nested braces handled."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    k = j
    while k < len(text) and depth:
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        k += 1
    return text[j : k - 1].strip() if depth == 0 else None


def is_correct(output: str, gold: str) -> bool:
    """math-verify equivalence between the model's boxed answer and the gold; falls back to a normalized string match."""
    answer = boxed(output)
    if answer is None:
        return False
    try:
        from math_verify import parse, verify

        g = parse(f"${gold}$") if not gold.strip().startswith("$") else parse(gold)
        a = parse(f"${answer}$")
        if g and a and verify(g, a):
            return True
    except Exception:
        pass
    norm = lambda s: re.sub(r"\s|\\left|\\right|\\!|\\,|\$", "", s).replace("dfrac", "frac").replace("tfrac", "frac")
    return norm(answer) == norm(gold)


def correctness_reward(completions, answer, **kwargs) -> list[float]:
    return [1.0 if is_correct(_text(c), a) else 0.0 for c, a in zip(completions, answer)]


def format_reward(completions, **kwargs) -> list[float]:
    return [0.2 if boxed(_text(c)) is not None else 0.0 for c in completions]


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return str(completion)


# ------------------------------------------------------------------
# LoRA targets, discovered rather than guessed (Qwen3.5 is three Gated DeltaNet blocks per attention block)
# ------------------------------------------------------------------

_SKIP_SUFFIXES = ("lm_head", "embed_tokens", "router", "shared_expert_gate")
_SKIP_PATHS = ("visual", "vision")


def discover_lora_targets(model) -> list[str]:
    import torch.nn as nn

    names: set[str] = set()
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or any(p in full_name for p in _SKIP_PATHS):
            continue
        leaf = full_name.rsplit(".", 1)[-1]
        if any(leaf.endswith(s) for s in _SKIP_SUFFIXES):
            continue
        names.add(leaf)
    return sorted(names)
