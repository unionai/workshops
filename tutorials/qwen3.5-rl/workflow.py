"""RL post-training: GRPO on competition math, with a verifiable reward and a token budget.

    flyte run workflow.py baseline                       # the untouched model on MATH-500 (levels 1-3), greedy
    flyte run workflow.py pipeline                       # data -> GRPO (LoRA) -> base vs GRPO on held-out
    flyte run workflow.py pipeline --train_samples 60    # a short first run

GRPO samples a group of attempts per problem, scores each with the reward (mathtask.py), and
pushes the policy toward the attempts that scored above their group's mean. No labels beyond the
final answer, no reward model: the reward is a function, and the held-out number is recomputable.

Three numbers to watch, in order of trust: the held-out probe (greedy, problems never trained on,
charted live), the evaluate task's base-vs-GRPO on MATH-500, and only then the sampled training
reward, which is measured at temperature 1.0 while the policy is changing.
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import os
import random
import tempfile
import time

import flyte
import flyte.io
import flyte.report

import mathtask
from config import ARTIFACTS, MODEL, MODEL_ID, SHAPES, cpu_env, gpu_env
from report_helpers import make_bar_chart, make_line_chart, pipeline_step_indicator, wrap_report

logging.basicConfig(level=logging.WARNING, format="%(message)s", force=True)
log = logging.getLogger(__name__)
log.setLevel(logging.INFO)

TRAIN_DATASET = "EleutherAI/hendrycks_math"
EVAL_DATASET = "HuggingFaceH4/MATH-500"
ARTIFACT_NAME = f"{MODEL_ID}-math"
ARTIFACT_DESCRIPTION = "Qwen3.5-4B GRPO adapter for competition math under a token budget"
ARTIFACT_TASK = "text-generation"
ARTIFACT_ATTRS = lambda r: {"solve_rate": r["grpo"]["solve_rate"], "base_solve_rate": r["base"]["solve_rate"], "fixed": r["fixed"], "regressed": r["regressed"], "train_problems": r.get("train", {}).get("train_problems", "")}


def _esc(text) -> str:
    return html.escape(str(text))


# ------------------------------------------------------------------
# Task 1: data
# ------------------------------------------------------------------


@cpu_env.task(cache="auto")
async def prepare_data(max_level: int = 3, train_samples: int = 120, eval_samples: int = 200) -> flyte.io.Dir:
    """Train problems from MATH (levels <= max_level, every subject); held-out problems from MATH-500 at the same levels.

    MATH-500 is a fixed, published slice of the MATH test set, so the before/after number here is one other
    people can reproduce. The train split never overlaps it.
    """
    from datasets import Dataset, DatasetDict, concatenate_datasets, load_dataset

    parts = []
    for subject in mathtask.SUBJECTS:
        ds = load_dataset(TRAIN_DATASET, subject, split="train")
        ds = ds.filter(lambda ex: mathtask.level_of(ex["level"]) <= max_level and mathtask.boxed(ex["solution"]) is not None)
        parts.append(ds.map(lambda ex, s=subject: {"problem": ex["problem"], "answer": mathtask.boxed(ex["solution"]), "subject": s, "level": mathtask.level_of(ex["level"])}, remove_columns=ds.column_names))
    train = concatenate_datasets(parts).shuffle(seed=42).select(range(train_samples))

    test = load_dataset(EVAL_DATASET, split="test")
    test = test.filter(lambda ex: mathtask.level_of(ex["level"]) <= max_level)
    test = test.map(lambda ex: {"problem": ex["problem"], "answer": ex["answer"], "subject": ex["subject"].lower().replace(" ", "_").replace("&", "and"), "level": mathtask.level_of(ex["level"])}, remove_columns=test.column_names)
    test = test.shuffle(seed=42).select(range(min(eval_samples, len(test))))

    out = DatasetDict({"train": train, "eval": test})
    path = os.path.join(tempfile.mkdtemp(), "math")
    out.save_to_disk(path)
    log.info(f"math: {len(train)} train (levels <= {max_level}) / {len(test)} held-out from MATH-500")
    return await flyte.io.Dir.from_local(path)


# ------------------------------------------------------------------
# Shared
# ------------------------------------------------------------------


def _load(model_name: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    device = _device()
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, **({"device_map": "auto"} if device.type == "cuda" else {}))
    if device.type != "cuda":
        model = model.to(device)
    return model, tokenizer


def _device():
    """cuda on a GPU pod, mps on an Apple Silicon devbox, else cpu."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    if torch.backends.mps.is_available():
        try:
            import subprocess

            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=5).stdout.strip() + " (mps)"
        except Exception:
            return "Apple Silicon (mps)"
    return "cpu"


def _mem_gb(peak: bool = False) -> float:
    import torch

    if torch.cuda.is_available():
        return (torch.cuda.max_memory_allocated() if peak else torch.cuda.memory_allocated()) / 2**30
    if torch.backends.mps.is_available():
        return torch.mps.driver_allocated_memory() / 2**30
    return 0.0


def _prompt(tokenizer, problem: str) -> str:
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tokenizer.apply_chat_template(mathtask.messages(problem), enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(mathtask.messages(problem), **kwargs)


def solve_rate(model, tokenizer, problems: list[dict], max_new_tokens: int = 384, batch_size: int = 8) -> dict:
    """Greedy, thinking off, one attempt per problem. The number that counts."""
    import torch

    rows = []
    for i in range(0, len(problems), batch_size):
        chunk = problems[i : i + batch_size]
        batch = tokenizer([_prompt(tokenizer, p["problem"]) for p in chunk], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        outs = tokenizer.batch_decode(gen[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
        for p, out in zip(chunk, outs):
            rows.append({"output": out, "boxed": mathtask.boxed(out), "correct": mathtask.is_correct(out, p["answer"]), "tokens": int((gen.shape[1] - batch["input_ids"].shape[1]))})
    n = max(len(rows), 1)
    return {
        "solve_rate": round(sum(r["correct"] for r in rows) / n * 100, 1),
        "boxed_rate": round(sum(r["boxed"] is not None for r in rows) / n * 100, 1),
        "per_example": rows,
    }


# ------------------------------------------------------------------
# Task 2: GRPO
# ------------------------------------------------------------------


@gpu_env.task(report=True)
async def train(
    model_name: str,
    data_dir: flyte.io.Dir,
    epochs: int = 1,
    lr: float = 1e-5,
    batch_size: int = 8,
    grad_accum: int = 1,
    num_generations: int = 8,
    max_completion_length: int = 384,
    beta: float = 0.005,
    lora_r: int = 32,
    lora_alpha: int = 64,
    probe_every: int = 30,
    probe_problems: int = 40,
) -> flyte.io.Dir:
    """GRPO with a LoRA adapter; returns the adapter.

    Each step samples `num_generations` attempts for `batch_size * grad_accum / num_generations` problems
    and updates once. `beta` is the KL leash to the untouched model; with LoRA the reference is free (PEFT
    disables the adapter for that pass). Every `probe_every` steps the current adapter greedily solves
    `probe_problems` held-out problems, and that curve is the one to watch.
    """
    import torch
    from datasets import load_from_disk
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    if (batch_size * grad_accum) % num_generations != 0:
        raise ValueError("batch_size * grad_accum must be a multiple of num_generations")
    cuda = torch.cuda.is_available()
    gpu_name = _device_name()
    gpu_total_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if cuda else 0.0

    await flyte.report.replace.aio(wrap_report(f"<h2>Loading model</h2><h3>{_esc(model_name)}</h3><div class='card'><p>GRPO + LoRA on <b>{_esc(gpu_name)}</b>" + (f" ({gpu_total_gb:.1f} GiB)" if cuda else "") + "</p></div>"), do_flush=True)
    model, tokenizer = _load(model_name)
    weights_gb = _mem_gb()

    splits = load_from_disk(await data_dir.download())
    train_ds = splits["train"].map(lambda ex: {"prompt": mathtask.messages(ex["problem"])})  # `answer` rides along to the reward
    probe_set = list(splits["eval"])[-probe_problems:] if probe_problems > 0 else []  # the tail; evaluate scores the front

    targets = mathtask.discover_lora_targets(model)
    peft_config = LoraConfig(r=lora_r, lora_alpha=lora_alpha, target_modules=targets, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")

    training_log: list[dict] = []
    reward_log: list[dict] = []
    probe_log: list[dict] = []
    stats = {"groups": 0, "correct": 0, "boxed": 0, "total": 0, "len_sum": 0}
    loop = asyncio.get_running_loop()
    t0 = time.time()

    def _head(title: str) -> str:
        acc = stats["correct"] / max(stats["total"], 1) * 100
        return (
            f"<h2>{title}</h2><h3>{_esc(model_name)}</h3><div class='stat-grid'>"
            f"<div class='stat'><div class='value'>{_esc(gpu_name)}</div><div class='label'>GPU</div></div>"
            f"<div class='stat'><div class='value'>{(probe_log[-1]['held_out'] if probe_log else 0):.1f}%</div><div class='label'>Held-out greedy (probe)</div></div>"
            f"<div class='stat'><div class='value'>{acc:.1f}%</div><div class='label'>Sampled solve rate (training)</div></div>"
            f"<div class='stat'><div class='value'>{stats['total']:,}</div><div class='label'>Attempts scored</div></div>"
            f"<div class='stat'><div class='value'>{num_generations}</div><div class='label'>Group size</div></div>"
            f"<div class='stat'><div class='value'>{max_completion_length}</div><div class='label'>Token budget</div></div>"
            f"<div class='stat'><div class='value'>{len(train_ds)}</div><div class='label'>Train problems</div></div></div>"
            f"<div class='card'><b>LoRA targets ({len(targets)}):</b> <code>{', '.join(targets)}</code> &middot; rank {lora_r} &middot; beta {beta} &middot; lr {lr}</div>"
        )

    def _charts() -> str:
        out = ""
        if len(probe_log) >= 2:
            out += "<div class='chart-container'>" + make_line_chart(data=probe_log, x_key="step", y_keys=["held_out"], title=f"Held-out solve rate, greedy, {len(probe_set)} MATH-500 problems (the number that counts)", x_label="Step", y_label="Solved %", colors=["#0f3460"], y_max_cap=105.0, y_display_names={"held_out": "Held-out greedy"}) + "</div>"
        if len(reward_log) >= 2:
            out += "<div class='chart-container'>" + make_line_chart(data=reward_log, x_key="group", y_keys=["solve_rate", "boxed_rate"], title="Sampled attempts: correct and boxed (running %)", x_label="Group", y_label="%", colors=["#06d6a0", "#ffc107"], y_max_cap=105.0, y_display_names={"solve_rate": "Correct", "boxed_rate": "Boxed"}) + "</div>"
            out += "<div class='chart-container'>" + make_line_chart(data=reward_log, x_key="group", y_keys=["mean_len"], title="Attempt length (tokens)", x_label="Group", y_label="Mean tokens", colors=["#ef476f"]) + "</div>"
        losses = [e for e in training_log if "loss" in e]
        if len(losses) >= 2:
            out += "<div class='chart-container'>" + make_line_chart(data=losses, x_key="step", y_keys=["loss"], title="GRPO loss", x_label="Step", y_label="Loss", colors=["#5a7db5"]) + "</div>"
        return out

    def _live(max_steps: int) -> str:
        body = _head("GRPO in progress")
        if training_log:
            cur = training_log[-1]
            pct = cur["step"] / max_steps * 100 if max_steps else 0
            body += f"<div class='card'><b>Step {cur['step']}/{max_steps}</b> ({pct:.0f}%) | {(time.time() - t0) / 60:.1f} min<div style='background:#e9ecef;border-radius:4px;height:8px;margin-top:8px;'><div style='background:#0f3460;width:{pct:.1f}%;height:100%;border-radius:4px;'></div></div></div>"
        return wrap_report(body + _charts())

    def correctness(completions, answer, **kwargs):
        rewards = mathtask.correctness_reward(completions, answer)
        boxes = mathtask.format_reward(completions)
        for c, r, b in zip(completions, rewards, boxes):
            text = mathtask._text(c)
            stats["len_sum"] += len(tokenizer(text).input_ids)
            stats["total"] += 1
            stats["correct"] += int(r > 0)
            stats["boxed"] += int(b > 0)
        stats["groups"] += 1
        reward_log.append({
            "group": stats["groups"],
            "solve_rate": round(stats["correct"] / stats["total"] * 100, 2),
            "boxed_rate": round(stats["boxed"] / stats["total"] * 100, 2),
            "group_rate": round(sum(rewards) / len(rewards) * 100, 2),
            "mean_len": round(stats["len_sum"] / stats["total"], 1),
        })
        if stats["groups"] % 5 == 0:
            log.info(f"[reward] group {stats['groups']}: running correct={reward_log[-1]['solve_rate']}% boxed={reward_log[-1]['boxed_rate']}% this group={reward_log[-1]['group_rate']}% len={reward_log[-1]['mean_len']}")
        return rewards

    def _probe(m, step: int) -> None:
        if not probe_set:
            return
        was_training = m.training
        m.eval()
        try:
            rate = solve_rate(m, tokenizer, probe_set, max_completion_length)["solve_rate"]
        finally:
            m.train(was_training)
        probe_log.append({"step": step, "held_out": rate})
        log.info(f"[probe] step {step}: held-out greedy {rate}%")

    class Live(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            if probe_every > 0 and model is not None and state.global_step % probe_every == 0:
                _probe(model, state.global_step)
                asyncio.run_coroutine_threadsafe(flyte.report.replace.aio(_live(state.max_steps), do_flush=True), loop)

        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            entry = {"step": state.global_step}
            if "loss" in logs:
                entry["loss"] = round(float(logs["loss"]), 4)
            training_log.append(entry)
            log.info(f"step={state.global_step}/{state.max_steps}" + (f" loss={entry['loss']}" if "loss" in entry else ""))
            asyncio.run_coroutine_threadsafe(flyte.report.replace.aio(_live(state.max_steps), do_flush=True), loop)

    args = GRPOConfig(
        output_dir=os.path.join(tempfile.mkdtemp(), "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        num_generations=num_generations,
        max_completion_length=max_completion_length,
        beta=beta,
        chat_template_kwargs={"enable_thinking": False},  # the budget: answer directly, no <think> monologue
        mask_truncated_completions=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=5,
        save_strategy="no",
        bf16=cuda,  # mixed precision on CUDA; on mps the bf16 weights and fp32 adapters train without autocast
        report_to="none",
    )
    trainer = GRPOTrainer(model=model, args=args, train_dataset=train_ds, reward_funcs=[correctness, mathtask.format_reward], peft_config=peft_config, processing_class=tokenizer, callbacks=[Live()])
    trainable, total = trainer.model.get_nb_trainable_parameters()
    if trainable == 0:
        raise RuntimeError(f"LoRA attached to nothing. Discovered targets: {targets}")
    log.info(f"Trainable: {trainable:,} / {total:,} ({trainable / total * 100:.2f}%)")

    await asyncio.to_thread(_probe, trainer.model, 0)  # step 0: a zero-initialised LoRA is the base model
    await flyte.report.replace.aio(_live(trainer.state.max_steps or 0), do_flush=True)
    await asyncio.to_thread(trainer.train)
    if probe_set and (not probe_log or probe_log[-1]["step"] != trainer.state.global_step):
        await asyncio.to_thread(_probe, trainer.model, trainer.state.global_step)
    train_seconds = time.time() - t0
    peak_gb = _mem_gb(peak=True)

    adapter_dir = os.path.join(tempfile.mkdtemp(), "adapter")
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    vllm_adapter_copy(adapter_dir)
    first10 = reward_log[:10]
    last10 = reward_log[-10:]
    metrics = {
        "gpu": gpu_name, "gpu_total_gb": round(gpu_total_gb, 1), "weights_gb": round(weights_gb, 2), "peak_gb": round(peak_gb, 2),
        "train_seconds": round(train_seconds), "attempts_scored": stats["total"], "trainable_params": trainable, "total_params": total,
        "lora_targets": targets, "num_generations": num_generations, "beta": beta, "lr": lr, "epochs": epochs,
        "max_completion_length": max_completion_length, "train_problems": len(train_ds), "probe_problems": len(probe_set),
        "first_groups_solve_rate": round(sum(r["group_rate"] for r in first10) / max(len(first10), 1), 1),
        "last_groups_solve_rate": round(sum(r["group_rate"] for r in last10) / max(len(last10), 1), 1),
        "probe_first": probe_log[0]["held_out"] if probe_log else None, "probe_last": probe_log[-1]["held_out"] if probe_log else None,
        "probe_curve": probe_log, "reward_curve": reward_log,
    }
    with open(os.path.join(adapter_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f)

    await flyte.report.replace.aio(
        wrap_report(
            _head("GRPO complete") + "<div class='stat-grid'>"
            f"<div class='stat'><div class='value'>{metrics['probe_first']}%</div><div class='label'>Held-out, before</div></div>"
            f"<div class='stat'><div class='value'>{metrics['probe_last']}%</div><div class='label'>Held-out, after</div></div>"
            f"<div class='stat'><div class='value'>{metrics['first_groups_solve_rate']}% &rarr; {metrics['last_groups_solve_rate']}%</div><div class='label'>Sampled, first &rarr; last 10 groups</div></div>"
            f"<div class='stat'><div class='value'>{peak_gb:.1f} GiB</div><div class='label'>Peak VRAM</div></div>"
            f"<div class='stat'><div class='value'>{train_seconds / 60:.0f} min</div><div class='label'>Train time</div></div></div>"
            + _charts()
            + "<div class='note'>The sampled solve rate is measured at temperature 1.0 while the policy is changing and understates "
            "the gain. The held-out probe (greedy, MATH-500 problems never trained on) is the honest live number; the evaluate task "
            "repeats it on a larger set with per-subject breakdown.</div>"
        ),
        do_flush=True,
    )
    return await flyte.io.Dir.from_local(adapter_dir)


# ------------------------------------------------------------------
# Task 3: evaluate
# ------------------------------------------------------------------


@gpu_env.task(report=True)
async def evaluate(model_name: str, adapter_dir: flyte.io.Dir | None, data_dir: flyte.io.Dir, num_examples: int = 120, max_new_tokens: int = 384) -> str:
    """Solve rate of the base, then of base + adapter, on the same held-out MATH-500 problems. Greedy, thinking off, same budget."""
    import torch
    from datasets import load_from_disk

    problems = list(load_from_disk(await data_dir.download())["eval"])[:num_examples]
    await flyte.report.replace.aio(wrap_report(f"<h2>Evaluation</h2><div class='card'><p>Loading {_esc(model_name)}, scoring {len(problems)} held-out problems…</p></div>"), do_flush=True)
    model, tokenizer = _load(model_name)
    model.eval()
    base = await asyncio.to_thread(solve_rate, model, tokenizer, problems, max_new_tokens)
    log.info(f"Base: {base['solve_rate']}% solved, {base['boxed_rate']}% boxed")
    result = {"model": model_name, "num_problems": len(problems), "base": {k: v for k, v in base.items() if k != "per_example"}}
    ft = None
    train_metrics = None
    if adapter_dir is not None:
        from peft import PeftModel

        await flyte.report.replace.aio(wrap_report(f"<h2>Evaluation</h2><div class='card'><p>Base: {base['solve_rate']}%. Attaching the GRPO adapter…</p></div>"), do_flush=True)
        path = await adapter_dir.download()
        model = PeftModel.from_pretrained(model, path)
        model.eval()
        ft = await asyncio.to_thread(solve_rate, model, tokenizer, problems, max_new_tokens)
        log.info(f"GRPO: {ft['solve_rate']}% solved, {ft['boxed_rate']}% boxed")
        result["grpo"] = {k: v for k, v in ft.items() if k != "per_example"}
        result["improvement"] = round(ft["solve_rate"] - base["solve_rate"], 1)
        result["fixed"] = sum(1 for b, f in zip(base["per_example"], ft["per_example"]) if not b["correct"] and f["correct"])
        result["regressed"] = sum(1 for b, f in zip(base["per_example"], ft["per_example"]) if b["correct"] and not f["correct"])
        mp = os.path.join(path, "train_metrics.json")
        if os.path.exists(mp):
            with open(mp) as f:
                train_metrics = json.load(f)
            for k in ("reward_curve", "probe_curve"):
                train_metrics.pop(k, None)
            result["train"] = train_metrics
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    subjects = sorted({p["subject"] for p in problems})

    def by_subject(scored):
        return [round(sum(scored["per_example"][i]["correct"] for i, p in enumerate(problems) if p["subject"] == s) / max(sum(1 for p in problems if p["subject"] == s), 1) * 100, 1) for s in subjects]

    series = {"Base": [base["solve_rate"], base["boxed_rate"]]}
    colors = ["#adb5bd"]
    subj = {"Base": by_subject(base)}
    stats = f"<div class='stat-grid'><div class='stat'><div class='value'>{base['solve_rate']}%</div><div class='label'>Base solved</div></div>"
    if ft:
        series["GRPO"] = [ft["solve_rate"], ft["boxed_rate"]]
        colors.append("#0f3460")
        subj["GRPO"] = by_subject(ft)
        imp = result["improvement"]
        badge = "badge-success" if imp > 0 else "badge-danger" if imp < 0 else "badge-info"
        stats += (
            f"<div class='stat'><div class='value'>{ft['solve_rate']}%</div><div class='label'>GRPO solved</div></div>"
            f"<div class='stat'><div class='value'><span class='badge {badge}'>{imp:+.1f}pp</span></div><div class='label'>Improvement</div></div>"
            f"<div class='stat'><div class='value'>{result['fixed']} / {result['regressed']}</div><div class='label'>Fixed / regressed</div></div>"
            f"<div class='stat'><div class='value'>{base['boxed_rate']}% &rarr; {ft['boxed_rate']}%</div><div class='label'>Boxed an answer</div></div>"
        )
    stats += f"<div class='stat'><div class='value'>{len(problems)}</div><div class='label'>MATH-500 problems, levels 1-3</div></div></div>"
    if train_metrics:
        stats += (
            "<div class='stat-grid'>"
            f"<div class='stat'><div class='value'>{train_metrics['first_groups_solve_rate']}% &rarr; {train_metrics['last_groups_solve_rate']}%</div><div class='label'>Sampled, first &rarr; last 10 groups</div></div>"
            f"<div class='stat'><div class='value'>{train_metrics['peak_gb']} GiB</div><div class='label'>Peak VRAM</div></div>"
            f"<div class='stat'><div class='value'>{train_metrics['train_seconds'] // 60} min</div><div class='label'>Train time</div></div>"
            f"<div class='stat'><div class='value'>{train_metrics['attempts_scored']:,}</div><div class='label'>Attempts scored</div></div></div>"
        )
    rows = ""
    for i, p in enumerate(problems[:10]):
        b = base["per_example"][i]
        cells = f"<tr><th>Gold</th><td colspan=2><code>{_esc(p['answer'])}</code></td></tr><tr><th>Base</th><td><pre style='white-space:pre-wrap;margin:0;font-size:0.85em'>{_esc(b['output'][-500:])}</pre></td><td><span class='badge {'badge-success' if b['correct'] else 'badge-danger'}'>{'correct' if b['correct'] else 'wrong'}</span></td></tr>"
        if ft:
            f_ = ft["per_example"][i]
            cells += f"<tr><th>GRPO</th><td><pre style='white-space:pre-wrap;margin:0;font-size:0.85em'>{_esc(f_['output'][-500:])}</pre></td><td><span class='badge {'badge-success' if f_['correct'] else 'badge-danger'}'>{'correct' if f_['correct'] else 'wrong'}</span></td></tr>"
        rows += f"<div class='card'><p><b>{_esc(p['subject'])}, level {p['level']}:</b> {_esc(p['problem'][:400])}</p><table>{cells}</table></div>"

    await flyte.report.replace.aio(
        wrap_report(
            f"<h2>Evaluation results</h2><h3>{_esc(model_name)}</h3>" + stats
            + "<div class='chart-container'>" + make_bar_chart(["Solved", "Boxed an answer"], series, title="Held-out MATH-500, levels 1-3 (%)", colors=colors, y_max_cap=100.0) + "</div>"
            + "<div class='chart-container'>" + make_bar_chart(subjects, subj, title="Solved by subject (%)", colors=colors, y_max_cap=100.0, width=900) + "</div>"
            + "<h3>Side by side</h3>" + rows
            + f"<div class='note'>An answer counts if the last \\boxed{{}} is equivalent to the gold under math-verify. Greedy decoding, thinking off, "
            f"{max_new_tokens}-token budget for both models, so the comparison is the policy, not the sampling.</div>"
        ),
        do_flush=True,
    )
    return json.dumps(result)


# ------------------------------------------------------------------
# Union artifacts, with an open-source fallback
# ------------------------------------------------------------------

_REGISTRY: str | None = None


async def registry() -> str:
    """`artifacts` on a platform with an artifact registry (Union), `outputs` everywhere else.

    Decided once per process, by asking. A devbox or open-source Flyte accepts `artifacts.new(...)`
    without complaint and then has nothing to find, so one lookup is the only reliable test. In
    `outputs` mode the trained weights are passed around as task outputs: the same files, no
    registry, no card, no lineage tab.
    """
    global _REGISTRY
    if _REGISTRY is None:
        ctx = flyte.ctx()
        if not ARTIFACTS or ctx is None or ctx.mode == "local":
            _REGISTRY = "outputs"
        else:
            from flyte.remote import Artifact

            try:
                async for _ in Artifact.listall.aio(name=ARTIFACT_NAME):
                    break
                _REGISTRY = "artifacts"
            except Exception as e:  # noqa: BLE001
                if "not found" not in str(e).lower() and "unimplemented" not in str(e).lower():
                    raise
                _REGISTRY = "outputs"
    return _REGISTRY


@cpu_env.task(produces_artifacts=True)
async def publish(trained: flyte.io.Dir, result_json: str) -> tuple[flyte.io.Dir, str]:
    """Register the trained weights as a new version of the `{MODEL_ID}-math` model artifact, with the numbers on its card.

    A task output wrapped with `artifacts.new` is how a run registers a version: Union stamps the producing
    action on it, so the artifact's lineage leads back to this pipeline and the data it trained on.
    """
    import dataclasses

    import flyte.artifacts as artifacts

    result = json.loads(result_json)
    version = f"v{int(time.time())}"
    numbers = {k: v for k, v in result.items() if k not in ("model",)}
    card = artifacts.Card.create_from(
        content=f"# {ARTIFACT_NAME} {version}\n\nTrained from `{result.get('model', MODEL)}`.\n\n```json\n{json.dumps(numbers, indent=2)}\n```",
        format="md",
        card_type="model",
    )
    meta = artifacts.Metadata.create_model_metadata(
        name=ARTIFACT_NAME, version=version, description=ARTIFACT_DESCRIPTION, framework="transformers",
        architecture="qwen3_5", task=ARTIFACT_TASK, serial_format="safetensors", card=card,
    )
    meta = dataclasses.replace(meta, attrs={**(meta.attrs or {}), **{k: str(v) for k, v in ARTIFACT_ATTRS(result).items()}})
    return artifacts.new(trained, meta), version


# ------------------------------------------------------------------
# A vLLM-ready copy of the adapter
# ------------------------------------------------------------------

def vllm_adapter_copy(adapter_dir: str) -> str:
    """Write `<adapter_dir>/vllm/`: the same adapter with its tensor names under the multimodal checkpoint's prefix.

    Training uses the text-only class (`Qwen3_5ForCausalLM`), whose modules live under `model.layers`. vLLM serves
    the checkpoint's own class (`Qwen3_5ForConditionalGeneration`, vision tower skipped), whose language model lives
    under `model.language_model.layers`. vLLM matches adapter tensors to modules by full name, and an adapter whose
    names do not match is loaded without complaint and applied to nothing: the served "adapter" answers exactly like
    the base. The copy here is what `serve.py` mounts; the original stays as PEFT saved it for `evaluate`.
    """
    import json
    import shutil

    from safetensors.numpy import load_file, save_file

    src = os.path.join(adapter_dir, "adapter_model.safetensors")
    if not os.path.exists(src):
        return ""
    dst_dir = os.path.join(adapter_dir, "vllm")
    os.makedirs(dst_dir, exist_ok=True)
    tensors = load_file(src)
    renamed = {k.replace("base_model.model.model.layers.", "base_model.model.model.language_model.layers.", 1): v for k, v in tensors.items()}
    save_file(renamed, os.path.join(dst_dir, "adapter_model.safetensors"))
    shutil.copy(os.path.join(adapter_dir, "adapter_config.json"), os.path.join(dst_dir, "adapter_config.json"))
    with open(os.path.join(dst_dir, "README.md"), "w") as f:
        f.write("Adapter tensors renamed for vLLM's multimodal module layout (model.language_model.layers). Mount this directory with --lora-modules.\n")
    return dst_dir


@cpu_env.task
async def vllmify(adapter: flyte.io.Dir) -> flyte.io.Dir:
    """Add the vLLM-ready copy to an adapter trained before this step existed, and return the directory."""
    local = await adapter.download()
    vllm_adapter_copy(local)
    return await flyte.io.Dir.from_local(local)


# ------------------------------------------------------------------
# Entrypoints
# ------------------------------------------------------------------


@cpu_env.task(report=True)
async def pipeline(
    model_name: str = MODEL,
    gpu: str = "",
    epochs: int = 1,
    lr: float = 1e-5,
    beta: float = 0.005,
    batch_size: int = 8,
    grad_accum: int = 1,
    num_generations: int = 8,
    max_completion_length: int = 384,
    max_level: int = 3,
    train_samples: int = 120,
    eval_samples: int = 200,
    num_eval_examples: int = 120,
    lora_r: int = 32,
    lora_alpha: int = 64,
    probe_every: int = 30,
    probe_problems: int = 40,
) -> flyte.io.Dir:
    """Data, GRPO on the chosen GPU, base vs GRPO on held-out MATH-500. Returns the adapter."""
    override = (lambda t: t.override(resources=SHAPES[gpu])) if gpu else (lambda t: t)
    steps = ["Data", "GRPO", "Evaluate"]
    header = f"<h2>GRPO on competition math</h2><h3>{_esc(model_name)} &middot; MATH levels 1-{max_level}, {max_completion_length}-token budget</h3>"
    await flyte.report.replace.aio(wrap_report(header + pipeline_step_indicator(0, steps)), do_flush=True)
    data_dir = await prepare_data(max_level, train_samples, eval_samples)
    await flyte.report.replace.aio(wrap_report(header + pipeline_step_indicator(1, steps) + "<div class='card'><p>Training. Open the <b>train</b> task to watch the held-out probe climb.</p></div>"), do_flush=True)
    adapter = await override(train)(model_name, data_dir, epochs, lr, batch_size, grad_accum, num_generations, max_completion_length, beta, lora_r, lora_alpha, probe_every, probe_problems)
    await flyte.report.replace.aio(wrap_report(header + pipeline_step_indicator(2, steps) + "<div class='card'><p>Scoring base vs GRPO on held-out problems…</p></div>"), do_flush=True)
    result_json = await override(evaluate)(model_name, adapter, data_dir, num_eval_examples, max_completion_length)
    result = json.loads(result_json)
    version = ""
    if await registry() == "artifacts":
        adapter, version = await publish(adapter, result_json)
        log.info(f"published {ARTIFACT_NAME} {version}")
    imp = result["improvement"]
    badge = "badge-success" if imp > 0 else "badge-danger" if imp < 0 else "badge-info"
    tm = result.get("train", {})
    await flyte.report.replace.aio(
        wrap_report(
            header + pipeline_step_indicator(3, steps) + "<div class='stat-grid'>"
            f"<div class='stat'><div class='value'>{result['base']['solve_rate']}%</div><div class='label'>Base solved</div></div>"
            f"<div class='stat'><div class='value'>{result['grpo']['solve_rate']}%</div><div class='label'>GRPO solved</div></div>"
            f"<div class='stat'><div class='value'><span class='badge {badge}'>{imp:+.1f}pp</span></div><div class='label'>Improvement</div></div>"
            f"<div class='stat'><div class='value'>{result['fixed']} / {result['regressed']}</div><div class='label'>Fixed / regressed</div></div>"
            f"<div class='stat'><div class='value'>{tm.get('peak_gb', '?')} GiB</div><div class='label'>Peak VRAM</div></div>"
            f"<div class='stat'><div class='value'>{tm.get('train_seconds', 0) // 60} min</div><div class='label'>Train time</div></div></div>"
            "<div class='note'>Open <b>train</b> for the live reward and probe curves and <b>evaluate</b> for per-subject bars and side-by-side answers. "
            "The output is the adapter: point <code>serve.py</code> at this run to deploy it."
            + (f" Published as artifact <b>{ARTIFACT_NAME}</b> version <b>{version}</b>: its card carries these numbers, and <code>serve.py --artifact</code> binds to it by name." if version else "")
            + "</div>"
        ),
        do_flush=True,
    )
    log.info(f"GRPO: {result['base']['solve_rate']}% -> {result['grpo']['solve_rate']}% ({imp:+.1f}pp)")
    return adapter


@cpu_env.task
async def baseline(model_name: str = MODEL, gpu: str = "", max_level: int = 3, train_samples: int = 120, eval_samples: int = 200, num_eval_examples: int = 120, max_completion_length: int = 384) -> str:
    """The untouched model on the same held-out problems `pipeline` uses. Run this first."""
    data_dir = await prepare_data(max_level, train_samples, eval_samples)
    task = evaluate.override(resources=SHAPES[gpu]) if gpu else evaluate
    result = await task(model_name, None, data_dir, num_eval_examples, max_completion_length)
    log.info(result)
    return result
