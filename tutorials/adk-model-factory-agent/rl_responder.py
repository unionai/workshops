"""Step 8: RL-train the support agent's responder, a small open model, with GRPO.

After step 3 the router is a model you own; the replies are still written by an API model,
one call per ticket. This step trains Qwen2.5-0.5B-Instruct to write them instead.

Why RL and not another fine-tune: for routing there were labels to copy. For a reply there is
no single right answer to imitate, but there are rules every reply must follow, and code can
check them (`reply_reward.py`: two sentences, short, no sign-off, no promises the responder
cannot keep, and ask for what the team needs). GRPO samples several drafts per ticket, scores
each with those checks, and moves the model toward the drafts that beat their group's average.

    rl_responder                the pipeline, on the agent's CPU pod:
      ├─ respond_with_model     the untouched model's drafts on held-out tickets      (GPU)   ┐
      ├─ respond_with_api       the API model's drafts, same tickets, same prompt     (CPU)   ├ at once
      ├─ train_responder        GRPO + LoRA, live reward curves in its report         (GPU)   ┘
      ├─ respond_with_model     the RL-trained model's drafts, same tickets           (GPU)
      └─ publish_responder      the weights as a model artifact, numbers on its card  (Union)

    flyte run rl_responder.py rl_responder                    # ~15 min on a T4, most of it GRPO
    flyte run rl_responder.py rl_responder --steps 40         # a quick look
    flyte run --local rl_responder.py rl_responder --steps 20 # Colab's T4, or a laptop (slow)

Then `python serve_responder.py --run <run name>` deploys it as an OpenAI-compatible app and
`support_agent.py --router oss --responder oss` runs the support agent with no API model at all.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import shutil
import tempfile
import time

import flyte
import flyte.report
from flyte.io import Dir

import factory  # noqa: F401  (module scope: the code bundle only carries modules loaded at submit time)
from config import LOCAL_DIR, PREFIX, agent_env, gpu_env, tools_env
from llm import DEFAULT_MODEL, cost_usd, short_name
from reply_reward import fingerprint, score, summarize, system_prompt
from rl_report import replies_html, pipeline_html, training_html
from tickets import load_split
from tools import registry

BASE_MODEL = os.environ.get("RESPONDER_BASE", "Qwen/Qwen2.5-0.5B-Instruct")
RESPONDER_ARTIFACT = (
    PREFIX + "responder"
)  # shared across the room, like the fine-tunes: same inputs, same weights
MAX_NEW_TOKENS = (
    96  # two sentences fit in ~50 tokens; a draft that hits this is too long anyway
)


def messages(ticket: str, queue: str) -> list[dict]:
    """The responder's request, the same one the support agent's ADK responder sends (see reply_reward.system_prompt)."""
    return [
        {"role": "system", "content": system_prompt(queue)},
        {"role": "user", "content": ticket},
    ]


def eval_tickets(n: int):
    """The held-out tickets every responder is scored on: the tail of the test split, as in the support agent."""
    return load_split("test")[-max(1, min(n, 126)) :]


def probe_tickets(n: int):
    """The held-out tickets training watches: the head of the test split, so they don't overlap `eval_tickets`."""
    return load_split("test")[: max(1, min(n, 60))]


def _label(model: str) -> str:
    return model.split("/")[-1]


# ── Generation, shared by training's probe and the reply tasks ────────────


def _load(path: str, dev: str, train: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from factory import half_dtype

    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Training keeps fp32 master weights (a T4 has no bf16); inference runs in half precision.
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.float32 if train else half_dtype(dev)
    )
    return tok, model if train else model.to(dev).eval()


def _device_label(dev: str) -> str:
    import torch

    if dev == "cuda":
        return torch.cuda.get_device_name(0)
    return {"mps": "the Mac's GPU", "cpu": "CPU"}.get(dev, dev)


def generate(
    model, tok, items: list[tuple[str, str]], batch: int = 16
) -> tuple[list[str], float]:
    """Greedy drafts for (ticket, queue) pairs; returns the drafts and milliseconds per draft."""
    import torch

    from factory import sync

    dev = str(next(model.parameters()).device).split(":")[0]
    out: list[str] = []
    t0 = time.perf_counter()
    for i in range(0, len(items), batch):
        chunk = items[i : i + batch]
        prompts = [
            tok.apply_chat_template(
                messages(t, q), tokenize=False, add_generation_prompt=True
            )
            for t, q in chunk
        ]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        out += [
            s.strip()
            for s in tok.batch_decode(
                g[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
            )
        ]
    sync(dev)
    return out, (time.perf_counter() - t0) * 1000 / max(1, len(items))


def scored_rows(tickets, drafts: list[str]) -> list[dict]:
    return [
        {
            "ticket_id": t.id,
            "ticket": t.text,
            "queue": t.label,
            "draft": d,
            "score": score(d, t.text, t.label),
        }
        for t, d in zip(tickets, drafts)
    ]


# ── GRPO ─────────────────────────────────────────────────────────────────────


@gpu_env.task(cache="auto", retries=1, report=True)
async def train_responder(
    base: str = BASE_MODEL,
    steps: int = 150,
    lr: float = 2e-5,
    num_generations: int = 8,
    tickets_per_step: int = 2,
    beta: float = 0.02,
    lora_r: int = 16,
    probe_every: int = 10,
    probe_n: int = 24,
    reward_version: str = "",
) -> Dir:
    """GRPO with a LoRA adapter on the training tickets; returns the merged weights.

    Each step: `tickets_per_step` tickets, `num_generations` drafts each at temperature 0.9,
    every draft scored by reply_reward.score, one update. Every `probe_every` steps the model
    drafts greedily for `probe_n` held-out tickets, and that curve is the one to trust.
    `reward_version` is the reward's fingerprint: it is only here so that changing the rules
    is a cache miss.
    """
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from factory import device, half_dtype

    dev = device()
    tok, model = _load(base, dev, train=True)
    train = load_split("train")[: steps * tickets_per_step]
    ds = Dataset.from_list(
        [
            {"prompt": messages(t.text, t.label), "queue": t.label, "ticket": t.text}
            for t in train
        ]
    )
    probe = probe_tickets(probe_n)

    st = {
        "base": base,
        "lora_r": lora_r,
        "num_generations": num_generations,
        "lr": lr,
        "beta": beta,
        "train_tickets": len(train),
        "device": _device_label(dev),
        "step": 0,
        "max_steps": steps,
        "seconds": 0.0,
        "probe_n": len(probe),
        "probe": [],
        "groups": [],
        "replies_scored": 0,
        "samples": [],
        "samples_step": 0,
    }
    t0 = time.perf_counter()
    loop = asyncio.get_running_loop()

    async def push(done: bool = False) -> None:
        st["seconds"] = time.perf_counter() - t0
        await flyte.report.replace.aio(training_html(st, done=done))
        await flyte.report.flush.aio()

    def draw(force: bool = False) -> None:
        """From the training thread: redraw the report on the task's event loop."""
        if force or st["step"] % 3 == 0:
            asyncio.run_coroutine_threadsafe(push(), loop)

    def reward(prompts, completions, queue, ticket, **kwargs) -> list[float]:
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        scored = [score(x, t, q) for x, t, q in zip(texts, ticket, queue)]
        st["replies_scored"] += len(scored)
        st["groups"].append(
            {
                "step": st["step"] + 1,
                "reward": sum(s["reward"] for s in scored) / len(scored),
                "words": sum(len(x.split()) for x in texts) / len(texts),
            }
        )
        st["samples"] = [
            {"ticket": t, "queue": q, "draft": x, "score": s}
            for x, t, q, s in zip(texts, ticket, queue, scored)
        ]
        st["samples_step"] = st["step"] + 1
        return [s["reward"] for s in scored]

    def run_probe(m) -> None:
        was = m.training
        m.eval()
        try:
            drafts, _ = generate(m, tok, [(t.text, t.label) for t in probe])
        finally:
            m.train(was)
        summary = summarize([score(d, t.text, t.label) for d, t in zip(drafts, probe)])
        st["probe"].append({"step": st["step"], **summary})
        print(
            f"[probe] step {st['step']}: {summary['passed']:.0%} pass every check, reward {summary['reward']:.2f}",
            flush=True,
        )

    class Live(TrainerCallback):
        def on_step_end(self, args, state, control, model=None, **kwargs):
            st["step"] = state.global_step
            if (
                probe_every > 0
                and model is not None
                and state.global_step % probe_every == 0
            ):
                run_probe(model)
                draw(force=True)
            else:
                draw()

    args = GRPOConfig(
        output_dir=os.path.join(tempfile.mkdtemp(prefix="grpo-"), "state"),
        max_steps=steps,
        per_device_train_batch_size=tickets_per_step * num_generations,
        num_generations=num_generations,
        max_completion_length=MAX_NEW_TOKENS,
        temperature=0.9,
        learning_rate=lr,
        beta=beta,
        logging_steps=1,
        save_strategy="no",
        report_to=[],
        fp16=(dev == "cuda"),
        bf16=(dev == "mps"),
        use_cpu=(dev == "cpu"),
        seed=7,
    )
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=2 * lora_r,
        lora_dropout=0.0,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[reward],
        args=args,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_config,
        callbacks=[Live()],
    )
    # The trainer runs in a thread so this task's event loop stays free to push the live report.
    await asyncio.to_thread(
        run_probe, trainer.model
    )  # step 0: a fresh LoRA is the base model
    await push()
    await asyncio.to_thread(trainer.train)
    st["step"] = trainer.state.global_step
    if not st["probe"] or st["probe"][-1]["step"] != st["step"]:
        await asyncio.to_thread(run_probe, trainer.model)
    st["seconds"] = time.perf_counter() - t0

    out = os.path.join(tempfile.mkdtemp(prefix="responder-"), "responder")
    merged = trainer.model.merge_and_unload()
    merged = merged.to(half_dtype(dev)) if dev in ("cuda", "mps") else merged
    merged.save_pretrained(out)
    tok.save_pretrained(out)
    first, last = st["probe"][0], st["probe"][-1]
    st["summary"] = (
        f"GRPO on {base}: {st['step']} steps, {st['replies_scored']:,} drafts scored, {st['seconds'] / 60:.1f} min on {st['device']}. "
        f"Held-out drafts passing every check: {first['passed']:.0%} -> {last['passed']:.0%}; mean reward {first['reward']:.2f} -> {last['reward']:.2f}."
    )
    with open(os.path.join(out, "rl.json"), "w") as f:
        json.dump(
            {
                k: st[k]
                for k in (
                    "base",
                    "lora_r",
                    "num_generations",
                    "lr",
                    "beta",
                    "train_tickets",
                    "device",
                    "step",
                    "seconds",
                    "probe",
                    "replies_scored",
                    "summary",
                )
            },
            f,
        )
    await push(done=True)
    print(st["summary"], flush=True)
    shutil.rmtree(os.path.dirname(args.output_dir), ignore_errors=True)
    return await _save(out)


async def _save(local: str) -> Dir:
    ctx = flyte.ctx()
    if ctx is None or ctx.mode == "local":
        # Off-platform the weights live under .factory/ next to the code: the local cache hands
        # this path back on later runs, so it has to outlive the temp dir.
        root = os.path.join(LOCAL_DIR, RESPONDER_ARTIFACT, "trained")
        os.makedirs(root, exist_ok=True)
        dest = os.path.join(tempfile.mkdtemp(dir=root), "responder")
        shutil.copytree(local, dest)
        return await Dir.from_local(dest, remote_destination=dest)
    return await Dir.from_local(local)


# ── Replies: one model over the held-out tickets ────────────────────────────


@gpu_env.task(retries=1, report=True)
async def respond_with_model(
    model: str = BASE_MODEL, weights: Dir | None = None, n: int = 48, label: str = ""
) -> str:
    """Greedy drafts from an open model (a Hugging Face id, or trained `weights`) for n held-out tickets, scored."""
    from factory import device

    dev = device()
    path = await weights.download() if weights is not None else model
    label = label or _label(model)
    tok, m = _load(path, dev)
    tickets = eval_tickets(n)
    drafts, ms = generate(m, tok, [(t.text, t.label) for t in tickets])
    rows = scored_rows(tickets, drafts)
    summary = summarize([r["score"] for r in rows])
    await flyte.report.replace.aio(
        replies_html(
            label,
            rows,
            summary,
            [(f"{ms:.0f} ms", f"per draft on {dev}, batches of 16")],
        )
    )
    await flyte.report.flush.aio()
    return json.dumps(
        {"label": label, "rows": rows, "summary": summary, "ms_per_reply": ms}
    )


def _litellm_name(spec: str) -> str:
    provider, _, rest = spec.partition(":")
    if provider not in ("anthropic", "openai", "gemini"):
        raise ValueError(
            f"respond_with_api takes an API model (anthropic:, openai:, gemini:), not {spec!r}"
        )
    return f"{provider}/{rest}"


@flyte.trace
async def api_reply(spec: str, ticket: str, queue: str) -> dict:
    """One API call, one draft. Traced: a retried run replays it instead of paying again."""
    import litellm

    t0 = time.perf_counter()
    # Room for a thinking model: Gemini 3.x spends ~600 tokens thinking before a two-sentence
    # reply, so a 200 cap cut its drafts off mid-word (0% passing). The reply's own length is
    # held by the prompt and the ≤ 45 words check, not by this cap.
    r = await litellm.acompletion(
        model=_litellm_name(spec), messages=messages(ticket, queue), max_tokens=2048
    )
    u = r.usage
    return {
        "draft": (r.choices[0].message.content or "").strip(),
        "in": u.prompt_tokens,
        "out": u.completion_tokens,
        "ms": (time.perf_counter() - t0) * 1000,
    }


@agent_env.task(retries=1, report=True)
async def respond_with_api(model: str | None = None, n: int = 48) -> str:
    """The API model's drafts for the same held-out tickets, same prompt, scored the same way."""
    spec = model or DEFAULT_MODEL
    tickets = eval_tickets(n)
    sem = asyncio.Semaphore(8)

    async def one(t):
        async with sem:
            return await api_reply(spec, t.text, t.label)

    with flyte.group(f"drafts · {short_name(spec)}"):
        outs = await asyncio.gather(*(one(t) for t in tickets))
    rows = scored_rows(tickets, [o["draft"] for o in outs])
    summary = summarize([r["score"] for r in rows])
    spent = cost_usd(spec, sum(o["in"] for o in outs), sum(o["out"] for o in outs))
    per_1k = None if spent is None else spent / len(outs) * 1000
    ms = sorted(o["ms"] for o in outs)[len(outs) // 2]
    extra = [(f"{ms:.0f} ms", "p50 per draft (API round trip)")] + (
        [(f"${per_1k:.2f}", "per 1,000 drafts")] if per_1k is not None else []
    )
    await flyte.report.replace.aio(replies_html(short_name(spec), rows, summary, extra))
    await flyte.report.flush.aio()
    return json.dumps(
        {
            "label": short_name(spec),
            "rows": rows,
            "summary": summary,
            "ms_per_reply": ms,
            "cost_per_1000": per_1k,
        }
    )


# ── Publish ──────────────────────────────────────────────────────────────────


@tools_env.task(produces_artifacts=True)
async def publish_responder(weights: Dir, results: str) -> tuple[Dir, str]:
    """Register the trained responder as a version of the `adk-responder` model artifact, its scoreboard on the card.

    `results` is JSON with `base`, `n`, `summaries` ({responder: {passed, reward}}) and `rl_label`, the
    summary that is this model's. Returns the weights as the artifact and its version.
    """
    from flyte import artifacts

    r = json.loads(results)
    s = r["summaries"]
    version = f"v{int(time.time())}"
    lines = "\n".join(
        f"| {k} | {v['passed']:.0%} | {v['reward']:.2f} |" for k, v in s.items()
    )
    card = await artifacts.Card.create_from.aio(
        content=(
            f"# {RESPONDER_ARTIFACT} {version}\n\nGRPO-trained responder for the support agent, from `{r['base']}`.\n\n"
            f"Held-out tickets ({r['n']}), drafts passing every playbook check:\n\n| responder | every check | mean reward |\n|---|---|---|\n{lines}\n\n"
            f"Reward: `reply_reward.py` (fingerprint {fingerprint()}).\n"
        ),
        format="md",
        card_type="model",
    )
    rl = s[r["rl_label"]]
    meta = artifacts.Metadata.create_model_metadata(
        name=RESPONDER_ARTIFACT,
        version=version,
        description=f"Support responder, GRPO-trained from {r['base']}",
        framework="transformers",
        architecture=r["base"],
        task="text-generation",
        serial_format="safetensors",
        card=card,
        attrs={
            "base_model": r["base"],
            "passed": f"{rl['passed']:.4f}",
            "reward": f"{rl['reward']:.4f}",
            "reward_version": fingerprint(),
        },
    )
    return artifacts.new(weights, meta), version


def local_responder() -> str | None:
    """The responder a local run trained last, for `support_agent --responder oss` off-platform."""
    p = os.path.join(LOCAL_DIR, RESPONDER_ARTIFACT, "current.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)["path"]


# ── The pipeline ─────────────────────────────────────────────────────────────


@agent_env.task(report=True)
async def rl_responder(
    steps: int = 150,
    n: int = 48,
    api_model: str | None = None,
    base: str = BASE_MODEL,
    lr: float = 2e-5,
    num_generations: int = 8,
    beta: float = 0.02,
    lora_r: int = 16,
) -> Dir:
    """Step 8: baselines and GRPO at once, then the trained responder on the same tickets, then publish. Returns the weights."""
    stages = ["Baselines + GRPO", "Evaluate the RL responder", "Publish"]
    api_spec = api_model or DEFAULT_MODEL
    api_label = short_name(api_spec)
    base_label = f"{_label(base)} (base)"
    rl_label = f"{_label(base)} + RL"

    async def show(now: int, note: str, results: dict | None = None):
        await flyte.report.replace.aio(pipeline_html(stages, now, note, results))
        await flyte.report.flush.aio()

    await show(
        0,
        f"Three things at once: <b>{_label(base)}</b> drafts the held-out tickets untouched (a GPU), <b>{api_label}</b> drafts the same tickets "
        f"(an API), and <b>train_responder</b> runs {steps} GRPO steps (another GPU). Open train_responder for the live reward curves.",
    )
    named = lambda task, name: dataclasses.replace(task, short_name=name)
    training = asyncio.create_task(
        named(train_responder, f"train_responder · GRPO · {steps} steps")(
            base, steps, lr, num_generations, 2, beta, lora_r, 10, 24, fingerprint()
        )
    )
    base_json, api_json = await asyncio.gather(
        named(respond_with_model, f"drafts · {base_label}")(base, None, n, base_label),
        named(respond_with_api, f"drafts · {api_label}")(api_spec, n),
    )
    b, a = json.loads(base_json), json.loads(api_json)
    await show(
        0,
        f"Baselines in: {base_label} passes every check on <b>{b['summary']['passed']:.0%}</b> of drafts, {api_label} on "
        f"<b>{a['summary']['passed']:.0%}</b>. GRPO is still training: open <b>train_responder</b> to watch the held-out curve climb.",
    )
    weights = await training

    await show(
        1,
        "Trained. Now the RL responder writes for the same held-out tickets, greedy, same prompt.",
    )
    rl = json.loads(
        await named(respond_with_model, f"drafts · {rl_label}")(
            base, weights, n, rl_label
        )
    )

    train_info = {}
    try:
        local = await weights.download()
        with open(os.path.join(local, "rl.json")) as f:
            train_info = json.load(f)
    except Exception as e:  # noqa: BLE001
        print(f"no training metrics: {e}")
    side = []
    for i, row in enumerate(rl["rows"]):
        if len(side) >= 8:
            break
        if not b["rows"][i]["score"][
            "passed"
        ]:  # the tickets where the base model fell short are the interesting ones
            side.append(
                {
                    "ticket": row["ticket"],
                    "queue": row["queue"],
                    "drafts": [b["rows"][i], row, a["rows"][i]],
                }
            )
    results = {
        "base": base,
        "n": n,
        "summaries": {
            base_label: b["summary"],
            rl_label: rl["summary"],
            api_label: a["summary"],
        },
        "api_cost_per_1000": a.get("cost_per_1000"),
        "latency": {
            base_label: b["ms_per_reply"],
            rl_label: rl["ms_per_reply"],
            api_label: a["ms_per_reply"],
        },
        "train": train_info,
        "side_by_side": side,
    }

    ctx = flyte.ctx()
    published = ""
    if ctx is None or ctx.mode == "local":
        os.makedirs(os.path.join(LOCAL_DIR, RESPONDER_ARTIFACT), exist_ok=True)
        with open(os.path.join(LOCAL_DIR, RESPONDER_ARTIFACT, "current.json"), "w") as f:
            json.dump(
                {
                    "path": weights.path,
                    "results": {
                        k: v for k, v in results.items() if k != "side_by_side"
                    },
                },
                f,
                indent=2,
            )
        published = (
            f"Saved for the support agent's <code>--responder oss</code>: {weights.path}"
        )
    elif await registry() == "artifacts":
        await show(2, "Publishing the weights as a model artifact…", results)
        weights, _ = await publish_responder(
            weights,
            json.dumps(
                {
                    **{k: v for k, v in results.items() if k != "side_by_side"},
                    "rl_label": rl_label,
                }
            ),
        )
        published = f"Published as the model artifact <b>{RESPONDER_ARTIFACT}</b>, with this scoreboard on its card."
    run = (
        ctx.action.run_name
        if ctx is not None and getattr(ctx, "action", None)
        else "<this run>"
    )
    deploy = f"Next: <code>python serve_responder.py --run {run}</code> deploys it, then <code>support_agent.py --router oss --responder oss</code>."
    await show(3, f"{published} {deploy}", results)
    print(
        json.dumps({k: v for k, v in results.items() if k != "side_by_side"}, indent=2)
    )
    return weights


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(rl_responder)
    print(run.url)
