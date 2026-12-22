"""The responder's tools, for the ML engineer agent when the request covers both of the support agent's API calls.

Step 8 runs the responder work as a fixed pipeline. Here the same work is four tools, and the
engineer decides the order, what runs in parallel with the router work, and whether a second
RL run is worth it:

    eval_responder       score a responder on held-out tickets against the playbook: "base", "api", or a trained one
    rl_train_responder   GRPO the open model against the playbook (the reward); returns a model reference
    promote_responder    publish it as the `adk-responder` artifact and deploy the responder app
    test_responder       reply to held-out tickets through the LIVE app, the way the support agent does

Each tool is a Flyte task on the factory's tools environment; the GPU work underneath is
the same `train_responder` and `respond_with_model` tasks step 8 uses (`rl_responder.py`), so a
GRPO run with the same inputs is a cache hit whichever of the two started it.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

import flyte
import flyte.storage
from flyte.io import Dir, File
from flyteplugins.agents.google import tool

from config import LOCAL_DIR, tools_env
from llm import DEFAULT_MODEL
from reply_reward import CHECK_LABELS, CHECKS, fingerprint, score, summarize
from rl_responder import (
    BASE_MODEL,
    RESPONDER_ARTIFACT,
    respond_with_api,
    respond_with_model,
    eval_tickets,
    local_responder,
    messages,
    publish_responder,
    train_responder,
)
from serve_responder import RESPONDER_APP, make_app_env
from tools import _deploy, _is_local, reach, registry


def _checks_line(summary: dict) -> str:
    return ", ".join(f"{CHECK_LABELS[c]} {summary['checks'][c]:.0%}" for c in CHECKS)


async def _weights(model: str) -> Dir:
    """A reference rl_train_responder returned: a local directory or a storage path.

    Checked before use: the reference is a long path the agent copies by hand, and one wrong
    character used to reach the app, which then crash-looped for minutes on a missing mount.
    """
    model = model.strip().removeprefix("new responder reference:").strip()
    if os.path.isdir(model):
        return Dir(path=model)
    try:
        found = await flyte.storage.exists(model.rstrip("/") + "/rl.json")
    except Exception:  # storage unreachable from here: let the caller try the path itself
        found = True
    if not found:
        raise ValueError(
            f"no trained responder at {model!r}: copy the reference exactly as rl_train_responder returned it"
        )
    return Dir.from_existing_remote(model)


@tool
@tools_env.task(retries=1)
async def eval_responder(model: str = "base", n: int = 48) -> str:
    """Score a responder on n held-out tickets against the support team's playbook: seven code checks (two sentences, at most 45 words, no sign-off, no promises it cannot keep, asks for what the queue's team needs, talks to the customer, names something from the ticket). `model` is "base" (the untouched open model, Qwen2.5-0.5B-Instruct, on a GPU), "api" (the API model the support agent drafts with today, for comparison), or a reference rl_train_responder returned. Returns the share of drafts passing every check, the pass rate per check, the latency per draft and, for the API model, the cost."""
    if model == "api":
        r = json.loads(await respond_with_api(DEFAULT_MODEL, n))
        cost = r.get("cost_per_1000")
        extra = f"; {r['ms_per_reply']:.0f} ms per draft (API round trip)" + (
            f"; ${cost:.2f} per 1,000 drafts" if cost is not None else ""
        )
    elif model in ("base", BASE_MODEL):
        r = json.loads(await respond_with_model(BASE_MODEL, None, n, "base"))
        extra = (
            f"; {r['ms_per_reply']:.0f} ms per draft on the GPU, batched; self-hosted"
        )
    else:
        r = json.loads(
            await respond_with_model(BASE_MODEL, await _weights(model), n, "RL-trained")
        )
        extra = (
            f"; {r['ms_per_reply']:.0f} ms per draft on the GPU, batched; self-hosted"
        )
    s = r["summary"]
    fails = [x for x in r["rows"] if not x["score"]["passed"]][:2]
    text = (
        f"{r['label']} responder: {s['passed']:.1%} of {s['n']} drafts pass every check (mean reward {s['reward']:.2f}){extra}.\n"
        f"per check: {_checks_line(s)}"
    )
    if fails:
        text += "\nexample failures: " + json.dumps(
            [
                {
                    "queue": x["queue"],
                    "draft": x["draft"][:160],
                    "failed": [c for c, ok in x["score"]["checks"].items() if not ok],
                }
                for x in fails
            ]
        )
    return text


@tool
@tools_env.task(retries=1)
async def rl_train_responder(steps: int = 150, lr: float = 2e-5) -> str:
    """RL-train the responder with GRPO on a GPU: the open model writes eight drafts per training ticket, the playbook checks score each one (that is the reward; there are no labels for replies), and the model moves toward the drafts that beat their group. About 12 minutes on a T4 for 150 steps; the held-out pass rate is usually still rising at 150, so more steps can help. Returns the pass rate on held-out tickets before and after, and a model reference to pass to eval_responder and promote_responder."""
    weights = await train_responder(
        BASE_MODEL, steps, lr, 8, 2, 0.02, 16, 10, 24, fingerprint()
    )
    try:
        if _is_local():
            with open(os.path.join(weights.path, "rl.json")) as f:  # noqa: ASYNC230
                info = json.load(f)
        else:
            local = await File.from_existing_remote(
                weights.path.rstrip("/") + "/rl.json"
            ).download()
            with open(local) as f:  # noqa: ASYNC230
                info = json.load(f)
        first, last = info["probe"][0], info["probe"][-1]
        curve = ", ".join(
            f"step {p['step']}: {p['passed']:.0%}"
            for p in info["probe"][:: max(1, len(info["probe"]) // 5)]
        )
        head = (
            f"GRPO {info['step']} steps in {info['seconds'] / 60:.1f} min on {info['device']}: held-out probe ({first['n']} tickets) "
            f"{first['passed']:.0%} -> {last['passed']:.0%} passing every check ({curve})."
        )
    except Exception as e:  # noqa: BLE001
        head = f"GRPO finished ({e.__class__.__name__} reading its metrics)."
    return (
        head
        + f" Measure it with eval_responder on the full set before promoting.\nnew responder reference: {weights.path}"
    )


async def _wait_healthy(endpoint: str, timeout_s: int = 900) -> None:
    import httpx

    deadline, last = time.time() + timeout_s, ""
    while time.time() < deadline:
        try:
            r = httpx.get(endpoint + "/health", timeout=30)
            if r.status_code == 200 and r.json().get("status") == "ok":
                return
            last = f"{r.status_code} {r.text[:80]}"
        except Exception as e:  # noqa: BLE001
            last = str(e)[:80]
        await asyncio.sleep(10)
    raise RuntimeError(
        f"app {RESPONDER_APP} did not answer within {timeout_s}s (last: {last})"
    )


@tool
@tools_env.task
async def promote_responder(model: str, passed: float, reason: str) -> str:
    """Put a trained responder in production: publish it as a new version of the responder model artifact (its measured numbers on the card) and deploy the responder app the support agent drafts with. `model` is the reference rl_train_responder returned; `passed` is the share of drafts passing every check that eval_responder measured for it, as a fraction. Call test_responder afterwards."""
    passed = passed / 100 if passed > 1 else passed
    weights = await _weights(model)
    if _is_local():
        os.makedirs(os.path.join(LOCAL_DIR, RESPONDER_ARTIFACT), exist_ok=True)
        with open(os.path.join(LOCAL_DIR, RESPONDER_ARTIFACT, "current.json"), "w") as f:  # noqa: ASYNC230
            json.dump(
                {"path": weights.path, "passed": passed, "reason": reason}, f, indent=2
            )
        return f'Promoted locally: the support agent\'s responder="oss" now loads {weights.path} in-process (no app off-platform). Run test_responder.'
    if await registry() == "artifacts":
        results = {
            "base": BASE_MODEL,
            "n": 48,
            "rl_label": "RL-trained",
            "summaries": {"RL-trained": {"passed": passed, "reward": passed}},
        }
        _, version = await publish_responder(weights, json.dumps(results))
        mount = flyte.app.ArtifactValue(
            name=RESPONDER_ARTIFACT, type="directory", version=version
        )
        what = f"published {RESPONDER_ARTIFACT}@{version}"
    else:
        mount, version, what = (
            weights,
            "",
            "no artifact registry here: the app mounts the output directory",
        )
    app_env = make_app_env("", os.environ.get("ACCELERATOR", "T4"), weights=mount)
    url = await _deploy(
        app_env,
        version,
        app_name=RESPONDER_APP,
        path="/health",
        ready=lambda info: info.get("status") == "ok",
    )
    return f"{what}; deployed the {RESPONDER_APP} app: {url}. Run test_responder to check it before you finish."


@tool
@tools_env.task
async def test_responder(n: int = 12) -> str:
    """Send n held-out tickets to the LIVE responder app, with the same prompt the support agent sends, and score the replies against the playbook. Call this after promote_responder."""
    tickets = eval_tickets(max(1, min(n, 48)))
    if _is_local():
        from rl_responder import _load, generate

        path = local_responder()
        if not path:
            return "FAIL: nothing promoted; call promote_responder first."
        from factory import device

        tok, m = _load(path, device())
        drafts, ms = generate(m, tok, [(t.text, t.label) for t in tickets])
        where = f"in-process from {path}"
    else:
        import httpx
        from flyte.remote import App

        await flyte.init_in_cluster.aio()
        endpoint = reach(App.get(RESPONDER_APP).endpoint)
        await _wait_healthy(endpoint)
        drafts, lat = [], []
        async with httpx.AsyncClient(timeout=120) as client:
            for t in tickets:
                t0 = time.perf_counter()
                r = await client.post(
                    endpoint + "/v1/chat/completions",
                    json={
                        "model": "responder",
                        "messages": messages(t.text, t.label),
                        "max_tokens": 96,
                        "temperature": 0,
                    },
                )
                r.raise_for_status()
                drafts.append(
                    (r.json()["choices"][0]["message"]["content"] or "").strip()
                )
                lat.append((time.perf_counter() - t0) * 1000)
        ms = sorted(lat)[len(lat) // 2]
        where = f"live app {RESPONDER_APP} at {endpoint}"
    s = summarize([score(d, t.text, t.label) for d, t in zip(drafts, tickets)])
    verdict = "PASS" if s["passed"] >= 0.6 else "FAIL"
    return f"{verdict} (smoke test: at least 60% of a small sample; the bar is judged on eval_responder's numbers): {where}: {s['passed']:.0%} of {s['n']} replies pass every check, {ms:.0f} ms per reply (p50). per check: {_checks_line(s)}. Example: {drafts[0][:200]!r}"


RESPONDER_TOOLS = [eval_responder, rl_train_responder, promote_responder, test_responder]
