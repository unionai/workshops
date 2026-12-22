"""The support agent: the thing in production that the factory builds a router for.

A deliberately small Google ADK agent. A ticket comes in, the router picks a queue, and the
queue's own responder (the same model, prompted as that team) writes a two-line reply
for the team to send. It is a stand-in for whatever customer-facing agent you actually run;
the point is that its first step, routing, is a classification problem that today costs an
API call per ticket and is the first thing to move to a self-hosted open-source model.

    SequentialAgent: router ──► responder        (they share the ticket's session state)

Two routers, one flag:

    --router llm   the API model classifies the ticket (today's production)
    --router oss   the ticket-router app the factory deployed (tomorrow's)

and two responders, one flag (step 8):

    --responder llm  the API model writes the reply
    --responder oss  the RL-trained responder app (rl_responder.py, then serve_responder.py)

Run it over a batch of held-out tickets and the report shows routing accuracy, p50
latency, tokens and cost per 1,000 tickets, and the distribution of queues, so "before" and
"after" sit next to each other. Run it over dataset v2 and the same report shows drift: the
GDPR tickets pile up in `other`, at low confidence.

    flyte run --local support_agent.py agent_handle_tickets --n 10 --router llm
    flyte run support_agent.py agent_handle_tickets --router oss
    flyte run support_agent.py agent_handle_tickets --router oss --dataset v2      # drift, visible
    flyte run support_agent.py agent_handle_tickets --router oss --responder oss   # no API model at all

Every model turn and app call is a traced step, so a batch that dies halfway replays what it
already did, and the run graph shows each ticket's text going in and the queue coming out.
"""

from __future__ import annotations

import asyncio
import json
import time

import flyte
import flyte.report
from pydantic import BaseModel, Field

from config import agent_env, tagged
from llm import DEFAULT_MODEL, adk_model, cost_usd
from reply_reward import responder_instruction, score
from report import support_html
from tickets import DATASET_VERSIONS, load_split, parse_label
from tools import (  # module scope: the code bundle only carries modules loaded at submit time
    _wait_for_app,
    reach,
)

RESPONDER_APP = tagged("responder")  # serve_responder.py deploys it


class Route(BaseModel):
    queue: str = Field(description="Exactly one of the allowed queue names.")


class _Tokens:
    """Tokens across every model call in the batch, from ADK's after-model callback."""

    def __init__(self) -> None:
        self.tokens_in = self.tokens_out = 0

    def after_model(self, callback_context, llm_response):
        um = llm_response.usage_metadata
        if um is not None:
            self.tokens_in += um.prompt_token_count or 0
            self.tokens_out += um.candidates_token_count or 0


def build_support_agent(llm, router: str, endpoint, labels: list[str], tokens: _Tokens, responder_llm=None, reply_tokens: _Tokens | None = None):
    """The ADK agent tree: a SequentialAgent of a router and a responder, sharing session state.

    The router writes `queue` (and, from the app, `confidence`) into the session's state; the
    responder's instruction is built from that state. With `router="llm"` the router is an
    `LlmAgent` with a typed output; with `router="oss"` it is a small custom agent that calls
    the ticket-router app. The responder is `responder_llm` when given (step 8's RL-trained model),
    else the same API model.

    Every model turn goes through `durable_model` (a `flyte.trace` step), and the app call is
    a `flyte.trace` step of its own, so a batch that dies halfway replays what it already did,
    and the run graph shows each ticket going in and the queue or reply coming out.
    """
    from flyteplugins.agents.google import durable_model
    from google.adk.agents import BaseAgent, LlmAgent, SequentialAgent
    from google.adk.events import Event, EventActions

    model = durable_model(llm)

    @flyte.trace
    async def route_with_app(ticket_id: str, text: str) -> dict:
        if not isinstance(endpoint, str):  # a local run: the promoted model, in-process
            return await asyncio.to_thread(endpoint.classify, text)
        import httpx

        async with httpx.AsyncClient(timeout=120) as client:
            r = await client.post(endpoint + "/classify", json={"text": text})
            r.raise_for_status()
            return r.json()

    class AppRouter(BaseAgent):
        """Routing by HTTP call to the model the factory deployed. An ADK agent with no model."""

        async def _run_async_impl(self, ctx):
            state = ctx.session.state
            t0 = time.perf_counter()
            body = await route_with_app(state["ticket_id"], state["text"])
            queue = body["label"] if body["label"] in labels else "other"
            delta = {
                "queue": queue,
                "confidence": body.get("confidence"),
                "route_ms": body.get("latency_ms", (time.perf_counter() - t0) * 1000),
            }
            yield Event(
                author=self.name,
                invocation_id=ctx.invocation_id,
                actions=EventActions(state_delta=delta),
            )

    def started(callback_context):
        callback_context.state["route_started"] = time.perf_counter()

    def routed(callback_context):
        state = callback_context.state
        raw = (state.get("route") or {}).get("queue", "")
        state["queue"] = parse_label(raw, labels)
        state["route_ms"] = (time.perf_counter() - state["route_started"]) * 1000

    if router == "oss":
        route = AppRouter(name="router")
    else:
        route = LlmAgent(
            name="router",
            model=model,
            instruction=system_prompt_for(labels),
            output_schema=Route,
            output_key="route",
            include_contents="default",
            before_agent_callback=started,
            after_agent_callback=routed,
            after_model_callback=tokens.after_model,
        )

    def responder_instruction_for(ctx) -> str:
        # The queue's playbook (reply_reward.py): the same prompt step 8 trains and scores against.
        return responder_instruction(ctx.state.get("queue", "other"))

    respond = LlmAgent(
        name="responder",
        model=durable_model(responder_llm) if responder_llm is not None else model,
        instruction=responder_instruction_for,  # built from the session state the router wrote
        output_key="reply",
        after_model_callback=(reply_tokens or tokens).after_model,
    )
    return SequentialAgent(name="support_agent", sub_agents=[route, respond])


def system_prompt_for(labels: list[str]) -> str:
    return (
        "You are a support ticket router. Classify the ticket into exactly one queue from this list: "
        + ", ".join(labels)
        + ". Reply with the queue name only."
    )


async def _responder_model():
    """Step 8's responder as an ADK model: the responder app on a platform, the trained weights in-process off it."""
    ctx = flyte.ctx()
    if ctx is None or ctx.mode == "local":
        from llm import transformers_llm
        from rl_responder import local_responder

        path = local_responder()
        if not path:
            raise ValueError("--responder oss needs a trained responder in this local registry: run step 8 (rl_responder.py) first")
        return transformers_llm(path, "responder")

    import httpx
    from flyte.remote import App
    from google.adk.models.lite_llm import LiteLlm

    await flyte.init_in_cluster.aio()
    try:
        endpoint = reach(App.get(RESPONDER_APP).endpoint)
    except Exception as e:  # noqa: BLE001
        raise ValueError(
            f"--responder oss needs the {RESPONDER_APP} app: python serve_responder.py --run <rl_responder run name>"
        ) from e
    # It scales to zero, so the first request may wait for a pod and the model load.
    deadline, last = time.time() + 900, ""
    while time.time() < deadline:
        try:
            r = httpx.get(endpoint + "/health", timeout=30)
            if r.status_code == 200 and r.json().get("status") == "ok":
                break
            last = f"{r.status_code} {r.text[:80]}"
        except Exception as e:  # noqa: BLE001
            last = str(e)[:80]
        await asyncio.sleep(10)
    else:
        raise RuntimeError(f"app {RESPONDER_APP} did not answer within 15 min (last: {last})")
    return LiteLlm(model="openai/responder", api_base=endpoint + "/v1", api_key="not-needed", temperature=0, max_tokens=96)


async def _endpoint() -> str:
    """The app's endpoint, once it answers: a promotion may have just redeployed it."""
    await flyte.init_in_cluster.aio()
    return await _wait_for_app()


@agent_env.task(report=True, retries=2)
async def agent_handle_tickets(
    n: int = 30,
    router: str = "llm",
    dataset: str = "v1",
    labels_from: str = "v1",
    model: str | None = None,
    concurrency: int = 4,
    responder: str = "llm",
) -> dict:
    """Run the support agent over n held-out tickets and report how the routing went.

    `dataset` is where the tickets come from; `labels_from` is the queue list the router
    knows about (production's, which is why v2 tickets on a v1 router show drift).
    `responder` is who writes the replies: the API model (`llm`) or step 8's RL-trained
    responder app (`oss`). Every reply is scored against the queue's playbook either way.
    """
    if router not in ("llm", "oss"):
        raise ValueError("router must be 'llm' or 'oss'")
    if responder not in ("llm", "oss"):
        raise ValueError("responder must be 'llm' or 'oss'")
    if dataset not in DATASET_VERSIONS or labels_from not in DATASET_VERSIONS:
        raise ValueError(f"datasets: {', '.join(DATASET_VERSIONS)}")
    labels = DATASET_VERSIONS[labels_from]
    endpoint = None
    if router == "oss":
        ctx = flyte.ctx()
        if ctx is None or ctx.mode == "local":
            # No app off-platform: load whatever the last local promote made current.
            from router_app import Router
            from tools import local_current

            current = local_current()
            if not current:
                raise ValueError(
                    "--router oss needs a promoted router. Nothing has been promoted in this local registry yet: "
                    "run step 1 with --fine_tune_too or step 2 first (on a cluster, the deployed ticket-router app is used instead)."
                )
            endpoint = Router(current["path"])
        else:
            endpoint = await _endpoint()
    from google.adk.runners import Runner
    from google.adk.sessions.in_memory_session_service import InMemorySessionService
    from google.genai import types

    tokens = _Tokens()  # API tokens: what the bill is made of
    responder_llm, reply_tokens = (await _responder_model(), _Tokens()) if responder == "oss" else (None, None)
    agent = build_support_agent(adk_model(model), router, endpoint, labels, tokens, responder_llm, reply_tokens)
    sessions = InMemorySessionService()
    runner = Runner(agent=agent, app_name="support", session_service=sessions)

    tickets = load_split("test", dataset)[-max(1, min(n, 126)) :]
    sem = asyncio.Semaphore(concurrency)

    async def one(t) -> dict:
        async with sem:
            # One session per ticket: the router and the responder share its state.
            session = await sessions.create_session(
                app_name="support",
                user_id="support",
                session_id=t.id,
                state={"ticket_id": t.id, "text": t.text},
            )
            message = types.Content(
                role="user", parts=[types.Part.from_text(text=t.text)]
            )
            # One group per ticket in the run graph: its route and respond steps sit together
            # under the ticket, instead of sixty steps in one flat list.
            with flyte.group(f"ticket {t.id}"):
                async for _ in runner.run_async(
                    user_id="support", session_id=session.id, new_message=message
                ):
                    pass
            state = (
                await sessions.get_session(
                    app_name="support", user_id="support", session_id=session.id
                )
            ).state
            return {
                "ticket_id": t.id,
                "text": t.text,
                "expected": t.label,
                "queue": state.get("queue", "other"),
                "confidence": state.get("confidence"),
                "route_ms": round(state.get("route_ms", 0.0), 1),
                "reply": state.get("reply", ""),
                "reply_ok": score(state.get("reply", ""), t.text, state.get("queue", "other"))["passed"],
            }

    started = time.perf_counter()
    rows = await asyncio.gather(*(one(t) for t in tickets))
    seconds = time.perf_counter() - started

    correct = sum(r["queue"] == r["expected"] for r in rows)
    tokens_in, tokens_out = tokens.tokens_in, tokens.tokens_out
    spent = cost_usd(model, tokens_in, tokens_out)
    lat = sorted(r["route_ms"] for r in rows)[len(rows) // 2]
    dist = {q: sum(r["queue"] == q for r in rows) for q in labels}
    unknown_expected = sum(r["expected"] not in labels for r in rows)
    # What production can watch without labels (the app returns a softmax confidence for the
    # encoder), next to what only labels reveal. The point of reporting both: a classifier
    # is often confidently wrong on a kind of ticket it was never trained on.
    confs = [r["confidence"] for r in rows if r.get("confidence") is not None]
    wrong = [r for r in rows if r["queue"] != r["expected"]]
    mean_conf = round(sum(confs) / len(confs), 4) if confs else None
    low_conf_share = (
        round(sum(c < 0.9 for c in confs) / len(confs), 4) if confs else None
    )
    confidently_wrong = (
        sum((r.get("confidence") or 0) >= 0.9 for r in wrong) if confs else None
    )
    stats = {
        "router": router,
        "responder": responder,
        "model": model or DEFAULT_MODEL,
        "responder_model": "responder (RL-trained, self-hosted)" if responder == "oss" else (model or DEFAULT_MODEL),
        "replies_passing_playbook": round(sum(r["reply_ok"] for r in rows) / len(rows), 4),
        "dataset": dataset,
        "labels_from": labels_from,
        "n": len(rows),
        "routing_accuracy": round(correct / len(rows), 4),
        "route_p50_ms": round(lat, 1),
        "tokens": tokens_in + tokens_out,
        "cost_usd": None if spent is None else round(spent, 4),
        "cost_per_1000_tickets_usd": None
        if spent is None
        else round(spent / len(rows) * 1000, 2),
        "seconds": round(seconds, 1),
        "queue_distribution": dist,
        "tickets_with_unknown_queue": unknown_expected,
        "mean_confidence": mean_conf,
        "low_confidence_share": low_conf_share,  # routes under 90% confidence
        "misroutes": len(wrong),
        "confidently_wrong": confidently_wrong,  # misroutes the router made at 90%+ confidence
    }
    await flyte.report.replace.aio(support_html(rows, stats))
    await flyte.report.flush.aio()
    print(json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(agent_handle_tickets, n=30, router="llm")
    print(run.url)
