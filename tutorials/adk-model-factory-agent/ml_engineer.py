"""Step 2: the ML engineer agent, on Flyte.

A Google ADK agent (see engineer.py) drives the work: the model reads the request, lists the
candidates, evaluates what it needs to, fine-tunes if that is what it takes, promotes one
model, and returns a typed decision. Flyte makes it durable: the task retries, every model
turn is recorded so a retry replays it, and every tool call is a child action with its own
container, retries and cache. Evals and fine-tunes run on T4s, in parallel when the
model asks for several at once.

Needs the key for AGENT_MODEL's provider (locally in .env; on the cluster as a secret).

    flyte run --local ml_engineer.py ml_engineer_agent --candidates_to_screen 2 --max_fine_tunes 1
    flyte run ml_engineer.py ml_engineer_agent
    flyte run ml_engineer.py ml_engineer_agent --min_accuracy 0.9 --max_latency_ms 120 --budget 6
    flyte run ml_engineer.py ml_engineer_agent --approval      # pause before the deploy for a person to look at the evals
    flyte run ml_engineer.py ml_engineer_router_and_responder   # step 9: replace the router AND the responder
    flyte run ml_engineer.py ml_engineer_agent --oom_demo      # evals start too small: the agent asks for more memory
    flyte run ml_engineer.py ml_engineer_agent --bug_demo      # fails at the end on a real bug: fix it, then flyte fork

The task report shows the agent's timeline (model turns and tool calls) on one tab and
the decision, checked against the request, on another. On the cluster, `promote` also
publishes the winner as the `adk-ticket-router` artifact and deploys the serving app.
"""

from __future__ import annotations

import json

import flyte
import flyte.report

import responder_tools  # noqa: F401  (module scope: the code bundle only carries modules loaded at submit time)
from bug_demo import cost_html
from config import OOM_DEMO_MEMORY, agent_env
from engineer import Request
from engineer import engineer as _engineer
from report import decision_html


@agent_env.task(report=True, retries=2)
async def engineer_run(
    min_accuracy: float,
    max_latency_ms: float,
    candidates_to_screen: int,
    max_fine_tunes: int,
    budget: int,
    dataset: str,
    situation: str,
    model: str | None,
    approval: bool,
    start_memory: str | None,
) -> dict:
    """The whole agent run as one action, for `--bug_demo`: a fork recovers it in one piece.

    A fork reuses a task action that succeeded in the source run as a whole: its output comes
    back and nothing inside it runs. Model turns are traces inside the parent, and a fork
    replays those less reliably (one can call the model again and get a different answer), so
    when the point is "fix the report and fork", the agent goes in a child task of its own.
    """
    request = Request(
        min_accuracy, max_latency_ms, candidates_to_screen, max_fine_tunes, budget, dataset=dataset, situation=situation
    )
    return await _engineer(request, model_spec=model, approval=approval, start_memory=start_memory)


@agent_env.task(report=True, retries=2)
async def ml_engineer_agent(
    min_accuracy: float = 0.95,
    max_latency_ms: float = 150.0,
    candidates_to_screen: int = 5,
    max_fine_tunes: int = 3,
    budget: int = 12,
    dataset: str = "v1",
    situation: str = "",
    model: str | None = None,
    approval: bool = False,
    oom_demo: bool = False,
    bug_demo: bool = False,
) -> dict:
    """Take the request, run the factory, return the decision with what it cost.

    `approval` puts a person in the loop: `promote` pauses the run (a `flyte.new_condition`)
    with the model, its numbers and the agent's reasoning, and deploys only once someone
    approves it in the Flyte UI or with `flyte signal condition <run> <action> true`. The
    evals are this run's child actions, so the reviewer can read every report first.

    `oom_demo` starts every GPU eval at a memory limit (OOM_DEMO_MEMORY, 3Gi) that the bigger
    models do not fit in. Their pods are really OOM-killed; the agent reads that and calls
    run_eval again with more memory, which becomes a resource override on that one action.

    `bug_demo` adds a report panel with a real bug in it (bug_demo.py), which raises after all
    the work is done. Fix it and `flyte fork` this run: everything else is reused.
    """
    start_memory = OOM_DEMO_MEMORY if oom_demo else None
    if bug_demo:
        # The agent in a child action, so a fork of this run recovers all of it and re-runs only the report.
        result = await engineer_run(
            min_accuracy, max_latency_ms, candidates_to_screen, max_fine_tunes, budget,
            dataset, situation, model, approval, start_memory,
        )
    else:
        request = Request(
            min_accuracy, max_latency_ms, candidates_to_screen, max_fine_tunes, budget, dataset=dataset, situation=situation
        )
        result = await _engineer(request, model_spec=model, approval=approval, start_memory=start_memory)
    await flyte.report.replace.aio(decision_html(result) + (cost_html(result) if bug_demo else ""))
    await flyte.report.flush.aio()
    print(json.dumps(result, indent=2))
    return result


@agent_env.task(report=True, retries=2)
async def ml_engineer_router_and_responder(
    min_accuracy: float = 0.95,
    max_latency_ms: float = 150.0,
    responder_min_pass: float = 0.8,
    candidates_to_screen: int = 5,
    max_fine_tunes: int = 3,
    budget: int = 12,
    max_rl_runs: int = 2,
    model: str | None = None,
) -> dict:
    """Step 9: the same ML engineer, asked to take both of the support agent's API calls out.

    One request, two jobs: the router (labels, so evals and fine-tunes, as in step 2) and the reply
    responder (no labels, a playbook, so RL, as in step 8). The agent gets the responder's tools
    (responder_tools.py) next to the router's and decides how to overlap them: the GRPO run on one
    GPU while the router baselines run on others. The decision reports both, each against its bar.
    """
    request = Request(
        min_accuracy, max_latency_ms, candidates_to_screen, max_fine_tunes, budget,
        responder_min_pass=responder_min_pass, max_rl_runs=max_rl_runs,
    )
    result = await _engineer(request, model_spec=model)
    await flyte.report.replace.aio(decision_html(result))
    await flyte.report.flush.aio()
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(ml_engineer_agent)
    print(run.url)
