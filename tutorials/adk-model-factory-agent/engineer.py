"""The ML engineer agent, on Google ADK. Yours to shape; Flyte supplies the durable parts.

    request ─► LlmAgent(tools) ─► (model turn ─► tool calls in parallel)* ─► decision agent ─► Decision

ADK's `Runner` owns the loop: it calls the model, runs every tool the model asked for, hands
the results back, and repeats until the model stops asking. We do not write that loop.
`flyteplugins.agents.google.run_agent` runs it inside a Flyte task, and Flyte is the
runtime underneath it:

- Every tool is a Flyte task (`tools.py`), so every tool call is a durable child action in
  its own container: a T4 for the evals and fine-tunes. ADK runs the calls of one turn
  concurrently, so "evaluate these five" is five T4s at once.
- Every model turn goes through `durable_model`, which records it with `flyte.trace`. On a
  retry the turns already paid for replay from their records instead of calling the model.
- The run's timeline (turns, tool calls, results, tokens) renders into the task report.

The decision is a second, tiny ADK agent with `output_schema=Decision`: it reads the
transcript and writes the typed outcome the report and the bake-off grade.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
import time
from dataclasses import dataclass
from typing import Literal

import flyte
import flyte.errors
import flyte.report
from flyteplugins.agents.core import coerce_tool_args
from flyteplugins.agents.google import durable_model, run_agent
from pydantic import BaseModel, Field, field_validator

from config import ACCELERATOR, GPU_ARTICLE, GPU_TOOLS, SHAPES, gpu_slots
from llm import DEFAULT_MODEL, adk_model
from report import agent_html, responder_outcome
from factory import CANDIDATES
from tools import TOOLS

MAX_LLM_CALLS = (
    30  # ADK's runaway guard: model calls per run (a tool round is one call)
)


@dataclass(frozen=True)
class Request:
    """What the product team asked for. The constraints are what the agent is graded on."""

    min_accuracy: float = 0.95
    max_latency_ms: float = 150.0
    candidates_to_screen: int = (
        5  # how many base models to baseline (all of them, by default)
    )
    max_fine_tunes: int = 3  # how many distinct candidates may be fine-tuned
    budget: int = 12  # run_eval + fine_tune calls in total (the other tools are free)
    dataset: str = "v1"  # which tickets the bar is measured on
    situation: str = ""  # anything the team wants the engineer to know first (steps 4 and 5 use this)
    fresh: bool = True  # True: build a router from the candidates. False: something is in production; check it first
    responder_min_pass: float = 0.0  # > 0: replace the responder too (step 9), to this share of drafts passing the playbook
    max_rl_runs: int = 2  # rl_train_responder calls allowed (they do not count against `budget`)

    def text(self) -> str:
        opening = (
            "Request from the support team: we need a ticket router in production. Treat this as a fresh build: "
            "ignore whatever is currently deployed and pick the best candidate for the request below.\n"
            if self.fresh
            else "Request from the support team: keep the ticket router in production meeting the bar below.\n"
        )
        return (
            (self.situation + "\n\n" if self.situation else "")
            + opening
            + f'- Measured on dataset {self.dataset}. Pass dataset="{self.dataset}" to every eval, fine-tune and promote.\n'
            f"- Open weights, so we can self-host it.\n"
            f"- At least {self.min_accuracy:.0%} accuracy on our held-out tickets.\n"
            f"- Under {self.max_latency_ms:.0f} ms per ticket (p50, batch size 1, on {GPU_ARTICLE}).\n"
            f"- Baseline up to {self.candidates_to_screen} candidate model(s). Fine-tune up to {self.max_fine_tunes} distinct candidates; "
            f"re-training the same candidate with more epochs or a bigger lora_r does not count as a new candidate.\n"
            f"- Spend at most {self.budget} eval or fine-tune runs in total. A run is one run_eval, run_eval_cpu or fine_tune call. "
            f"Use the budget: stopping early with runs left and no model promoted is a worse outcome than a heavier fine-tune.\n"
            "Independent runs can be launched together: ask for several tools in one turn and they run in parallel.\n"
            "If more than one model meets the bar, promote the smallest one: it is cheaper to serve.\n"
            "Measure, fine-tune if that is what it takes, promote exactly one model, then test the live deployment."
            + (self._responder_text() if self.responder_min_pass > 0 else "")
        )

    def _responder_text(self) -> str:
        return (
            "\n\nSecond job, same request: the support agent's responder. Today every reply is an API call too. "
            "Replace it with a self-hosted open model:\n"
            f"- At least {self.responder_min_pass:.0%} of drafts passing every check of the support team's playbook, "
            "measured by eval_responder on its full set of held-out tickets.\n"
            "- Replies have no labels, so a fine-tune has nothing to copy; the playbook checks are the reward, and "
            f"rl_train_responder is how the open model learns them. At most {self.max_rl_runs} rl_train_responder runs; "
            "they do not count against the run budget above, eval_responder calls do not either.\n"
            "- The responder work is independent of the router work. Tool calls in one turn run together and the turn ends "
            "when the slowest one returns, and rl_train_responder takes about 12 minutes: so put it, eval_responder for "
            "\"base\" and \"api\", and the router baselines all in your first turn, and they overlap. The router "
            f"candidate ids are: {', '.join(CANDIDATES)} (list_candidates describes them; you do not need to wait for it).\n"
            "- Promote the responder only if it meets its bar (promote_responder), then test the live app (test_responder). "
            "Both models are graded separately: meeting one bar and missing the other is a partial result, say so."
        )


SYSTEM_PROMPT = """\
You are the ML engineer on duty for the model factory. Your tools: see what is in
production, list candidate models, evaluate a model on held-out tickets, LoRA fine-tune a
model on our training tickets, promote one model to production, test the live deployment,
and roll back.

Work like a good engineer:
- Measure before you decide. Do not assume a model's accuracy or latency; run the eval.
- Small models are fast and weak; bigger ones are slower and stronger. Fine-tuning a small
  model on our own data usually beats both, but it costs a run and a few minutes.
- Choose the training you ask for. One epoch is a sensible start for a chat model; an
  encoder starts from an untrained head and wants two or three epochs, which still take
  seconds. If a fine-tune falls short of the bar, that is data, not a dead end: train
  longer or wider and measure again, as long as the budget allows.
- Independent work runs in parallel: request all the baseline evals in one turn, and all
  the fine-tunes in one turn. Each tool call is its own GPU job.
- Evaluate on the full set (n=120 or more) for any number you will put in the decision.
- Fine-tuned models are referenced by what fine_tune returns (an artifact reference or a path); pass it verbatim to run_eval and promote.
- The bar is the bar. 94.2% against a 95% bar is below it; do not round, and do not
  promote a model that misses it. If the budget runs out first, promote nothing and say
  the request could not be met within budget.
- When the request says to keep the router in production meeting the bar, measure the
  exact version production_status names (never an unversioned "latest": cached evals are
  keyed on the reference) before training anything. If it meets the bar, keep it: promote
  nothing, report its numbers. When the request says it is a fresh build, do not bother.
- Think about the shape of the problem before spending the last runs: a heavier fine-tune
  of the best candidate, or a different kind of model (an encoder is purpose-built for
  classification), can be a better bet than another baseline.
- Stay within the run budget. Promote exactly one model, with the numbers you actually measured.
- After promote, run test_deployment against the live app. If it fails, roll back to the
  previous production version and say so.
- If a tool returns an error, say so. Never report a promotion, a deployment test or a result
  that did not happen.
- If run_eval comes back OOM-killed, the model did not fit in its pod's memory: call it again
  for that model with a larger `memory` (double it, say), not with the same one. Only that
  call needs it; the models that fit are fine as they are.

When the live app has passed its deployment test (or you have rolled back), say so in one
sentence and stop.
"""

RESPONDER_PROMPT = """\

You also have the responder's tools. eval_responder scores a responder against the support
team's playbook: "base" is the untouched open model, "api" is what production drafts with
today, or pass a reference rl_train_responder returned. rl_train_responder runs GRPO on a GPU
for about 12 minutes, and a turn lasts as long as its slowest call: launch it in your first
turn together with the router baselines (the request lists the candidate ids) and the
"base" and "api" responder evals, so the two jobs overlap instead of queueing. Judge every
router candidate's latency on the GPU (run_eval), as the request says; a CPU number from
run_eval_cpu is the serving pod's, not the bar. When the RL run is back, measure
its reference with eval_responder; if it misses the bar and you have an RL run left, a second
run with more steps (250) is the lever. promote_responder, then test_responder. Report the
responder's numbers next to the router's, and never promote a responder below its bar.
Once a responder is promoted and test_responder passes, the responder job is done: do not
train again to chase the API model. Promote a second one only if it beats, on the same n,
the one already in production.
"""

DECISION_PROMPT = """\
Write up your decision now. Say what you did (promoted a model, kept the one in production,
or gave up), name the model, the accuracy and p50 latency you measured for it, whether it
meets every constraint, what the deployment test of the live app said, whether you rolled
back, and the evidence from the tool results that led you there. Count the eval and
fine_tune runs you spent. If the request also covered the responder, give its outcome too:
promoted or not, its measured pass rate, the base model's and the API model's for comparison,
and what test_responder said about the live app.
"""


class Decision(BaseModel):
    """The structured outcome of the engineer's work."""

    action: Literal["promoted", "kept_production", "gave_up"] = Field(
        description="promoted: a new model was promoted. kept_production: the model already in production meets the bar, nothing was promoted. gave_up: nothing met the bar within budget."
    )
    promoted_model: str = Field(
        description="The model promoted (action=promoted), or the production model that was kept (kept_production), or empty."
    )
    base_model: str = Field(
        description="The candidate id it derives from (itself if not fine-tuned)."
    )
    fine_tuned: bool
    accuracy: float = Field(
        ge=0,
        le=1,
        description="Measured accuracy of the promoted model on the full eval set.",
    )
    latency_p50_ms: float = Field(
        description="Measured p50 latency per ticket of the promoted model."
    )
    meets_constraints: bool = Field(description="Whether the router meets every constraint of the request (accuracy and latency).")
    promoted: bool = Field(description="True only if the promote tool succeeded.")
    deployment_test_passed: bool | None = Field(
        default=None,
        description="What test_deployment said about the live app; None if it was not run or not applicable.",
    )
    rolled_back: bool = False
    runs_spent: int = Field(description="Number of run_eval and fine_tune calls made.")
    evidence: list[str] = Field(
        description="Two to five concrete numbers from the tool results, as a list of strings."
    )
    rationale: str = Field(
        description="One paragraph the support team would understand."
    )
    responder_action: Literal["promoted", "gave_up", "not_requested"] = Field(
        default="not_requested",
        description="The responder, when the request covered it: promoted, gave_up, or not_requested.",
    )
    responder_pass_rate: float | None = Field(
        default=None, description="Measured share (0-1) of the promoted responder's drafts passing every check."
    )
    responder_base_pass_rate: float | None = Field(default=None, description="The untouched open model's share (0-1).")
    responder_api_pass_rate: float | None = Field(default=None, description="The API model's share (0-1).")
    responder_test_passed: bool | None = Field(default=None, description="What test_responder said about the live app.")

    @field_validator("responder_pass_rate", "responder_base_pass_rate", "responder_api_pass_rate", mode="before")
    @classmethod
    def _rate_as_fraction(cls, v):
        if isinstance(v, str):
            v = float(v.strip().rstrip("%"))
        return v / 100 if isinstance(v, (int, float)) and 1 < v <= 100 else v

    @field_validator("accuracy", mode="before")
    @classmethod
    def _accuracy_as_fraction(cls, v):
        """Open models tend to write 97.5 where the schema says 0.975; take the percentage."""
        if isinstance(v, str):
            v = float(v.strip().rstrip("%"))
        return v / 100 if isinstance(v, (int, float)) and 1 < v <= 100 else v

    @field_validator("evidence", mode="before")
    @classmethod
    def _evidence_as_list(cls, v):
        # The model sometimes hands back one string instead of a list. That is not worth
        # failing the run (and retrying the whole task) over: split it into lines.
        if isinstance(v, str):
            return [line.strip(" -*\t") for line in v.splitlines() if line.strip()] or [
                v
            ]
        return v


def action_label(tool_name: str, args: dict) -> str:
    """`run_eval · qwen2.5-0.5b`, `fine_tune · modernbert-base · 3ep`, `rollback · v1789611341`."""
    parts = [tool_name]
    model = args.get("model") or args.get("version")
    if model:
        model = str(model)
        if "responder" in model or "/" in model:  # a responder reference is a long storage path
            model = "RL-trained"
        if model.startswith("artifact:"):  # artifact:adk-ticket-router-qwen2.5-1.5b-ft@v1-... -> qwen2.5-1.5b-ft
            model = re.sub(r"^artifact:(.*-)?ticket-router-", "", model.split("@")[0])
        parts.append(model)
    if "steps" in args:
        parts.append(f"{int(args['steps'])} steps")
    if "epochs" in args:
        parts.append(f"{float(args['epochs']):g}ep")
    if args.get("dataset") and args["dataset"] != "v1":
        parts.append(str(args["dataset"]))
    if args.get("memory"):
        parts.append(str(args["memory"]))
    return " · ".join(parts)[:60]


def _gib(memory: str) -> float:
    """"8Gi" -> 8.0, "512Mi" -> 0.5, "4G" -> 3.7; for comparing memory limits."""
    m = re.fullmatch(r"\s*([\d.]+)\s*([KMGT]i?)?\s*", memory)
    if not m:
        raise ValueError(f"memory {memory!r}: use a Kubernetes quantity like '8Gi'")
    scale = {"Ki": 2**-20, "Mi": 2**-10, "Gi": 1, "Ti": 2**10, "K": 1e3 / 2**30, "M": 1e6 / 2**30, "G": 1e9 / 2**30, "T": 1e12 / 2**30}
    return float(m.group(1)) * scale.get(m.group(2) or "Gi", 1)


def factory_tools(tools, *, log: list, approval: bool = False, start_memory: str | None = None) -> list:
    """The tools as the engineer gets them: the Flyte tasks from tools.py, with three extras.

    `tool` from the plugin already turns a task into something ADK can call (ADK reads the
    signature and the docstring to build the tool declaration). This wraps each one once
    more so that, per call:

    - the child action is named after what it does (`run_eval · qwen2.5-0.5b`), so the run
      graph does not read as five identical `run_eval` rows;
    - GPU tools take a slot if FACTORY_MAX_PARALLEL_GPU caps how many run at once;
    - `approval=True` makes `promote` pause for a person (FACTORY_APPROVAL=1 on that action);
    - `run_eval(memory=...)` becomes a resource override on that one action, and an OOM kill
      comes back as text that says so, so the agent can ask for more (`--oom_demo` starts every
      eval at `start_memory`, too small for the bigger models);
    - a failing tool comes back to the model as text instead of ending the run, and every
      call lands in `log` for the report.
    """
    slots = gpu_slots()

    def wrap(t):
        name = t.__name__

        @functools.wraps(t)  # keeps the signature and docstring: that is what ADK reads
        async def call(**kwargs) -> str:
            task = t.task
            if approval and name == "promote":
                task = dataclasses.replace(
                    task, env_vars={**(task.env_vars or {}), "FACTORY_APPROVAL": "1"}
                )
            mem = ""
            if name == "run_eval":
                mem = str(kwargs.get("memory") or start_memory or "")
                if mem:
                    ceiling = SHAPES[ACCELERATOR].memory or mem
                    if _gib(mem) > _gib(ceiling):  # the most a GPU node here has room for
                        mem = ceiling
                    kwargs["memory"] = mem
                    # A resource override on this one call: same task, a pod with a different limit.
                    # retries=0, because a retry would ask for the same memory and be killed again.
                    task = dataclasses.replace(
                        task, retries=0, resources=dataclasses.replace(task.resources, memory=mem)
                    )
            # dataclasses.replace keeps resources, cache and retries; override() would not.
            named = dataclasses.replace(task, short_name=action_label(name, kwargs))
            try:
                if slots is not None and name in GPU_TOOLS:
                    async with slots:
                        out = str(await named.aio(**coerce_tool_args(task, kwargs)))
                else:
                    out = str(await named.aio(**coerce_tool_args(task, kwargs)))
            except flyte.errors.OOMError:
                limit = mem or (task.resources.memory if task.resources else "the default")
                out = (
                    f"Error: {name} was OOM-killed: {kwargs.get('model')} needs more memory than the {limit} "
                    f"its GPU pod had, so the kernel killed it while loading the model. Nothing was measured. "
                    f"Call {name} again with a larger memory (this platform's GPU pods go up to "
                    f"{SHAPES[ACCELERATOR].memory}). OOM-killed calls do not count against the run budget."
                )
            except (
                Exception
            ) as exc:  # surface tool errors back to the model, and keep a record
                out = f"Error: {name} failed: {exc}"
            log.append(
                {
                    "name": name,
                    "args": kwargs,
                    "output": out[:600],
                    "ok": not out.startswith("Error:"),
                }
            )
            return out

        return call

    return [wrap(t) for t in tools]


class _Usage:
    """Model turns, tokens and the model's own words, tallied from ADK's model callbacks."""

    def __init__(self) -> None:
        self.turns = self.tokens_in = self.tokens_out = 0
        self.thoughts: list[str] = []

    def after_model(self, callback_context, llm_response):
        self.turns += 1
        um = llm_response.usage_metadata
        if um is not None:
            self.tokens_in += um.prompt_token_count or 0
            self.tokens_out += um.candidates_token_count or 0
        parts = llm_response.content.parts if llm_response.content else []
        text = "".join(p.text or "" for p in parts if getattr(p, "text", None))
        if text.strip() and not any(p.function_call for p in parts):
            self.thoughts.append(text.strip())
        # keep the response as it is


def _transcript(request_text: str, log: list, thoughts: list[str]) -> str:
    """What the decision agent reads: the request, every tool call with its result, and the last words."""
    lines = [
        "THE REQUEST",
        request_text,
        "",
        "WHAT YOU DID (tool calls, in order, with their results)",
    ]
    for i, call in enumerate(log, 1):
        args = ", ".join(f"{k}={v}" for k, v in call["args"].items())
        lines.append(f"{i}. {call['name']}({args}) ->\n{call['output']}")
    if thoughts:
        lines += ["", "YOUR LAST WORDS", thoughts[-1][:1500]]
    return "\n".join(lines)


def _decision_from(text: str) -> dict:
    """The decision agent's answer as a validated Decision; lenient about fences and stray prose."""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    return Decision.model_validate_json(m.group(0) if m else text).model_dump()


async def engineer(
    request: Request, model_spec: str | None = None, model=None, approval: bool = False, start_memory: str | None = None
) -> dict:
    """Run the engineer on one request. Call this from inside a Flyte task.

    Returns the decision plus what the run cost: model turns, tool calls, tokens, seconds.
    `model` overrides `model_spec` with an ADK model object (crash_resume.py passes one that
    crashes on purpose). `approval=True` puts a person in front of the deploy: the run pauses
    at `promote` until someone approves it.
    """
    from google.adk.agents import LlmAgent

    llm = model or adk_model(model_spec)
    log: list[dict] = []
    usage = _Usage()
    both = request.responder_min_pass > 0
    if both:  # step 9: the same engineer, with the responder's tools as well
        from responder_tools import RESPONDER_TOOLS
    tools = factory_tools(
        TOOLS + (RESPONDER_TOOLS if both else []), log=log, approval=approval, start_memory=start_memory
    )
    agent = LlmAgent(
        name="ml_engineer",
        model=durable_model(
            llm
        ),  # every turn recorded with flyte.trace, replayed on a retry
        instruction=SYSTEM_PROMPT + (RESPONDER_PROMPT if both else ""),
        tools=tools,
        after_model_callback=usage.after_model,
    )

    # A tab with the agent and its tools, up before the first turn so people can read it
    # while the run works. Outside a task (local runs) the report is a no-op.
    try:
        flyte.report.get_tab("Agent").replace(agent_html(agent, tools))
        await flyte.report.flush.aio()
    except Exception as exc:  # noqa: BLE001
        print(f"agent tab skipped: {type(exc).__name__}: {exc}")

    started = time.perf_counter()
    await run_agent(
        request.text(),
        agent=agent,
        max_llm_calls=MAX_LLM_CALLS,
        app_name="model-factory",
    )

    # The write-up. A separate agent with no tools and a typed output, reading what happened.
    decider = LlmAgent(
        name="decision",
        model=durable_model(llm),
        instruction="You write up the ML engineer's work as a JSON object that matches the schema exactly. "
        "Use only numbers that appear in the tool results.\n\nJSON schema:\n"
        + json.dumps(Decision.model_json_schema()),
        output_schema=Decision,
        after_model_callback=usage.after_model,
    )
    text = await run_agent(
        _transcript(request.text(), log, usage.thoughts) + "\n\n" + DECISION_PROMPT,
        agent=decider,
        app_name="model-factory-decision",
    )
    decision = _decision_from(text)
    if request.responder_min_pass > 0:
        # The responder's facts come from the tool log, not the write-up: a long router story can crowd them out.
        facts = responder_outcome(log)
        if facts and any(decision.get(k) != v for k, v in facts.items()):
            decision.update(facts)
            pct = lambda v: "n/a" if v is None else f"{v:.1%}"  # noqa: E731
            decision["evidence"] = [*decision.get("evidence", []),
                f"responder: {facts.get('responder_action')}, RL-trained {pct(facts.get('responder_pass_rate'))} of drafts "
                f"passing every check (base {pct(facts.get('responder_base_pass_rate'))}, API "
                f"{pct(facts.get('responder_api_pass_rate'))}); live test "
                + {True: "passed", False: "failed", None: "not run"}[facts.get("responder_test_passed")]]
    seconds = time.perf_counter() - started

    return {
        "request": request.__dict__,
        "model": model_spec or DEFAULT_MODEL,
        "decision": decision,
        "stats": {
            "model_turns": usage.turns,
            "tool_calls": len(log),
            "tools_used": [c["name"] for c in log],
            "tools_failed": [c["name"] for c in log if not c["ok"]],
            "input_tokens": usage.tokens_in,
            "output_tokens": usage.tokens_out,
            "seconds": round(seconds, 1),
        },
        "tool_log": log,
        "thoughts": usage.thoughts[-3:],
    }
