"""Step 7 (optional): the agent crashes after kicking off the fine-tunes, resumes, and nothing is redone.

A durable run is not one process. This task dies after its third live model call on the
first attempt, which for this agent is typically right after the fine-tune results come
back. Flyte retries it in a fresh container, where:

- the model turns it already paid for are *replayed* from their durable records
  (`durable_model` wraps each ADK model turn in `flyte.trace`), so the model is not called again;
- the evals and fine-tunes it already ran are cache hits on their child actions, so no
  T4 spins up a second time and no model is trained twice;
- the work picks up where it left off, and the decision is produced once.

The crash is gated to the first attempt on a backend (attempt numbers start at 0). Under
`--local` Flyte does not persist trace records across attempts, so the crash is skipped
and the agent simply runs.

Replay depends on the request to the model hashing the same way on every attempt: the
recorded responses carry the tool-call ids, so the transcript that follows them is identical.

    flyte run crash_resume.py resilient_engineer
    flyte run --local crash_resume.py resilient_engineer     # runs once, no crash
"""

from __future__ import annotations

import json
import os

import flyte
import flyte.report

from config import agent_env
from engineer import Request
from engineer import engineer as _engineer
from llm import adk_model
from report import decision_html


def crashing_model(inner, crash_after: int, armed: bool):
    """An ADK model that dies after N *live* calls.

    It sits under `durable_model`, so a replayed turn never reaches it: on the retry the
    counter only sees the calls that actually happen. The absence of the first N live calls
    on attempt two is the replay, made visible.
    """
    from google.adk.models import BaseLlm, LLMRegistry

    base = LLMRegistry.new_llm(inner) if isinstance(inner, str) else inner

    class CrashingLlm(BaseLlm):
        live_calls: int = 0

        async def generate_content_async(self, llm_request, stream: bool = False):
            self.live_calls += 1
            print(f"  live model call #{self.live_calls}", flush=True)
            async for response in base.generate_content_async(
                llm_request, stream=stream
            ):
                yield response
            if armed and self.live_calls >= crash_after:
                # After the call returned and was recorded, so the retry replays it.
                raise RuntimeError(
                    f"simulated worker crash after {self.live_calls} model calls (first attempt only)"
                )

    return CrashingLlm(model=base.model)


@agent_env.task(report=True, retries=3)
async def resilient_engineer(
    crash_after: int = 3,
    min_accuracy: float = 0.95,
    max_latency_ms: float = 150.0,
    candidates_to_screen: int = 5,
    max_fine_tunes: int = 3,
    budget: int = 12,
    dataset: str = "v1",
    model: str | None = None,
) -> dict:
    """Run the factory, crash once partway through, resume, finish. One trace."""
    on_backend = os.environ.get("FLYTE_ATTEMPT_NUMBER") is not None
    attempt = flyte.ctx().attempt_number if flyte.ctx() else 0
    armed = (
        on_backend and attempt == 0
    )  # FLYTE_ATTEMPT_NUMBER is 0-based on a backend: the first attempt is 0
    print(f"attempt {attempt} on_backend={on_backend} crash_armed={armed}", flush=True)

    request = Request(
        min_accuracy,
        max_latency_ms,
        candidates_to_screen,
        max_fine_tunes,
        budget,
        dataset=dataset,
    )
    result = await _engineer(
        request,
        model_spec=model,
        model=crashing_model(adk_model(model), crash_after=crash_after, armed=armed),
    )
    await flyte.report.replace.aio(decision_html(result))
    await flyte.report.flush.aio()
    print(json.dumps(result, indent=2))
    if on_backend:
        print(
            f"finished on attempt {attempt}: turns and tool runs before the crash were replayed, not redone",
            flush=True,
        )
    return result


if __name__ == "__main__":
    flyte.init_from_config()
    run = flyte.run(resilient_engineer)
    print(run.url)
