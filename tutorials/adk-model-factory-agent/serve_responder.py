"""Deploy the RL-trained responder (step 8) as an app: an OpenAI-compatible endpoint the support agent drafts with.

    python serve_responder.py --run <rl_responder run name>         # the GPU the factory uses (a T4 by default)
    python serve_responder.py --run <run name> --accelerator cpu    # a small CPU pod: slower drafts, no GPU

The app mounts the weights the `rl_responder` run returned, straight from that run's output,
and serves them with `openai_server.py` (transformers, the same small server step 6 uses on a
Mac). It scales to zero when idle. Then:

    flyte run support_agent.py agent_handle_tickets --router oss --responder oss

routes with the ticket-router app and drafts with this one: no API model left in the loop.
"""

from __future__ import annotations

import logging
import os

import flyte
import flyte.app
from flyte.app.extras import FastAPIAppEnvironment

from config import ACCELERATOR, PROPAGATED, SHAPES, ml_image, tagged
from openai_server import build_app

logging.basicConfig(level=logging.INFO, format="%(message)s")

RESPONDER_APP = tagged("responder")
MODEL_ID = "responder"
MODEL_DIR = "/tmp/responder"  # where the app mounts the trained weights
# RESPONDER_RUN and RESPONDER_ACCELERATOR travel with the app (env_vars below), so the server
# process, which imports this module again, rebuilds the same environment.
RUN = os.environ.get("RESPONDER_RUN", "")
WHERE = os.environ.get("RESPONDER_ACCELERATOR", ACCELERATOR)
CPU_SHAPE = flyte.Resources(cpu=2, memory="6Gi", disk="10Gi")  # 0.5B in fp32 is ~2 GB

app = build_app(MODEL_DIR, WHERE, model_id=MODEL_ID)
app.title = f"{MODEL_ID}: the support agent's RL-trained responder, OpenAI-compatible, on {WHERE}"


def make_app_env(run_name: str, where: str, weights=None) -> FastAPIAppEnvironment:
    """The app, mounting `weights` (a Dir, or an artifact query) when given, else the output of run `run_name`.

    The ML engineer's `promote_responder` passes `weights` (the published artifact on Union, the
    output directory on a devbox); this script passes a run name.
    """
    model = (
        weights
        if weights is not None
        else flyte.app.RunOutput(type="directory", run_name=run_name)
    )
    return FastAPIAppEnvironment(
        name=RESPONDER_APP,
        app=app,
        description="Responder for the support agent, GRPO-trained in step 8 (Qwen2.5-0.5B-Instruct + RL)",
        image=ml_image,  # already built for the GPU tasks: torch, transformers, fastapi, uvicorn
        resources=CPU_SHAPE if where == "cpu" else SHAPES[where],
        requires_auth=False,
        scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=900),
        env_vars={
            **PROPAGATED,
            "RESPONDER_RUN": run_name,
            "RESPONDER_ACCELERATOR": where,
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        },
        parameters=[
            flyte.app.Parameter(
                name="model",
                value=model,
                mount=MODEL_DIR,
            )
        ],
        links=[flyte.app.Link(path="/v1/models", title="Models", is_relative=True)],
    )


# Module level on purpose: `flyte.serve` records the app as `<module>:<variable>` and the
# server process imports it by that name.
app_env = make_app_env(RUN, WHERE)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Deploy the RL-trained responder as an app"
    )
    parser.add_argument(
        "--run",
        required=True,
        help="the rl_responder run whose weights to serve (its name, from the URL)",
    )
    parser.add_argument(
        "--accelerator",
        default=ACCELERATOR,
        choices=[*SHAPES, "cpu"],
        help=f"default: {ACCELERATOR}",
    )
    parser.add_argument(
        "--config", help="Flyte config file (default: the SDK's search)"
    )
    args = parser.parse_args()
    flyte.init_from_config(args.config)
    os.environ["RESPONDER_RUN"], os.environ["RESPONDER_ACCELERATOR"] = (
        args.run,
        args.accelerator,
    )
    app_env = make_app_env(args.run, args.accelerator)
    print(f"Deploying {RESPONDER_APP} from run {args.run} on {args.accelerator}…")
    deployed = flyte.serve(app_env)
    print(f"Console:  {deployed.url}")
    print(f"Endpoint: {deployed.endpoint}")
    print(
        "\nThen:     flyte run support_agent.py agent_handle_tickets --router oss --responder oss"
    )
