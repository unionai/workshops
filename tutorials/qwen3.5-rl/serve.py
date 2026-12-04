"""Serve the GRPO adapter the same way the base is served: vLLM, OpenAI-compatible, scale to zero.

    python serve.py                         # the latest `pipeline` run's output, base from Hugging Face
    python serve.py --run <run name>        # a specific run
    python serve.py --artifact              # Union: base and adapter from the artifact registry, by name
    PREFETCH_RUN=<run> python serve.py      # base from the serving tutorial's prefetch run instead of the Hub

vLLM loads the base and attaches the adapter with `--enable-lora`; the API exposes it as its own
model name (`qwen3.5-4b-math`) next to the base, so a client picks the policy per request and the
agent tutorial can use it with `BRAIN=vllm:qwen3.5-4b-math`.

This is a plain `AppEnvironment` on the vLLM plugin's image rather than `VLLMAppEnvironment`: the
plugin owns its model mount and takes no extra parameters, and an adapter is a second mounted
directory. Flyte downloads every mounted parameter before the server starts, so a cold start reads
the weights from object storage, not from the Hub, in the two modes that mount the base. The adapter
mounted is the `vllm/` copy the train task writes (tensor names under vLLM's multimodal module layout);
see `vllm_adapter_copy` in workflow.py for why the PEFT original would be silently ignored.

On Union, `--artifact` binds the app to the `qwen3.5-4b-math` model artifact the pipeline
published (and to the prefetched base's artifact), by name: the resolved versions are recorded on
the deployment, and a later pipeline run does not swap weights under a running app until you
redeploy. On open-source Flyte the run outputs are the same files without the registry.

    curl $ENDPOINT/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "qwen3.5-4b-math",
      "messages": [{"role": "system", "content": "<the SYSTEM_PROMPT in mathtask.py>"},
                   {"role": "user", "content": "What is the sum of the first 20 positive even integers?"}],
      "chat_template_kwargs": {"enable_thinking": false}}'
"""

from __future__ import annotations

import argparse
import os
import re

import flyte
import flyte.app
from flyteplugins.vllm import DEFAULT_VLLM_IMAGE

from config import MODEL, MODEL_ID, SHAPES

ADAPTER_NAME = f"{MODEL_ID}-math"
APP_NAME = os.getenv("RL_APP_NAME", "qwen35-4b-math-vllm")
GPU = os.getenv("GPU", "L40s")
BASE_ARTIFACT = re.sub(r"[^A-Za-z0-9_-]", "-", MODEL.rsplit("/", 1)[-1])  # what flyte.prefetch names the base: Qwen3-5-4B
MODEL_MOUNT, ADAPTER_MOUNT = "/tmp/model", "/tmp/adapter"
VLLM_FLAGS = ["--max-model-len", "8192", "--reasoning-parser", "qwen3", "--language-model-only"]


def app_for(run_name: str | None, artifact: bool = False) -> flyte.app.AppEnvironment:
    if artifact:
        trained = flyte.app.ArtifactValue(name=ADAPTER_NAME, type="directory")
    elif run_name:
        trained = flyte.app.RunOutput(type="directory", run_name=run_name)
    else:
        trained = flyte.app.RunOutput(type="directory", task_name="qwen35-rl-cpu.pipeline")

    common = dict(
        name=APP_NAME,
        image=DEFAULT_VLLM_IMAGE,
        resources=SHAPES[GPU],
        port=8080,
        requires_auth=False,
        scaling=flyte.app.Scaling(replicas=(0, 1), scaledown_after=900),
        env_vars={"HF_HUB_ENABLE_HF_TRANSFER": "0"},
    )
    # The base: from the registry, from the prefetch run, or (slowest cold start) from the Hub.
    params = [flyte.app.Parameter(name="adapter", value=trained, mount=ADAPTER_MOUNT)]
    prefetch = os.getenv("PREFETCH_RUN")
    if artifact:
        base, params = MODEL_MOUNT, params + [flyte.app.Parameter(name="model", value=flyte.app.ArtifactValue(name=BASE_ARTIFACT, type="directory"), mount=MODEL_MOUNT)]
    elif prefetch:
        base, params = MODEL_MOUNT, params + [flyte.app.Parameter(name="model", value=flyte.app.RunOutput(type="directory", run_name=prefetch), mount=MODEL_MOUNT)]
    else:
        base = MODEL
    return flyte.app.AppEnvironment(
        args=["vllm", "serve", base, "--served-model-name", MODEL_ID, "--port", "8080", *VLLM_FLAGS,
              "--enable-lora", "--max-lora-rank", "64", "--lora-modules", f"{ADAPTER_NAME}={ADAPTER_MOUNT}/vllm"],
        parameters=params,
        **common,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=None, help="pipeline run name (default: the latest)")
    parser.add_argument("--artifact", action="store_true", help="Union: bind base and adapter to their artifacts by name")
    args = parser.parse_args()

    flyte.init_from_config()
    app = flyte.serve(app_for(args.run, args.artifact))
    print(f"Console:  {app.url}")
    print(f"Endpoint: {app.endpoint}/v1")
    print(f"Models:   {MODEL_ID}, {ADAPTER_NAME}")
