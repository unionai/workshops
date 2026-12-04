"""The knobs. Point BRAIN at any OpenAI-compatible model and the agent is the same code.

    BRAIN      which model thinks for the agent:
                   vllm                        the Qwen3.5-4B app from the serving tutorial (default)
                   vllm:qwen3.5-4b-math        a fine-tuned or GRPO adapter served next to the base
                   anthropic:claude-haiku-5-5  Claude, if ANTHROPIC_API_KEY is a secret you have
                   openai:gpt-5.5-mini         OpenAI, if OPENAI_API_KEY is
    BRAINS     every brain `compare` (or `ask --brain`) may use, comma-separated. A task only gets the
               secrets of the providers named here, so list the API brains you intend to run.
    APP_NAME   the vLLM app `vllm` means (from the serving tutorial's config)
    THINKING   `1` lets Qwen think before each tool call; off by default (faster, measurably about as good)
    API_KEY    the secret holding the vLLM endpoint's bearer token, if the app was deployed with one

Runs anywhere the serving tutorial's app is reachable: the Union demo cluster or a devbox.
"""

from __future__ import annotations

import os

import flyte
from dotenv import load_dotenv

load_dotenv()

BRAIN = os.getenv("BRAIN", "vllm")
BRAINS = [b.strip() for b in os.getenv("BRAINS", BRAIN).split(",") if b.strip()]
if BRAIN not in BRAINS:
    BRAINS.insert(0, BRAIN)
APP_NAME = os.getenv("APP_NAME", "qwen35-4b-vllm")
MODEL_ID = os.getenv("MODEL_ID", "qwen3.5-4b")
THINKING = os.getenv("THINKING", "0") == "1"
API_KEY = os.getenv("API_KEY", "")

PROPAGATED = {"BRAIN": BRAIN, "BRAINS": ",".join(BRAINS), "APP_NAME": APP_NAME, "MODEL_ID": MODEL_ID, "THINKING": "1" if THINKING else "0", "API_KEY": API_KEY, "LLM_BASE_URL": os.getenv("LLM_BASE_URL", "")}

PROVIDER_SECRETS = {
    "anthropic": flyte.Secret(key=os.getenv("ANTHROPIC_SECRET", "ANTHROPIC_API_KEY"), as_env_var="ANTHROPIC_API_KEY"),
    "openai": flyte.Secret(key=os.getenv("OPENAI_SECRET", "OPENAI_API_KEY"), as_env_var="OPENAI_API_KEY"),
}
SECRETS = [flyte.Secret(key=API_KEY, as_env_var="VLLM_API_KEY")] if API_KEY else []
# The secrets of every provider in BRAINS, so one `compare` run can pit several brains against each other.
# (A task that asks for a secret the platform does not have will not start, which is why this is opt-in.)
ALL_SECRETS = SECRETS + [PROVIDER_SECRETS[p] for p in ("anthropic", "openai") if any(b.startswith(p + ":") for b in BRAINS)]


def endpoint_for(app_name: str = APP_NAME) -> str:
    """The OpenAI-compatible base URL of the vLLM app, from wherever this code runs (see the serving tutorial)."""
    from urllib.parse import urlparse

    override = os.getenv("LLM_BASE_URL", "")
    if override:
        return override.rstrip("/").removesuffix("/v1") + "/v1"
    from flyte.app._app_environment import INTERNAL_APP_ENDPOINT_PATTERN_ENV_VAR

    pattern = os.getenv(INTERNAL_APP_ENDPOINT_PATTERN_ENV_VAR)
    if pattern:
        return pattern.format(app_fqdn=app_name).rstrip("/") + "/v1"
    import flyte.remote

    endpoint = flyte.remote.App.get(app_name).endpoint
    host = urlparse(endpoint).hostname or ""
    if host.endswith(".localhost") and os.getenv("KUBERNETES_SERVICE_HOST"):
        endpoint = f"http://{host.removesuffix('.localhost')}.flyte.svc.cluster.local"
    return endpoint.rstrip("/") + "/v1"
