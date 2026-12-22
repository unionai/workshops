"""The model factory: one string picks which model the agents think with.

    anthropic:claude-haiku-4-5              Claude, via the Anthropic API (the default: fast and cheap)
    anthropic:claude-opus-5                 the big Claude, for the bake-off in step 6
    gemini:gemini-2.5-flash                 Gemini, ADK's native model (needs GOOGLE_API_KEY)
    openai:gpt-4.1                          OpenAI, if you have a key
    vllm:qwen3-8b                           a model you serve yourself: a Union vLLM app, or
                                            `serve_model_apple.py` on a Mac's GPU
    vllm:qwen3-8b@https://host/v1           same, with the endpoint spelled out

ADK speaks Gemini natively: a Gemini model is just its name. Everything else goes through
ADK's `LiteLlm` wrapper, which turns ADK's requests into the provider's API and back. The
agents in this tutorial take whatever `adk_model()` returns and do not care which.
"""

from __future__ import annotations

import os

DEFAULT_MODEL = os.environ.get("AGENT_MODEL", "anthropic:claude-haiku-4-5")


def _reach(url: str) -> str:
    """A devbox app's public `*.localhost` URL, seen from inside a pod, is its in-cluster service name."""
    from urllib.parse import urlparse

    host = urlparse(url).hostname or ""
    if host.endswith(".localhost") and os.environ.get("KUBERNETES_SERVICE_HOST"):
        return f"http://{host.removesuffix('.localhost')}.flyte.svc.cluster.local" + (
            urlparse(url).path or ""
        )
    return url


def adk_model(spec: str | None = None):
    """An ADK model for `spec`: a Gemini model name, or a `LiteLlm` for any other provider."""
    spec = spec or DEFAULT_MODEL
    provider, _, rest = spec.partition(":")

    if provider == "gemini":
        return rest  # ADK resolves Gemini names itself and reads GOOGLE_API_KEY

    from google.adk.models.lite_llm import LiteLlm

    if provider == "anthropic":
        return LiteLlm(model=f"anthropic/{rest}", max_tokens=4096)

    if provider == "openai":
        return LiteLlm(model=f"openai/{rest}")

    if provider == "vllm":
        model_id, _, base_url = rest.partition("@")
        base_url = base_url or os.environ.get("VLLM_BASE_URL", "")
        if not base_url:
            raise ValueError(
                f"{spec!r} needs an endpoint: either vllm:<model>@<url>/v1 or VLLM_BASE_URL in the environment. "
                "Deploy one with `python serve_model.py` (a Union GPU) or `python serve_model_apple.py` (a Mac)."
            )
        # An OpenAI-compatible server: LiteLLM's openai/ provider with our base URL.
        return LiteLlm(
            model=f"openai/{model_id}",
            api_base=_reach(base_url),
            api_key=os.environ.get("VLLM_API_KEY", "not-needed"),
            temperature=0,
            max_tokens=2048,
            # Qwen3 thinks by default. An agent that thinks for 40 seconds before each
            # tool call is not what we want here; tool calling works fine without it.
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

    raise ValueError(
        f"unknown model spec {spec!r}; use gemini:<model>, anthropic:<model>, openai:<model> or vllm:<model>[@url]"
    )


# List prices per million tokens (input, output), for the cost tiles. Approximate; edit freely.
PRICES_PER_M = {
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "gemini-2.5-flash": (0.3, 2.5),
    "gemini-2.5-flash-lite": (0.1, 0.4),
    "gemini-2.5-pro": (1.25, 10.0),
    "gpt-4.1": (2.0, 8.0),
    "gpt-4.1-mini": (0.4, 1.6),
    "gpt-4.1-nano": (0.1, 0.4),
}


def cost_usd(spec: str | None, input_tokens: int, output_tokens: int) -> float | None:
    """What those tokens cost at list price, or None for a model we do not have a price for."""
    name = short_name(spec)
    if name not in PRICES_PER_M:
        return None
    pin, pout = PRICES_PER_M[name]
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout


def short_name(spec: str | None = None) -> str:
    """`anthropic:claude-opus-5` -> `claude-opus-5`, for labels."""
    spec = spec or DEFAULT_MODEL
    return spec.split(":", 1)[-1].split("@", 1)[0]


def transformers_llm(path: str, name: str = "local"):
    """An ADK model that generates in-process with `transformers`: step 8's responder in a run with no app.

    Text in, text out, greedy, no tools: enough for the responder, which only writes. On a
    platform the same weights are served by the responder app instead (serve_responder.py).
    """
    import asyncio

    from google.adk.models import BaseLlm
    from google.adk.models.llm_response import LlmResponse
    from google.genai import types

    from factory import device
    from rl_responder import _load

    dev = device()
    tok, model = _load(path, dev)
    lock = asyncio.Lock()  # one model, one GPU: drafts take turns

    def _text(content) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        return "".join(p.text or "" for p in (content.parts or []))

    def _generate(msgs: list[dict]) -> tuple[str, int, int]:
        import torch

        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        out = g[0, enc["input_ids"].shape[1] :]
        return tok.decode(out, skip_special_tokens=True).strip(), int(enc["input_ids"].shape[1]), int(out.shape[0])

    class TransformersLlm(BaseLlm):
        async def generate_content_async(self, llm_request, stream: bool = False):
            msgs = [{"role": "system", "content": _text(llm_request.config.system_instruction)}]
            for c in llm_request.contents or []:
                msgs.append({"role": "assistant" if c.role == "model" else "user", "content": _text(c)})
            async with lock:
                text, n_in, n_out = await asyncio.to_thread(_generate, msgs)
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
                usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=n_in, candidates_token_count=n_out),
            )

    return TransformersLlm(model=name)
