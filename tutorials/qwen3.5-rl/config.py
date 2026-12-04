"""The knobs. Change MODEL for a new model; swap mathtask.py for a different reward.

    MODEL     the Hugging Face repo to post-train
    GPU       where the GPU tasks run: L40s (default) or A100 on a cluster, apple on an Apple Silicon devbox
    ARTIFACTS publish the adapter to Union's artifact registry when there is one (default on; harmless on OSS Flyte)

GRPO is generation-heavy: every step samples a group of attempts per problem before it scores
them, so training targets a 48 GB CUDA card. `baseline` and `evaluate` also run on an Apple
Silicon devbox (`flyte start devbox --apple-silicon`, then `GPU=apple`).
"""

from __future__ import annotations

import os

import flyte
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("MODEL", "Qwen/Qwen3.5-4B")
MODEL_ID = os.getenv("MODEL_ID", "qwen3.5-4b")
GPU = os.getenv("GPU", "L40s")

# Union's artifact registry (model cards, versions, lineage) is used when it is there and skipped
# when it is not, so everything runs on open-source Flyte too. ARTIFACTS=0 forces it off.
ARTIFACTS = os.getenv("ARTIFACTS", "1") not in ("0", "false", "no")

SHAPES = {
    "L40s": flyte.Resources(cpu=6, memory="32Gi", gpu="L40s:1", disk="100Gi", shm="8Gi"),
    "A100": flyte.Resources(cpu=8, memory="64Gi", gpu="A100:1", disk="100Gi", shm="8Gi"),
    "apple": flyte.Resources(cpu=2, memory="4Gi", gpu="AppleSilicon"),  # runs natively on the Mac; the pod is a placeholder, so keep it small
}
if GPU not in SHAPES:
    raise ValueError(f"GPU={GPU!r}; choose one of {list(SHAPES)}")

# The fused Gated DeltaNet kernels are CUDA-only and left out of an Apple Silicon image.
TRAIN_PIP = (
    "torch>=2.6",
    "transformers>=5.16.1,<5.23",
    "peft>=0.20.0,<0.22",
    "trl>=1.12.0,<1.18",
    "math-verify>=0.8",  # answer equivalence: \\frac{1}{2} == 0.5 == 1/2
    "datasets>=3.0.0",
    "accelerate>=0.34.0",
    "requests",  # GRPOTrainer imports its vLLM client even when vLLM is off
    "markdown",
    "python-dotenv",
) + (() if GPU == "apple" else ("flash-linear-attention>=0.5",))

PROPAGATED = {"MODEL": MODEL, "MODEL_ID": MODEL_ID, "GPU": GPU, "ARTIFACTS": "1" if ARTIFACTS else "0"}

gpu_env = flyte.TaskEnvironment(
    name="qwen35-rl-gpu",
    image=flyte.Image.from_debian_base(python_version=(3, 12)).with_pip_packages(*TRAIN_PIP),
    resources=SHAPES[GPU],
    env_vars={**PROPAGATED, "HF_HUB_ENABLE_HF_TRANSFER": "0", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
)

cpu_env = flyte.TaskEnvironment(
    name="qwen35-rl-cpu",
    image=flyte.Image.from_debian_base(python_version=(3, 12)).with_pip_packages("datasets>=3.0.0", "math-verify>=0.8", "safetensors", "numpy", "markdown", "python-dotenv"),
    resources=flyte.Resources(cpu=2, memory="8Gi", disk="32Gi"),
    env_vars=PROPAGATED,
    depends_on=[gpu_env],
)
