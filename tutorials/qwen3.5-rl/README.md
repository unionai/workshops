# RL post-training: GRPO on competition math with Qwen3.5-4B

Teach the model to be right more often under a token budget, with no labels beyond the final
answer. The reward is a function (is the boxed answer equivalent to the gold?), the held-out
number is a published slice of a public benchmark, and the live report shows the policy
improving while it trains.

```bash
flyte run workflow.py baseline     # the untouched model on MATH-500 (levels 1-3), greedy, 384 tokens
flyte run workflow.py pipeline     # data -> GRPO with a LoRA adapter -> base vs policy on held-out
python serve.py                    # the policy, served next to the base on vLLM
```

This is leg 3 of the [model-drop template](../MODEL_DROP.md). The reward comes from the RL
entries in the rotation in [`IDEAS.md`](../IDEAS.md); swapping it means replacing `mathtask.py`.

<a target="_blank" href="https://colab.research.google.com/github/unionai/workshops/blob/main/tutorials/qwen3.5-rl/qwen3.5-rl-tutorial.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
</a>

## Results

Measured on the Union demo cluster (2026-10-31), one L40S, defaults everywhere: 120 MATH training problems
at levels 1-3, 8 attempts of at most 384 tokens per problem, thinking off, LoRA rank 32 on every linear
layer (65M trainable, 1.5%), 120 held-out MATH-500 problems. Run `pipeline` `upvqg8t57fz6qlb5qxkw`
(baseline `utwfbdhrnxqd99z9qp4m`); published as artifact `qwen3.5-4b-math` `v1793410494`.

| | Base | After GRPO |
|---|---|---|
| Held-out MATH-500 solved (greedy, 384-token budget) | 62.5% | **67.5%** (+5.0) |
| Boxed an answer at all | 72.5% | 80.8% |
| Fixed / regressed | | 11 / 5 |
| Live probe, 40 held-out problems, step 0 → end | 70.0% | 82.5% |
| Sampled training reward, first 10 groups → last 10 | 33.8% | 70.0% |
| Train time / peak VRAM / attempts scored | | 68 min / 12.8 GiB / 960 |

Served next to the base with `serve.py` (app `qwen35-4b-math-vllm`, model names `qwen3.5-4b` and
`qwen3.5-4b-math`, the adapter mounted from its `vllm/` copy): on seven ad-hoc problems at temperature 0 the
policy and the base reached the same seven answers by different routes, the policy usually shorter (999's
largest prime factor in 171 tokens against the base's 355). The first deployment served the PEFT adapter as
saved and was a silent no-op (byte-identical to the base on every problem); the fine-tuning README has the
cause and the fix, and the lesson is to compare base and adapter names on the same prompt before calling an
adapter "served".

What moved is mostly the format: a quarter of the base's attempts never reach a `\boxed{}` within the
budget, and GRPO's format reward plus the correctness reward teach it to get there, so the solve rate
follows the boxed rate up. The three numbers disagree in the direction the README promised: the sampled
training reward (33.8 → 70.0) overstates, the live probe on a 40-problem tail (70.0 → 82.5) is noisier
than the 120-problem evaluate, and the evaluate number (+5.0, with 5 regressions against 11 fixes) is
the one to quote. One pass of 120 problems is a short run; `--epochs 2` or `--train_samples 240` is
the first thing to try for more.

## What GRPO does here

For each training problem the trainer samples a group of 8 attempts at temperature 1.0, scores
each with the reward, and pushes the policy toward the attempts that scored above their group's
mean and away from the ones below it. No critic, no reward model; the group is the baseline. A
KL leash (`beta`) keeps the policy near the untouched model, and with a LoRA adapter the
reference pass is free: PEFT disables the adapter for it.

Two reward functions, both in `mathtask.py`: **correctness**, 1.0 if the last `\boxed{}` in the
attempt is equivalent to the gold under [math-verify](https://github.com/huggingface/Math-Verify)
(so `\frac{1}{2}`, `0.5` and `1/2` agree), and **format**, 0.2 for boxing an answer at all. The
format reward exists so a policy that reasons well but forgets to box gets a gradient toward
boxing.

**The budget is the point.** Thinking is off (`enable_thinking: False` in the chat template) and
attempts are capped at 384 tokens, so the model cannot buy accuracy with a 4,000-token monologue.
What it learns under the cap is to reach a boxed answer, and to be right more often when it does.
Lift it to see the model's full reasoning accuracy; the point here is what RL changes at fixed
cost.

## How the measurement works

Three numbers, in order of trust:

1. **The held-out probe.** Every 30 steps the current adapter greedily solves 40 MATH-500
   problems it never trains on, and the result is charted live in the `train` report. Step 0 is
   the base model (a freshly initialised LoRA is a no-op).
2. **`evaluate`**: base vs policy on 120 MATH-500 problems at levels 1–3, greedy, same budget,
   same task, with a per-subject breakdown and a fixed/regressed count.
3. **The sampled training reward.** Measured at temperature 1.0 while the policy is changing,
   so it understates the gain. It is on the report because it is what the trainer sees, not
   because it is the result.

[MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) is a fixed slice of the MATH
test set that other papers report on, so the before/after here is reproducible by someone else.
Training problems come from the MATH train split at the same levels; the two never overlap.

**Reports.** `train` charts the held-out probe, the sampled correct and boxed rates, attempt
length and the GRPO loss, live; `evaluate` shows the overall and per-subject bars and ten
problems side by side; `pipeline` rolls them up.

## Files

| File | What it does |
|---|---|
| `config.py` | `MODEL`, `GPU`; pod shapes; pip pins; the two task environments |
| `mathtask.py` | The task: prompt, boxed-answer extraction, math-verify scoring, the two rewards, LoRA target discovery. Swap this for a different reward |
| `workflow.py` | `prepare_data` → `train` (GRPO + probe) → `evaluate`; `pipeline`, `baseline` |
| `serve.py` | vLLM with the GRPO adapter from a pipeline run, as `qwen3.5-4b-math` |
| `report_helpers.py` | Report CSS and SVG charts |
| `qwen3.5-rl-tutorial.ipynb` | The same steps as a notebook |

## Setup

**Attach an accelerator first.** GRPO samples 8 attempts per problem before every update:

| Where | What to do | What runs |
|---|---|---|
| Union cluster | nothing; `GPU=L40s` is the default | everything |
| NVIDIA machine | `flyte start devbox --gpu` | everything on 48 GB; on 24 GB pass `--num_generations 4 --batch_size 4 --max_completion_length 256` |
| Apple Silicon Mac | `flyte start devbox --apple-silicon`, then `GPU=apple` | `baseline` and `evaluate`; training there is slow and not the recommended path |
| Colab | Runtime → Change runtime type → a GPU, then the `--local` cells | `baseline` on a T4; training with the 24 GB flags, slowly |

Three ways to run it; pick one. The `flyte run` commands below are the same on a Union cluster
and on a devbox; `flyte run --local` runs a task in your own Python with no cluster at all.

| | Union cluster | Devbox (your machine) | No cluster (`--local`) |
|---|---|---|---|
| What runs the work | the cluster's GPUs | a Docker container on your machine, your GPU | your Python process, your GPU if torch finds one |
| Needs | Python 3.10+, `uv`, a browser sign-in | Python 3.10+, `uv`, Docker running | Python 3.10+, `uv` |
| GPU legs (serve, fine-tune, RL) | yes | yes, with an NVIDIA GPU (`--gpu`) | fine-tune and RL only, if you have a CUDA GPU |
| Reports, run graph, retries, cache | yes | yes | no: plain Python, printed output |

In every case, start here:

```bash
git clone https://github.com/unionai/workshops
cd workshops/tutorials/qwen3.5-rl
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
flyte --version          # 2.12 or newer
```

<details>
<summary><b>Union cluster</b></summary>

```bash
flyte create config --endpoint dns:///<your-union-host> --project flytesnacks --domain development --builder remote
flyte get project         # opens a browser sign-in the first time
```

Nothing else: the model and both datasets are ungated.
</details>

<details>
<summary><b>Devbox on your machine</b></summary>

A devbox is a Flyte control plane in one container. Workloads that ask for a GPU use the
machine's own:

```bash
flyte start devbox --gpu               # an NVIDIA machine
flyte start devbox --apple-silicon     # an Apple Silicon Mac
flyte create config --devbox           # writes .flyte/config.yaml pointing at localhost:30080
echo "GPU=apple" >> .env               # Mac only
flyte run workflow.py baseline --num_eval_examples 40
```

On a 24 GB NVIDIA card pass `--num_generations 4 --batch_size 4 --max_completion_length 256` to
`pipeline`. On the Mac, `baseline` and `evaluate` run on the GPU (`mps`); GRPO training runs too but
on the pure-PyTorch DeltaNet fallback with HF generation, which is slow enough that the cluster is the
path for the training leg.
</details>

<details>
<summary><b>No cluster: <code>--local</code></b></summary>

The same pipeline in your Python, on whatever GPU torch finds:

```bash
uv pip install -r requirements-local.txt
flyte run --local workflow.py baseline --num_eval_examples 20
flyte run --local workflow.py pipeline --train_samples 20 --probe_every 5 --num_eval_examples 20
```

Verified paths are the cluster and the devbox; `--local` needs a CUDA GPU with 24 GB or more and the
flags above. No reports without a Flyte deployment; the probe and the final numbers print.
</details>

## Run

```bash
flyte run workflow.py baseline                           # ~10 min
flyte run workflow.py pipeline                           # 120 problems, 8 attempts each: about an hour on an L40S
flyte run workflow.py pipeline --train_samples 40 --probe_every 10 --num_eval_examples 40   # a short first run
flyte run workflow.py pipeline --max_level 5             # harder problems; expect a lower base and a slower climb
python serve.py --run <run name>
```

### Parameters

| Flag | Default | Notes |
|---|---|---|
| `--train_samples` | 120 | problems; one optimizer step per problem at the default batch |
| `--num_generations` | 8 | the group size; `batch_size * grad_accum` must be a multiple |
| `--max_completion_length` | 384 | the budget, for training and for every evaluation |
| `--max_level` | 3 | MATH levels 1–`max_level` for train and eval |
| `--beta` | 0.005 | the KL leash |
| `--lr` | 1e-5 | |
| `--probe_every` / `--probe_problems` | 30 / 40 | the live held-out curve |
| `--num_eval_examples` | 120 | MATH-500 problems scored by `evaluate` |

## Union or open-source Flyte

Everything here runs on open-source Flyte. On Union, `pipeline` also publishes the adapter as a
version of the `qwen3.5-4b-math` model artifact with the before/after solve rates on its card, and
`serve.py --artifact` binds the app to it by name. Detected at run time; `ARTIFACTS=0` forces the
fallback.

## Things to know

- **Watch the probe, not the loss.** GRPO loss is near zero by construction and says little; the
  held-out greedy curve is the signal.
- **Attempt length will move.** Under a budget with a format reward the policy usually gets
  shorter and boxes more. If length climbs toward the cap, raise the format reward or lower the
  temperature of your expectations.
- **Fixed and regressed both matter.** A +5 point lift that fixes 12 and breaks 6 is a different
  policy from one that fixes 6 and breaks 0; `evaluate` reports both.
- **The same recipe is the other tutorials' GRPO.** `nemotron-fine-tuning-grpo` (Countdown) and
  `llm-fine-tuning-grpo-code` (MBPP with a sandbox) are the same `train` task with a different
  task module.
