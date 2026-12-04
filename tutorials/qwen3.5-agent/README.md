# An agent on the model you serve, with an eval that makes brains comparable

A SQL analyst agent: the brain is the Qwen3.5-4B endpoint from the serving tutorial, the tools
are Flyte tasks over a SQLite database, and the eval is sixteen questions with gold answers
computed from the database. Swapping the brain for a fine-tuned adapter, a GRPO policy or a
frontier API is one string, and the difference is a number.

```bash
flyte run agent.py ask --question "Which artist has the most albums?"
flyte run agent.py evaluate                                             # 16 questions, scored, with cost
BRAINS=vllm,anthropic:claude-haiku-5-5 flyte run agent.py compare       # brains side by side
```

This is leg 4 of the [model-drop template](../MODEL_DROP.md).

<a target="_blank" href="https://colab.research.google.com/github/unionai/workshops/blob/main/tutorials/qwen3.5-agent/qwen3.5-agent-tutorial.ipynb">
  <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/>
</a>

## Results

Measured on the Union demo cluster (2026-10-31), the served Qwen3.5-4B from the serving tutorial (one L40S,
vLLM) and Claude Haiku 5.5 over the API, sixteen questions, four at a time, run `compare`
`ur8xqcr9lltwz7mcx7sb` (an earlier pass, `u7bdn27skpmkbx4xwzph`, had Qwen at 16/16 both ways):

| Brain | Correct | Tool calls / question | Seconds / question | Output tokens / question |
|---|---|---|---|---|
| Qwen3.5-4B, thinking off | **16 / 16** | 1.1 | 14.6 | 74 |
| Qwen3.5-4B, thinking on | 15 / 16 | 1.2 | 17.3 | 232 |
| Claude Haiku 5.5 | 15 / 16 | 1.0 | 9.4 | 132 |

A 4B model you serve yourself matches a frontier API on this task, in about one tool call per
question. Thinking did not help here: it costs three times the tokens and did not add a correct
answer, which is the point of measuring it rather than defaulting to it. Seconds per question
are dominated by Flyte scheduling the tool task and the `ask` task, not by the model; the
serving tutorial's benchmark has the model's own latency.

The first `compare` run scored Claude 0/16 with a connection error on every question. The cause
was not the API: the task had never been given the `ANTHROPIC_API_KEY` secret, because only the
default brain's provider was mounted. That is why `BRAINS` exists (below), and why an error
column sits in the table.

## How it works

**The loop.** `create_react_agent` from LangGraph: the model gets the schema and the question,
picks a tool, the tool runs, the result goes back, until the model answers. Three tools:
`list_tables`, `describe_table`, `run_sql` (read-only, 50 rows max). Each is a Flyte task, so
every call the model makes is a child action in the run graph with its inputs, outputs and logs,
and a failed query is a visible red box rather than a line in a trace.

**The brain is an endpoint.** `BRAIN=vllm` talks to the serving tutorial's app through
`ChatOpenAI` with Qwen's tool-call parser doing the OpenAI translation on the server. `BRAIN=
vllm:qwen3.5-4b-support` or `vllm:qwen3.5-4b-math` uses an adapter the fine-tuning or RL
tutorial served next to the base. `BRAIN=anthropic:<model>` or `openai:<model>` uses an API with
the matching secret. The agent's code does not change.

**Thinking is a knob, and a measured one.** `THINKING=1` lets Qwen think before each tool call.
`compare` runs every vLLM brain both ways, so the trade (tokens and seconds against correctness)
is on the chart rather than assumed.

**The eval.** Sixteen questions whose gold answers were computed by running SQL against Chinook
v1.4.5, scored by a function (numbers within 0.01, names as substrings). `evaluate` fans them out
four at a time; its report has the accuracy next to tool calls per question, seconds per
question and output tokens per question, because a brain that is right in one call at 3 seconds
and one that is right in four calls at 20 seconds are different products. `compare` puts several
brains in one table and three charts.

## Files

| File | What it does |
|---|---|
| `config.py` | `BRAIN`, `BRAINS`, `APP_NAME`, `MODEL_ID`, `THINKING`, optional `API_KEY`; the secrets each provider needs; `endpoint_for()` |
| `tools.py` | `list_tables`, `schema`, `describe_table`, `run_sql`: read-only SQLite tasks over Chinook |
| `agent.py` | The ReAct loop, `ask`, `evaluate`, `compare`, the question set and the scorer |
| `report_helpers.py` | Report CSS and SVG charts |
| `qwen3.5-agent-tutorial.ipynb` | The same steps as a notebook |

## Setup

**No accelerator needed here.** The model is an endpoint. The agent runs on Colab's CPU runtime, on
any devbox including `flyte start devbox --apple-silicon`, or on the cluster.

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
cd workshops/tutorials/qwen3.5-agent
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

Deploy the serving tutorial's app first (`python ../qwen3.5-serving/serve.py`); `APP_NAME` here matches
its default. If it was deployed with a token, set the same `API_KEY=<secret name>` in `.env`. For other brains,
`ANTHROPIC_API_KEY` / `OPENAI_API_KEY` secrets, or `ANTHROPIC_SECRET` / `OPENAI_SECRET` naming ones you already have.
</details>

<details>
<summary><b>Devbox on your machine</b></summary>

A devbox is a Flyte control plane in one container. Workloads that ask for a GPU use the
machine's own:

```bash
flyte start devbox --gpu            # an NVIDIA machine; `flyte start devbox` for CPU only
flyte create config --devbox        # writes .flyte/config.yaml pointing at localhost:30080
```

This tutorial needs no GPU, so any devbox works, including an Apple Silicon one: `flyte start devbox`.
Point it at the model with `LLM_BASE_URL=https://<app-host>` in `.env` (a cluster endpoint, or a vLLM app on a GPU
devbox on the same machine). API-key brains: `flyte create secret ANTHROPIC_API_KEY --value ...` against the devbox.
</details>

<details>
<summary><b>No cluster: <code>--local</code></b></summary>

No cluster at all: the agent and its tools run in your Python against any OpenAI-compatible endpoint.

```bash
LLM_BASE_URL=https://<app-host> flyte run --local agent.py evaluate
BRAIN=anthropic:claude-haiku-5-5 ANTHROPIC_API_KEY=sk-ant-... flyte run --local agent.py evaluate
```

This is also how the Colab notebook runs. Tool calls stop being child actions in a run graph and
become plain function calls; the eval numbers are the same.
</details>

## Run

```bash
flyte run tools.py run_sql --query "SELECT COUNT(*) FROM Customer"   # the tools, no model anywhere
flyte run agent.py ask --question "How many customers are from Brazil?"
flyte run agent.py evaluate
THINKING=1 flyte run agent.py evaluate
BRAIN=vllm:qwen3.5-4b-math flyte run agent.py evaluate                # a served adapter
flyte run agent.py compare --brains '["vllm", "anthropic:claude-haiku-5-5"]'
```

## Union or open-source Flyte

Nothing here needs Union: the agent talks to an endpoint, and the tools are plain tasks. On Union
the run graph shows each tool call as a child action with its own report, which open-source Flyte
shows too; the difference is only where the served adapters came from (artifacts vs run outputs),
and the agent does not care.

## Things to know

- **The schema is given, not discovered.** A small model does far better when the tables are in
  the system prompt and it only has to write the query; `describe_table` stays available for the
  columns it is unsure of.
- **Tool-call parsing happens on the server.** vLLM's `--tool-call-parser qwen3_coder` (set in
  the serving tutorial) is what makes `ChatOpenAI` see tool calls instead of text. A model family
  with a different parser changes the serving flags, not this agent.
- **`recursion_limit` caps a runaway loop at 12 tool calls.** The question is marked wrong, the
  error is on the row, and the run stays green.
- **Gold answers are facts, not opinions.** When you add a question, compute its answer with SQL
  and keep the query in the commit message. A judged eval is for replies; an agent that
  queries a database earns an exact one.
