"""The fork demo: a panel with a real bug in it, on purpose (README, "Fix a bug and fork the run").

`ml_engineer_agent --bug_demo` adds a "What the agent cost" panel to the decision report,
and this function renders it. It has a one-character bug, the kind that slips through
review, and it runs after the expensive part: the evals, the fine-tunes, the promotion and
the deployment test have all finished when it raises. So the run fails at the very end.

The fix is a code change, not a retry: a retry runs the same code and fails the same way.
Fix the line, then fork the failed run with your code:

    flyte fork <run name> ml_engineer.py ml_engineer_agent

With `--bug_demo` the agent runs in a child action of its own (`engineer_run`), which succeeded
in the failed run: the fork recovers it whole (RECOVERED in the run graph: no model calls, no
GPU jobs, no deploy), and only the root, which renders the report, runs again. Or fork it from
the run's page in the UI.

To put the bug back for the next demo: `git checkout bug_demo.py`.
"""

from __future__ import annotations

from llm import cost_usd


def cost_html(result: dict) -> str:
    """What the agent's own model calls cost, at list price, next to what it built."""
    stats = result["stats"]
    usd = cost_usd(result["model"], stats["input_tokens"], stats["output_token"])
    price = "no list price for this model" if usd is None else f"${usd:.2f} at list price"
    return (
        "<h3>What the agent cost</h3>"
        f"<p>{stats['model_turns']} model turns, {stats['input_tokens']:,} tokens in and "
        f"{stats['output_tokens']:,} out: <b>{price}</b>, for {stats['tool_calls']} tool calls "
        f"in {stats['seconds']:.0f} s.</p>"
    )
