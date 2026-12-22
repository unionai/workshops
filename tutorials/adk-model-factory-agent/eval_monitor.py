"""Evals across runs: a task that reads what earlier runs measured and puts it in one report.

Every run in this tutorial already keeps its numbers: the engineer's runs return their tool log
(every eval it ran, with accuracy and latency), the support agent's runs return its production
stats, step 8 and 9 return the responder's pass rates. They are task outputs, stored by the
platform, so a task can read them back with `flyte.remote` and compare them. Nothing is re-run and
nothing new is logged: this is monitoring built from the runs you have already made.

    flyte run eval_monitor.py compare_evals                    # the latest runs of every kind
    flyte run eval_monitor.py compare_evals --last 5
    flyte run eval_monitor.py compare_evals --runs '["ut57wh7b4v5kngx489hv", "u4qzmfndzzjb8lsftwm8"]'

The report has four parts: every router eval from every engineer run on one accuracy/latency
chart; the same models run by run, to see how stable a number is; the support agent's own health
over time (the production view); and the responder's pass rates next to the API model's.
Cluster only: a local run has no run history to read.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from datetime import datetime

import flyte
import flyte.report

from config import agent_env
from report import CSS, GRID, INK, MUTED, _esc, _measurements, _responder_measurements

# The task names to read, newest first. The old names cover runs made before the drafter was
# renamed to the responder; their outputs are read the same way.
ENGINEER_TASKS = (
    "adk-factory-agent.ml_engineer_agent",
    "adk-factory-agent.ml_engineer_router_and_responder",
    "adk-factory-agent.ml_engineer_router_and_drafter",
)
SUPPORT_TASK = "adk-factory-agent.agent_handle_tickets"

# Categorical slots 1-3 of the reference palette: the three that stay apart for every pair,
# which a scatter needs (validated: CVD ΔE ≥ 12.6, normal ≥ 23). Each also has its own marker
# shape, and every value is in a table below, because two of them are under 3:1 on white.
KINDS = {
    "base model": ("#257de0", "circle"),
    "fine-tuned": ("#f47230", "square"),
    "API model (support agent)": ("#00b894", "diamond"),
}
# Blue sequential ramp, 100 -> 700, for the run-by-run grid.
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


# ── Reading the runs ─────────────────────────────────────────────────────────


def _model_key(m: dict) -> str:
    """`artifact:adk-ticket-router-qwen2.5-1.5b-ft@v1-3ep-...` -> `qwen2.5-1.5b-ft`, a path -> its folder name."""
    name = m["model"]
    if name.startswith("artifact:") or "ticket-router-" in name:
        return re.sub(r"^(artifact:)?(.*-)?ticket-router-", "", name.split("@")[0])
    return name.rstrip("/").rsplit("/", 1)[-1]


def _started(run) -> datetime | None:
    ts = getattr(run.pb2.action.status, "start_time", None)
    return ts.ToDatetime() if ts is not None and ts.seconds else None


async def _outputs(run) -> dict | None:
    try:
        o = await asyncio.to_thread(run.outputs)
    except Exception as e:  # noqa: BLE001  (outputs cleaned up, or a run with none)
        print(f"skipping {run.name}: {type(e).__name__}: {str(e)[:80]}")
        return None
    o = o[0] if isinstance(o, (list, tuple)) else getattr(o, "o0", o)
    if not isinstance(o, dict):
        return None
    # Runs from before the rename call the responder the drafter; read them the same way.
    return json.loads(json.dumps(o).replace("drafter", "responder"))


async def collect(runs: list[str], last: int) -> dict:
    """Every run to compare, with its outputs: named runs if given, else the latest of each kind."""
    from flyte.remote import Run

    await flyte.init_in_cluster.aio()
    if runs:
        found = [await asyncio.to_thread(Run.get, n) for n in runs]
    else:
        found = []
        for task_name in (*ENGINEER_TASKS, SUPPORT_TASK):
            try:
                found += [
                    r
                    async for r in Run.listall.aio(
                        task_name=task_name, in_phase=("SUCCEEDED",), sort_by=("created_at", "desc"), limit=last
                    )
                ]
            except Exception as e:  # noqa: BLE001  (a task that was never registered here)
                print(f"no runs of {task_name}: {type(e).__name__}")
    outs = await asyncio.gather(*(_outputs(r) for r in found))
    engineer, support = [], []
    for r, o in zip(found, outs):
        if not o:
            continue
        row = {"run": r.name, "url": r.url, "started": _started(r), "out": o}
        if "tool_log" in o:
            engineer.append(row)
        elif "routing_accuracy" in o:
            support.append(row)
    key = lambda x: x["started"] or datetime.min  # noqa: E731
    return {"engineer": sorted(engineer, key=key), "support": sorted(support, key=key)}


# ── Charts ───────────────────────────────────────────────────────────────────


def _marker(shape: str, x: float, y: float, color: str, tip: str = "", cls: str = "") -> str:
    ring = 'stroke="#fff" stroke-width="2"'  # a surface ring where marks overlap
    if shape == "square":
        m = f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" rx="1.5" fill="{color}" {ring}/>'
    elif shape == "diamond":
        m = f'<path d="M{x:.1f},{y - 6:.1f} L{x + 6:.1f},{y:.1f} L{x:.1f},{y + 6:.1f} L{x - 6:.1f},{y:.1f} Z" fill="{color}" {ring}/>'
    else:
        m = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}" {ring}/>'
    if not tip:
        return m
    # A hit target bigger than the mark; the native tooltip is the fallback for the card below.
    return f'<g class="{cls}"><title>{_esc(tip)}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="transparent"/>{m}</g>'


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2


def _place_labels(items: list[dict], marks: list[tuple[float, float]], top: float, bottom: float, right: float) -> None:
    """Give each model one label just past its right-most mark, nudged so it covers no other label or mark."""
    gap = 13.0
    boxes = [(x - 6, x + 6, y - 6, y + 6) for x, y in marks]  # x0, x1, y0, y1 of what a label must not cover

    def clear(x0: float, x1: float, y: float) -> bool:
        return all(x1 < a or x0 > b or y + 3 < c or y - 9 > d for a, b, c, d in boxes)

    for it in sorted(items, key=lambda i: i["y"]):
        wpx = 6.3 * len(it["model"])
        x0, anchor = it["xr"] + 10, "start"
        if x0 + wpx > right:
            x0, anchor = it["xl"] - 10 - wpx, "end"
        base = max(top + 10, it["y"] + 4)
        for dy in (0, gap, -gap, 2 * gap, -2 * gap, 3 * gap):
            y = min(max(base + dy, top + 10), bottom)
            if clear(x0, x0 + wpx, y):
                break
        else:
            y = base
        boxes.append((x0, x0 + wpx, y - 9, y + 3))
        it.update(lx=x0 if anchor == "start" else x0 + wpx, ly=y, anchor=anchor)


def scatter_html(points: list[dict], bar_acc: float = 0.95, bar_ms: float = 150.0) -> str:
    """Accuracy against p50 latency (log scale), one mark per eval, every model labelled once.

    Hovering a mark lights up every eval of that model and shows a card with its numbers; the
    table under the chart holds the same numbers for anyone who can't hover (or tell the colours
    apart). Plain CSS (:has and :hover), no script, so it works inside a Flyte report.
    """
    if not points:
        return '<div class="sub">No engineer runs with evals yet.</div>'
    W, H, L, R, T, B = 900, 380, 52, 16, 14, 40
    w, h = W - L - R, H - T - B
    lo = 10 ** math.floor(math.log10(max(1.0, min(p["ms"] for p in points))))
    hi = 10 ** math.ceil(math.log10(max(p["ms"] for p in points) * 1.05))
    X = lambda ms: L + w * (math.log10(max(ms, lo)) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))  # noqa: E731
    Y = lambda a: T + h * (1 - a)  # noqa: E731

    models: dict[str, dict] = {}
    for p in points:
        models.setdefault(p["model"], {"model": p["model"], "kind": p["kind"], "pts": []})["pts"].append(p)
    for i, m in enumerate(sorted(models.values(), key=lambda m: (-_median([p["acc"] for p in m["pts"]]), m["model"]))):
        accs, mss = [p["acc"] for p in m["pts"]], [p["ms"] for p in m["pts"]]
        m.update(id=f"m{i}", acc=_median(accs), lo=min(accs), hi=max(accs), ms=_median(mss),
                 runs=len({p["run"] for p in m["pts"]}), n=len(m["pts"]),
                 meets=sum(p["acc"] >= bar_acc and p["ms"] <= bar_ms for p in m["pts"]))
        m.update(x=X(m["ms"]), y=Y(m["acc"]), xr=max(X(v) for v in mss), xl=min(X(v) for v in mss))
    _place_labels(list(models.values()), [(X(p["ms"]), Y(p["acc"])) for p in points], T, T + h, L + w)

    css = (
        "<style>"
        ".sc .pt{cursor:pointer}.sc .card{display:none;pointer-events:none}.sc .lbl{transition:opacity .1s}"
        + "".join(
            f".sc:has(.{m['id']}:hover) .pt:not(.{m['id']}),.sc:has(.{m['id']}:hover) .lbl:not(.{m['id']}){{opacity:.18}}"
            f".sc:has(.{m['id']}:hover) .lbl.{m['id']}{{font-weight:600}}"
            for m in models.values()
        )
        + "".join(f".sc:has(.pt.{p['tid']}:hover) .card.{p['tid']}{{display:inline}}" for p in _tag(points))
        + "</style>"
    )
    out = [f'<svg class="sc" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" style="max-width:100%">']
    # The bar: at least bar_acc, at most bar_ms. Recessive, behind everything.
    out.append(f'<rect x="{L}" y="{T}" width="{X(bar_ms) - L:.1f}" height="{Y(bar_acc) - T:.1f}" fill="#eaf3fd"/>')
    for i in range(6):
        a = i / 5
        out.append(f'<line x1="{L}" y1="{Y(a):.1f}" x2="{L + w}" y2="{Y(a):.1f}" stroke="{GRID}"/>')
        out.append(f'<text x="{L - 6}" y="{Y(a) + 4:.1f}" font-size="10" fill="{MUTED}" text-anchor="end">{a:.0%}</text>')
    tick = lo
    while tick <= hi:
        out.append(f'<line x1="{X(tick):.1f}" y1="{T}" x2="{X(tick):.1f}" y2="{T + h}" stroke="{GRID}"/>')
        out.append(f'<text x="{X(tick):.1f}" y="{T + h + 14}" font-size="10" fill="{MUTED}" text-anchor="middle">{tick:g} ms</text>')
        tick *= 10
    out.append(
        f'<text x="{L + w / 2}" y="{H - 6}" font-size="11" fill="{MUTED}" text-anchor="middle">p50 latency per ticket (log scale)</text>'
    )
    for p in points:
        color, shape = KINDS[p["kind"]]
        m = models[p["model"]]
        tip = f"{p['model']} · {p['acc']:.1%} · {p['ms']:.0f} ms · {p['on']} · run {p['run']}"
        out.append(_marker(shape, X(p["ms"]), Y(p["acc"]), color, tip, f"pt {m['id']} {p['tid']}"))
    # One label per model, in ink (never the series colour), with a leader line when nudged away.
    for m in models.values():
        if abs(m["ly"] - 4 - m["y"]) > 6:
            x1 = m["xr"] if m["anchor"] == "start" else m["xl"]
            x2 = m["lx"] - 3 if m["anchor"] == "start" else m["lx"] + 3
            out.append(
                f'<line class="lbl {m["id"]}" x1="{x1:.1f}" y1="{m["y"]:.1f}" x2="{x2:.1f}" y2="{m["ly"] - 4:.1f}" '
                f'stroke="{MUTED}" stroke-width="0.75"/>'
            )
        out.append(
            f'<text class="lbl {m["id"]}" x="{m["lx"]:.1f}" y="{m["ly"]:.1f}" font-size="11" fill="{INK}" stroke="#fff" stroke-width="3" paint-order="stroke" '
            f'text-anchor="{m["anchor"]}">{_esc(m["model"])}</text>'
        )
    # The cards go last so they sit on top of every mark.
    for p in points:
        m = models[p["model"]]
        ok = p["acc"] >= bar_acc and p["ms"] <= bar_ms
        lines = [
            (p["model"], 600),
            (f"{p['kind']} · on {p['on']}", 400),
            (f"accuracy {p['acc']:.1%} · p50 {p['ms']:.0f} ms", 400),
            (("meets the request" if ok else "misses the request: " + ", ".join(
                x for x, bad in ((f"< {bar_acc:.0%}", p["acc"] < bar_acc), (f"> {bar_ms:.0f} ms", p["ms"] > bar_ms)) if bad)), 400),
            (f"run {p['run'][:12]}", 400),
            (f"{m['n']} evals of it in {m['runs']} runs: {m['lo']:.1%} to {m['hi']:.1%}" if m["n"] > 1 else "its only eval in these runs", 400),
        ]
        cw, ch = 12 + 6.4 * max(len(t) for t, _ in lines), 12 + 15 * len(lines)
        x, y = X(p["ms"]) + 14, Y(p["acc"]) - ch / 2
        x = x if x + cw < W else X(p["ms"]) - 14 - cw
        y = min(max(y, 2), H - ch - 2)
        txt = "".join(
            f'<text x="{x + 8:.1f}" y="{y + 18 + 15 * j:.1f}" font-size="11" font-weight="{wt}" fill="{INK}">{_esc(t)}</text>'
            for j, (t, wt) in enumerate(lines)
        )
        out.append(
            f'<g class="card {p["tid"]}"><rect x="{x:.1f}" y="{y:.1f}" width="{cw:.0f}" height="{ch:.0f}" rx="6" '
            f'fill="#fff" stroke="{GRID}" style="filter:drop-shadow(0 2px 6px rgba(0,0,0,.15))"/>{txt}</g>'
        )
    out.append("</svg>")
    legend = "".join(
        f'<span style="margin-right:16px"><svg width="14" height="14">{_marker(s, 7, 7, c)}</svg> {_esc(k)}</span>'
        for k, (c, s) in KINDS.items()
        if any(p["kind"] == k for p in points)
    ) + (
        f'<span><span style="display:inline-block;width:14px;height:10px;background:#eaf3fd;border:1px solid {GRID}"></span>'
        f" meets the request: ≥ {bar_acc:.0%}, ≤ {bar_ms:.0f} ms</span>"
    )
    # The table view: the same marks, one row per model.
    rows = "".join(
        f'<tr><td><svg width="14" height="14">{_marker(KINDS[m["kind"]][1], 7, 7, KINDS[m["kind"]][0])}</svg> {_esc(m["model"])}</td>'
        f"<td>{_esc(m['kind'])}</td><td class=num>{m['n']}</td>"
        f"<td class=num>{m['acc']:.1%}</td><td class=num>{m['lo']:.1%} – {m['hi']:.1%}</td>"
        f"<td class=num>{m['ms']:.0f}</td><td class=num>{m['meets']} of {m['n']}</td></tr>"
        for m in sorted(models.values(), key=lambda m: m["id"][1:].zfill(3))
    )
    table = (
        '<table style="margin-top:6px"><tr><th>model</th><th>kind</th><th class=num>evals</th>'
        "<th class=num>accuracy (median)</th><th class=num>range</th><th class=num>p50 ms (median)</th>"
        f"<th class=num>inside the bar</th></tr>{rows}</table>"
    )
    return css + f'<div class="sub" style="margin-bottom:4px">{legend}</div>' + "".join(out) + table


def _tag(points: list[dict]) -> list[dict]:
    """A stable id per mark, for the hover card."""
    for i, p in enumerate(points):
        p["tid"] = f"p{i}"
    return points


def _usd(v: float | None) -> str:
    """A cost, or a dash when llm.PRICES_PER_M has no price for that model."""
    return f'<span title="no list price for this model in llm.PRICES_PER_M" style="color:{MUTED}">no price</span>' if v is None else f"${v:.2f}"


def _agent(out: dict) -> str:
    """The run's own LLM, short: `anthropic:claude-haiku-4-5` -> `claude-haiku-4-5`."""
    return str(out.get("model") or "").split(":")[-1] or "?"


def _cell(v: float | None) -> str:
    if v is None:
        return '<td class=num style="color:#b5b3ad">·</td>'
    step = RAMP[min(len(RAMP) - 1, int(v * len(RAMP)))]
    ink = "#fff" if v >= 4 / len(RAMP) else INK
    return f'<td class=num style="background:{step};color:{ink}" title="{v:.1%}">{v:.1%}</td>'


def grid_html(engineer: list[dict]) -> str:
    """Models down, runs across: how much a model's accuracy moves from run to run."""
    by_model: dict[str, dict[str, float]] = {}
    for r in engineer:
        for m in r["evals"]:
            by_model.setdefault(m["key"], {})[r["run"]] = m["accuracy"]  # the last eval of it in that run
    if not by_model:
        return ""
    runs = [r["run"] for r in engineer]
    agent = {r["run"]: _agent(r["out"]) for r in engineer}
    # The run id, and under it the LLM that ran the engineer: the grid compares runs on both.
    head = "".join(
        f'<th class=num title="{_esc(r)} · {_esc(agent[r])}">{_esc(r[:6])}'
        f'<div style="font-weight:400;font-size:10px;color:{MUTED}">{_esc(agent[r].replace("claude-", "").replace("gemini-", "gemini "))}</div></th>'
        for r in runs
    )
    rows = []
    for model in sorted(by_model, key=lambda k: (k.endswith("-ft"), k)):
        vals = by_model[model]
        seen = list(vals.values())
        spread = f"{(max(seen) - min(seen)) * 100:.1f} pts" if len(seen) > 1 else "·"
        rows.append(
            f"<tr><td>{_esc(model)}</td>{''.join(_cell(vals.get(r)) for r in runs)}<td class=num>{spread}</td></tr>"
        )
    scale = "".join(f'<span style="display:inline-block;width:26px;height:10px;background:{c}"></span>' for c in RAMP)
    return (
        "<h3>The same models, run by run</h3>"
        f'<div class="sub">accuracy on the 120 held-out tickets, darker is higher ({scale} 0 → 100%) · '
        "spread is best minus worst across runs: how much one eval number can be trusted · under each run, the LLM that ran the engineer</div>"
        f"<table><tr><th>model</th>{head}<th class=num>spread</th></tr>{''.join(rows)}</table>"
    )


def _bar(v: float, color: str = "#257de0", width: int = 120) -> str:
    return f'<span class="bar" style="width:{max(2, int(width * v))}px;background:{color}"></span>'


def support_table(support: list[dict]) -> str:
    if not support:
        return ""
    rows = []
    for r in support:
        s = r["out"]
        when = r["started"].strftime("%b %d %H:%M") if r["started"] else ""
        rep = s.get("replies_passing_playbook")
        rows.append(
            f'<tr><td><a href="{r["url"]}">{_esc(r["run"][:8])}</a></td><td>{when}</td><td>{_esc(_agent(s))}</td>'
            f"<td>{_esc(s.get('router', '?'))} / {_esc(s.get('responder', 'llm'))}</td><td>{_esc(s.get('dataset', 'v1'))}</td>"
            f"<td class=num>{s['routing_accuracy']:.1%}</td><td>{_bar(s['routing_accuracy'])}</td>"
            f"<td class=num>{'' if rep is None else f'{rep:.0%}'}</td>"
            f"<td class=num>{s.get('route_p50_ms') or 0:.0f}</td>"
            f"<td class=num>{_usd(s.get('cost_per_1000_tickets_usd'))}</td>"
            f"<td class=num>{s.get('tickets_with_unknown_queue', 0)}</td></tr>"
        )
    return (
        "<h3>Production: the support agent, run by run</h3>"
        '<div class="sub">each row is one agent_handle_tickets run · router / responder: llm is the LLM named in that column, oss is ours · '
        "unknown queue counts tickets whose queue the router has never seen (drift)</div>"
        "<table style=\"white-space:nowrap\"><tr><th>run</th><th>started</th><th>LLM</th><th>router / responder</th><th>data</th><th class=num>routing</th><th></th>"
        "<th class=num>replies passing</th><th class=num>route p50 ms</th><th class=num>API $ / 1k tickets</th>"
        f"<th class=num>unknown queue</th></tr>{''.join(rows)}</table>"
    )


def responder_table(engineer: list[dict]) -> str:
    rows = []
    for r in engineer:
        resp = [m for m in _responder_measurements(r["out"]) if "passed" in m]
        if not resp:
            continue
        pick = lambda f: next((m["passed"] for m in reversed(resp) if f(m)), None)  # noqa: E731
        base = pick(lambda m: m["ref"] == "base")
        api = pick(lambda m: m["ref"] == "api")
        rl = pick(lambda m: m["ref"] not in ("base", "api", "live"))
        live_row = next((m for m in reversed(resp) if m["ref"] == "live"), None)
        live = f"{live_row['passed']:.0%} of {live_row['n']}" if live_row else None
        fmt = lambda v: "·" if v is None else f"{v:.1%}"  # noqa: E731
        api_model = str(r["out"].get("model") or "").split(":")[-1] or "API model"
        # 0% from an API model means its replies never arrived whole (in run ud6dv7ps, Gemini's
        # thinking used the whole reply cap), not that it writes badly. Say so next to the number.
        note = ' <span style="color:#6b6a65">(replies cut off)</span>' if api == 0 else ""
        rows.append(
            f'<tr><td><a href="{r["url"]}">{_esc(r["run"][:8])}</a></td><td class=num>{fmt(base)}</td>'
            f"<td class=num><b>{fmt(rl)}</b></td><td>{'' if rl is None else _bar(rl, '#f47230')}</td>"
            f"<td>{_esc(api_model)}</td><td class=num>{fmt(api)}{note}</td><td>{'' if api is None else _bar(api, '#00b894')}</td>"
            f'<td class=num>{live or "·"}</td></tr>'
        )
    if not rows:
        return ""
    return (
        "<h3>The responder, run by run</h3>"
        '<div class="sub">share of replies passing every playbook check, as each step 9 run measured it · '
        "the API model's own score moves between runs too · the live app's test is a smoke test on a small sample, not the bar</div>"
        "<table><tr><th>run</th><th class=num>untouched 0.5B</th><th class=num>RL-trained</th><th></th>"
        f"<th>API model (the agent's own)</th><th class=num>its score</th><th></th><th class=num>live app (smoke test)</th></tr>{''.join(rows)}</table>"
    )


def sources_table(data: dict) -> str:
    rows = []
    for r in sorted(data["engineer"] + data["support"], key=lambda x: x["started"] or datetime.min, reverse=True):
        o = r["out"]
        if "tool_log" in o:
            d = o.get("decision", {})
            what = f"engineer · {len(r.get('evals', []))} router evals · {d.get('action', '?')} {_esc(str(d.get('promoted_model') or ''))[:50]}"
        else:
            what = f"support agent · {o.get('n', '?')} tickets"
        when = r["started"].strftime("%b %d %H:%M") if r["started"] else ""
        rows.append(
            f'<tr><td><a href="{r["url"]}">{_esc(r["run"])}</a></td><td>{when}</td><td>{_esc(_agent(o))}</td><td>{what}</td></tr>'
        )
    return (
        "<h3>Where the numbers came from</h3>"
        '<div class="sub">the runs this report read, newest first: task outputs, nothing re-run</div>'
        f"<table><tr><th>run</th><th>started</th><th>LLM</th><th>what it holds</th></tr>{''.join(rows)}</table>"
    )


def monitor_html(data: dict) -> str:
    eng, sup = data["engineer"], data["support"]
    points = []
    for r in eng:
        r["evals"] = []
        for m in _measurements(r["out"]):
            if m["device"] == "CPU" or m["dataset"] != "v1":
                continue  # one chart, one condition: the GPU latency the request is judged on, on v1
            m["key"] = _model_key(m)
            r["evals"].append(m)
            points.append(
                {"model": m["key"], "acc": m["accuracy"], "ms": m["p50"], "on": m["device"], "run": r["run"],
                 "kind": "fine-tuned" if m["fine_tuned"] or m["key"].endswith("-ft") else "base model"}
            )
    for r in sup:  # the API model as a router, as the support agent measured it in production
        s = r["out"]
        if s.get("router") == "llm" and s.get("dataset", "v1") == "v1" and s.get("route_p50_ms"):
            points.append(
                {"model": str(s.get("model", "API model")).split(":")[-1], "acc": s["routing_accuracy"],
                 "ms": s["route_p50_ms"], "on": "API", "run": r["run"], "kind": "API model (support agent)"}
            )
    meets = [p for p in points if p["acc"] >= 0.95 and p["ms"] <= 150]
    tiles = [
        (f"{len(eng) + len(sup)}", "runs read"),
        (f"{sum(len(r['evals']) for r in eng)}", "router evals"),
        (f"{len({p['model'] for p in points})}", "models"),
        (f"{len(meets)}", "evals inside the bar"),
    ]
    if sup:
        tiles.append((f"{sup[-1]['out']['routing_accuracy']:.1%}", "latest production routing"))
    return (
        CSS
        + '<div class="rp"><h2>Evals across runs</h2>'
        + '<div class="sub">read back from earlier runs\' outputs with flyte.remote: the engineer\'s evals, '
        "the support agent's production numbers and the responder's scores, side by side</div>"
        + '<div class="tiles">'
        + "".join(f'<div class="tile"><div class="v">{v}</div><div class="k">{k}</div></div>' for v, k in tiles)
        + "</div><h3>Every router eval, every run</h3>"
        + '<div class="sub">one mark per eval, on a GPU, dataset v1 · every model is labelled once · hover a mark to light up every eval of that model and see its numbers</div>'
        + scatter_html(points)
        + grid_html(eng)
        + support_table(sup)
        + responder_table(eng)
        + sources_table(data)
        + "</div>"
    )


@agent_env.task(report=True)
async def compare_evals(runs: list[str] = [], last: int = 10) -> dict:  # noqa: B006
    """Read earlier runs' outputs and compare their evals in one report. `runs` names runs; empty reads the latest `last` of each kind."""
    data = await collect(runs, last)
    await flyte.report.replace.aio(monitor_html(data))
    await flyte.report.flush.aio()
    summary = {
        "engineer_runs": [r["run"] for r in data["engineer"]],
        "support_runs": [r["run"] for r in data["support"]],
        "router_evals": sum(len(r.get("evals", [])) for r in data["engineer"]),
    }
    print(json.dumps(summary, indent=2))
    return summary
