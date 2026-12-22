"""HTML for step 8's reports: GRPO training live, a model's drafts, and the before/after scoreboard.

Same look as report.py (its CSS and palette), inline SVG, no charting library.
"""

from __future__ import annotations

from reply_reward import CHECK_LABELS, CHECKS, MAX_WORDS
from report import CSS, GRID, MUTED, OK, SERIES, _esc

API = "#e8871e"  # the API model's color in every chart
BASE = "#9a9893"  # the untouched open model
RL = SERIES  # the RL-trained responder
CHECK_COLORS = [
    "#2a78d6",
    "#0a7a0a",
    "#8e44ad",
    "#d03b3b",
    "#e8871e",
    "#16a2a2",
    "#6b4f2a",
]

EXTRA_CSS = f"""
<style>
  .rp .legend span {{ display: inline-block; margin-right: 14px; font-size: 12px; color: {MUTED}; }}
  .rp .legend i {{ display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 5px; }}
  .rp .draft {{ font-size: 13px; line-height: 1.4; }}
  .rp .mini {{ font-size: 11px; }}
  .rp .chip.mini {{ padding: 1px 7px; margin: 2px 4px 2px 0; }}
  .rp .steps-bar span {{ display: inline-block; padding: 4px 12px; margin-right: 6px; border-radius: 999px; font-size: 12px; border: 1px solid {GRID}; color: {MUTED}; }}
  .rp .steps-bar span.done {{ color: {OK}; border-color: #bfe3bf; }}
  .rp .steps-bar span.now {{ color: #fff; background: {SERIES}; border-color: {SERIES}; }}
  .rp .progress {{ background: {GRID}; height: 8px; border-radius: 4px; margin: 6px 0 12px 0; max-width: 720px; }}
  .rp .progress div {{ background: {SERIES}; height: 100%; border-radius: 4px; }}
</style>
"""


def _page(body: str) -> str:
    return CSS + EXTRA_CSS + '<div class="rp">' + body + "</div>"


def _tiles(tiles: list[tuple[str, str]]) -> str:
    return (
        '<div class="tiles">'
        + "".join(
            f'<div class="tile"><div class="v">{v}</div><div class="k">{k}</div></div>'
            for v, k in tiles
        )
        + "</div>"
    )


def steps_bar(steps: list[str], now: int) -> str:
    """The pipeline's stages as pills: done, running, to come."""
    pills = []
    for i, s in enumerate(steps):
        cls = "done" if i < now else "now" if i == now else ""
        pills.append(f'<span class="{cls}">{"✓ " if i < now else ""}{_esc(s)}</span>')
    return '<div class="steps-bar">' + "".join(pills) + "</div>"


def lines_chart(
    series: dict[str, list[tuple[float, float]]],
    colors: dict[str, str],
    *,
    y_min: float = 0.0,
    y_max: float = 1.0,
    pct: bool = True,
    x_label: str = "step",
    width: int = 720,
    height: int = 230,
) -> str:
    """Several lines on one axis, with a legend. Values are fractions when `pct`."""
    pts_all = [p for pts in series.values() for p in pts]
    if len(pts_all) < 2:
        return '<div class="sub">The chart appears after the first few steps.</div>'
    x_max = max(x for x, _ in pts_all) or 1
    pad_l, pad_r, pad_t, pad_b = 44, 12, 12, 26
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    X = lambda x: pad_l + w * x / x_max
    Y = lambda y: pad_t + h * (1 - (y - y_min) / ((y_max - y_min) or 1))
    out = [
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" style="max-width:100%">'
    ]
    for i in range(5):
        y = y_min + (y_max - y_min) * i / 4
        label = f"{y:.0%}" if pct else f"{y:.2f}"
        out.append(
            f'<line x1="{pad_l}" y1="{Y(y):.1f}" x2="{pad_l + w}" y2="{Y(y):.1f}" stroke="{GRID}"/>'
        )
        out.append(
            f'<text x="{pad_l - 6}" y="{Y(y) + 4:.1f}" font-size="10" fill="{MUTED}" text-anchor="end">{label}</text>'
        )
    for name, pts in series.items():
        if not pts:
            continue
        c = colors.get(name, SERIES)
        if len(pts) == 1:
            x, y = pts[0]
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3.5" fill="{c}"/>')
            continue
        poly = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts)
        out.append(
            f'<polyline fill="none" stroke="{c}" stroke-width="2" stroke-linejoin="round" points="{poly}"/>'
        )
        x, y = pts[-1]
        val = f"{y:.0%}" if pct else f"{y:.2f}"
        out.append(
            f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="3.5" fill="{c}" stroke="#fff" stroke-width="2"><title>{_esc(name)} at {x_label} {x:g}: {val}</title></circle>'
        )
    out.append(
        f'<text x="{pad_l}" y="{height - 6}" font-size="10" fill="{MUTED}">{x_label} 0</text>'
    )
    out.append(
        f'<text x="{pad_l + w}" y="{height - 6}" font-size="10" fill="{MUTED}" text-anchor="end">{x_label} {x_max:g}</text>'
    )
    out.append("</svg>")
    legend = (
        '<div class="legend">'
        + "".join(
            f'<span><i style="background:{colors.get(n, SERIES)}"></i>{_esc(n)}</span>'
            for n in series
        )
        + "</div>"
    )
    return legend + "".join(out)


def chips(checks: dict[str, bool], mini: bool = True) -> str:
    cls = " mini" if mini else ""
    return "".join(
        f'<span class="chip{cls} {"pass" if checks[c] else "fail"}">{"✓" if checks[c] else "✗"} {_esc(CHECK_LABELS[c])}</span>'
        for c in CHECKS
    )


def rubric_html() -> str:
    return (
        '<div class="truth"><b>The reward</b> is seven checks, scored by code, averaged: '
        + ", ".join(f"<b>{_esc(CHECK_LABELS[c])}</b>" for c in CHECKS)
        + f". The words cap is {MAX_WORDS}. What each queue's team needs is its playbook in <code>reply_reward.py</code>: "
        "an invoice number for billing, steps to reproduce for a bug, the order number for refunds and shipping "
        "(quoted back when the ticket already has it). No reward model, no labels: the checks are the teacher.</div>"
    )


def replies_table(rows: list[dict], limit: int = 12) -> str:
    parts = [
        "<table><tr><th>queue</th><th>ticket</th><th>draft</th><th>checks</th></tr>"
    ]
    for r in rows[:limit]:
        parts.append(
            f"<tr><td>{_esc(r['queue'])}</td><td class=dim style='max-width:260px'>{_esc(r['ticket'][:140])}</td>"
            f"<td class=draft style='max-width:380px'>{_esc(r['draft'])}</td><td style='min-width:200px'>{chips(r['score']['checks'])}</td></tr>"
        )
    parts.append("</table>")
    return "".join(parts)


def checks_table(summaries: dict[str, dict], colors: dict[str, str]) -> str:
    """Pass rate per check, one bar per model."""
    parts = [
        "<table><tr><th>check</th>"
        + "".join(f"<th>{_esc(n)}</th>" for n in summaries)
        + "</tr>"
    ]
    for c in [*CHECKS, "passed"]:
        label = "<b>every check</b>" if c == "passed" else _esc(CHECK_LABELS[c])
        cells = ""
        for n, s in summaries.items():
            v = s["passed"] if c == "passed" else s["checks"][c]
            cells += f'<td class=num style="white-space:nowrap">{v:.0%} <span class="bar" style="width:{max(2, int(120 * v))}px;background:{colors.get(n, SERIES)}"></span></td>'
        parts.append(f"<tr><td>{label}</td>{cells}</tr>")
    parts.append("</table>")
    return "".join(parts)


# ── The train task, live ─────────────────────────────────────────────────────


def training_html(st: dict, *, done: bool = False) -> str:
    """GRPO live: progress, the held-out probe, the sampled reward, each check, the latest group."""
    step, total = st["step"], st["max_steps"] or 0
    probe = st["probe"]
    body = [f"<h2>GRPO: RL-training the responder · {_esc(st['base'])}</h2>"]
    body.append(
        f'<div class="sub">LoRA r{st["lora_r"]} · {st["num_generations"]} drafts per ticket · lr {st["lr"]:g} · beta {st["beta"]:g} · '
        f"{st['train_tickets']} training tickets · on {_esc(st['device'])} · {'finished' if done else 'training…'}</div>"
    )
    pct = step / total if total else 0
    body.append(
        f'<div class="progress"><div style="width:{pct * 100:.1f}%"></div></div>'
    )
    tiles = [
        (f"{step} / {total}", "steps"),
        (f"{st['seconds'] / 60:.1f} min", "elapsed"),
    ]
    if probe:
        tiles += [
            (
                f"{probe[0]['passed']:.0%} → {probe[-1]['passed']:.0%}",
                f"held-out drafts passing every check (greedy, {st['probe_n']} tickets)",
            ),
            (
                f"{probe[0]['reward']:.2f} → {probe[-1]['reward']:.2f}",
                "held-out mean reward",
            ),
        ]
    if st["groups"]:
        tiles.append((f"{st['groups'][-1]['reward']:.2f}", "sampled reward, this step"))
    tiles.append((f"{st['replies_scored']:,}", "drafts scored"))
    body.append(_tiles(tiles))
    body.append(
        "<div class=sub>Each step, the model writes several drafts for each ticket at temperature 1, the checks score every draft, "
        "and GRPO nudges the model toward the drafts that beat their group's average. Nothing else teaches it.</div>"
    )
    if probe:
        body.append("<h3>Held-out tickets, greedy (the number that counts)</h3>")
        body.append(
            lines_chart(
                {
                    "every check": [(p["step"], p["passed"]) for p in probe],
                    "mean reward": [(p["step"], p["reward"]) for p in probe],
                },
                {"every check": RL, "mean reward": "#7fb0ea"},
            )
        )
        body.append("<h3>Each check on the held-out tickets</h3>")
        body.append(
            lines_chart(
                {
                    CHECK_LABELS[c]: [(p["step"], p["checks"][c]) for p in probe]
                    for c in CHECKS
                },
                {CHECK_LABELS[c]: CHECK_COLORS[i] for i, c in enumerate(CHECKS)},
            )
        )
    if len(st["groups"]) >= 2:
        body.append("<h3>Sampled drafts during training (temperature 1, noisier)</h3>")
        smooth = _smooth([(g["step"], g["reward"]) for g in st["groups"]])
        body.append(
            lines_chart(
                {
                    "sampled reward (moving average)": smooth,
                    "words per draft ÷ 100": _smooth(
                        [(g["step"], g["words"] / 100) for g in st["groups"]]
                    ),
                },
                {"sampled reward (moving average)": RL, "words per draft ÷ 100": BASE},
            )
        )
    if st["samples"]:
        body.append(
            f"<h3>The latest drafts it was scored on (step {st['samples_step']})</h3>"
        )
        body.append(replies_table(st["samples"], limit=8))
    body.append(rubric_html())
    if done and st.get("summary"):
        body.append(f'<div class="card">{_esc(st["summary"])}</div>')
    return _page("".join(body))


def _smooth(pts: list[tuple[float, float]], k: int = 5) -> list[tuple[float, float]]:
    out = []
    for i, (x, _) in enumerate(pts):
        window = [y for _, y in pts[max(0, i - k + 1) : i + 1]]
        out.append((x, sum(window) / len(window)))
    return out


# ── A reply task: one model ─ over the held-out tickets ─────────────────────


def replies_html(
    label: str,
    rows: list[dict],
    summary: dict,
    extra: list[tuple[str, str]] | None = None,
) -> str:
    body = [f"<h2>Drafts: {_esc(label)}</h2>"]
    body.append(
        f'<div class="sub">{summary["n"]} held-out tickets, one draft each, greedy · scored by reply_reward.py</div>'
    )
    body.append(
        _tiles(
            [
                (f"{summary['passed']:.0%}", "pass every check"),
                (f"{summary['reward']:.2f}", "mean reward"),
            ]
            + (extra or [])
        )
    )
    body.append("<h3>Each check</h3>" + checks_table({label: summary}, {label: SERIES}))
    fails = [r for r in rows if not r["score"]["passed"]]
    if fails:
        body.append(
            f"<h3>Drafts that failed a check ({len(fails)})</h3>"
            + replies_table(fails, limit=10)
        )
    body.append("<h3>All drafts</h3>" + replies_table(rows, limit=len(rows)))
    body.append(rubric_html())
    return _page("".join(body))


# ── The pipeline: the scoreboard ─────────────────────────────────────────────


def pipeline_html(
    steps: list[str], now: int, note: str = "", results: dict | None = None
) -> str:
    body = ["<h2>Step 8: RL-train the responder</h2>"]
    body.append(
        '<div class="sub">After step 3 the router is self-hosted; the replies still go to an API model. '
        "This trains a small open model to write them, with GRPO and a reward made of the team's own rules.</div>"
    )
    body.append(steps_bar(steps, now))
    if note:
        body.append(f'<div class="card">{note}</div>')
    if results:
        body.append(scoreboard_html(results))
    body.append(rubric_html())
    return _page("".join(body))


def scoreboard_html(r: dict) -> str:
    """Base vs RL-trained vs the API model, on the same tickets, prompt and rubric."""
    s = r["summaries"]
    names = list(s)
    colors = {
        names[0]: BASE,
        names[1]: RL,
        **({names[2]: API} if len(names) > 2 else {}),
    }
    base, rl = s[names[0]], s[names[1]]
    api = s[names[2]] if len(names) > 2 else None
    good = rl["passed"] > base["passed"]
    body = [f'<div class="hero{"" if good else " bad"}">']
    body.append(
        '<div class="eyebrow">held-out tickets · drafts that pass every check</div>'
    )
    line = f"{_esc(names[0])} {base['passed']:.0%} → <b>{_esc(names[1])} {rl['passed']:.0%}</b>"
    if api:
        line += f' <span class="dim">· {_esc(names[2])} {api["passed"]:.0%}</span>'
    body.append(f'<div class="big">{line}</div>')
    cost = r.get("api_cost_per_1000")
    lat = r.get("latency", {})
    bits = [f"mean reward {base['reward']:.2f} → {rl['reward']:.2f}"]
    if cost is not None:
        bits.append(
            f"{names[2]} costs ${cost:.2f} per 1,000 drafts; the trained responder is a model you host"
        )
    if lat:
        bits.append(
            ", ".join(f"{_esc(k)} {v:.0f} ms per draft" for k, v in lat.items())
        )
    body.append(f'<div class="dim">{" · ".join(bits)}</div></div>')
    body.append(
        _tiles(
            [(f"{v['passed']:.0%}", f"{_esc(k)}: every check") for k, v in s.items()]
            + (
                [
                    (
                        f"{r['train']['seconds'] / 60:.0f} min",
                        f"GRPO on {_esc(r['train']['device'])}",
                    )
                ]
                if r.get("train")
                else []
            )
        )
    )
    body.append("<h3>Pass rate per check</h3>" + checks_table(s, colors))
    if r.get("train", {}).get("probe"):
        probe = r["train"]["probe"]
        body.append("<h3>During training: held-out drafts passing every check</h3>")
        body.append(
            lines_chart(
                {names[1]: [(p["step"], p["passed"]) for p in probe]}, {names[1]: RL}
            )
        )
    side = r.get("side_by_side") or []
    if side:
        body.append(
            "<h3>Same ticket, three responders</h3><table><tr><th>ticket</th>"
            + "".join(f"<th>{_esc(n)}</th>" for n in names)
            + "</tr>"
        )
        for row in side:
            cells = "".join(
                f'<td class=draft style="max-width:300px">{_esc(d["draft"])}<div>{chips(d["score"]["checks"])}</div></td>'
                for d in row["drafts"]
            )
            body.append(
                f"<tr><td class=dim style='max-width:220px'><b>{_esc(row['queue'])}</b><br>{_esc(row['ticket'][:160])}</td>{cells}</tr>"
            )
        body.append("</table>")
    return "".join(body)
