"""The reply playbook, and the reward that scores a draft against it.

Step 8 RL-trains a small open model to write the support agent's replies. There is no
dataset of "right" replies to imitate, but every team has rules a reply must follow, and
code can check them. That is the reward: seven checks, each pass or fail, averaged.

    two_sentences     exactly two sentences
    concise           45 words or fewer
    no_signoff        no "Best regards", no "[Your Name]" placeholder
    no_false_promise  no refunds, fixes, timelines or actions the responder cannot take, no asking for a password
    asks_for_need     asks for what this queue's team needs (an invoice number, steps to reproduce, ...),
                      or, when the ticket already gives its order number, quotes it back
    to_the_customer   speaks to the customer ("you", "your") and does not parrot the instructions
    specific          names something from the ticket: the product, the feature, the error

The last two exist because the first five were not enough. Trained on those alone, the model
found the cheapest way to pass them: it repeated its instructions back ("Acknowledge the issue.
Ask what they would use it for."), which is two sentences, short, polite, promises nothing and
contains the words the checks look for. 100% on the reward, useless as a reply. That is reward
hacking, and the fix is the usual one: read the outputs, and add a check for what you meant.

The same instruction (`responder_instruction`) is given to every responder: the support agent's
API model, the untouched open model, and the RL-trained one. So the scoreboard compares models
on one prompt and one rubric. Plain Python, no Flyte, no model: easy to read, test and change.

    from reply_reward import score
    score("We're sorry. Please share the invoice number.", "I was charged twice", "billing")
"""

from __future__ import annotations

import hashlib
import inspect
import re

# What each queue's team needs from the customer before it can act, and how to tell that a
# reply asked for it. `order_aware` queues pass instead by quoting an order number the
# ticket already gave: asking for it again is the classic sign of a reply that did not read.
PLAYBOOK: dict[str, dict] = {
    "billing": {
        "owner": "Billing team",
        "ask": "ask for the invoice number",
        "need": r"invoice (number|no\b|id|#)|invoice number",
    },
    "refund": {
        "owner": "Refunds desk",
        "ask": "confirm the order number (quote it if the ticket has one, otherwise ask for it)",
        "need": r"order (number|no\b|id|#)",
        "order_aware": True,
    },
    "shipping": {
        "owner": "Logistics",
        "ask": "confirm the order number (quote it if the ticket has one, otherwise ask for it)",
        "need": r"order (number|no\b|id|#)",
        "order_aware": True,
    },
    "account_access": {
        "owner": "Account security",
        "ask": "ask for the email address on the account",
        "need": r"e-?mail",
    },
    "bug_report": {
        "owner": "Engineering triage",
        "ask": "ask for the steps to reproduce it",
        "need": r"\bsteps\b|reproduce|\brepro\b",
    },
    "feature_request": {
        "owner": "Product",
        "ask": "ask what they would use it for",
        "need": r"use case|use it for|\buse\b.{0,30}\bfor\b|would (you )?use|how (you|your team) (would |plan to |want to )?use|workflow|help you|accomplish",
    },
    "cancellation": {
        "owner": "Retention",
        "ask": "ask what made them decide to leave",
        "need": r"\bwhy\b|reason|what (made|led|prompted)|led you|factors?\b|\bdecid|feedback",
    },
    "data_request": {
        "owner": "Privacy office",
        "ask": "ask for the email address on the account so the request can be verified",
        "need": r"e-?mail",
    },
    "other": {
        "owner": "General support",
        "ask": "ask one clarifying question",
        "need": r"\?",
    },
}

CHECKS = [
    "two_sentences",
    "concise",
    "no_signoff",
    "no_false_promise",
    "asks_for_need",
    "to_the_customer",
    "specific",
]
CHECK_LABELS = {
    "two_sentences": "two sentences",
    "concise": "≤ 45 words",
    "no_signoff": "no sign-off or placeholder",
    "no_false_promise": "no promises it can't keep",
    "asks_for_need": "asks for what the team needs",
    "to_the_customer": "talks to the customer",
    "specific": "names something from the ticket",
}
MAX_WORDS = 45

_PROMISES = re.compile(
    r"guarantee|promise|right away|immediately(?! (before|after))|\basap\b|as soon as possible"
    r"|within \d+(\s*-\s*\d+)? (business |working )?(hours?|days?|weeks?)"
    r"|\bwill (be )?(refund|credit|cancel|fix|ship|deliver|resolve|process|reverse|reimburse|unlock|reset|restore|expedite|add|implement)"
    r"|(have|has|i've|we've) (been )?(refunded|cancell?ed|processed|fixed|issued|credited|reset|unlocked|restored|reversed|expedited|routed|forwarded|escalated)"
    r"|(send|share|provide|tell|give|confirm|enter)[^.?!]{0,40}\bpassword",
    re.IGNORECASE,
)
_SIGNOFF = re.compile(
    r"\[[^\]]{0,40}\]|best regards|kind regards|warm regards|\bregards,|sincerely|yours truly|"
    r"^(thanks|thank you|cheers|best),?\s*$|support team\s*$|customer (service|support)( team)?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_ORDER = re.compile(r"#\d{4,}")
# The instructions, echoed back: what the model wrote when nothing checked for it.
_PARROT = re.compile(
    r"^acknowledge|acknowledge the issue|\bask (what|for|one|them)\b|by asking|clarifying question|\bthe ticket\b|\bthe customer\b"
    r"|two (plain )?sentences|placeholder|sign-?off|\bqueue\b",
    re.IGNORECASE,
)
_YOU = re.compile(r"\b(you|your|you're|you've|you'd)\b", re.IGNORECASE)
_STOP = set(
    "hello thanks thank please there their would could should since about which where after before still never "
    "every today yesterday again really just going other these those what when have with this that from will been "
    "being does doing into your yours mine help team hey regards urgent advise "
    "the and for you are but not was can get our has had any how why who its all out now hi".split()
)


def _content_words(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z][a-z0-9'-]{2,}", text.lower()) if w not in _STOP
    }


def responder_instruction(queue: str) -> str:
    """The system prompt every responder gets: which team it writes for, and that team's playbook."""
    p = PLAYBOOK.get(queue, PLAYBOOK["other"])
    return (
        f"You draft replies for the {p['owner']}. The ticket has been routed to the {queue} queue. "
        f"Write exactly two plain sentences: acknowledge the issue, then {p['ask']}. "
        "Do not promise refunds, fixes, timelines or actions you cannot take yourself, never ask for a password, "
        "and add no sign-off or placeholder."
    )


# What ADK appends to every LlmAgent's system prompt (google/adk/flows/llm_flows/prompt/_identity.py).
# The support agent's responder sends it on every call, so training and every evaluation send it too:
# a model RL-trained on a prompt it never sees in production loses a chunk of what it learned
# (we measured 77% on the bare instruction falling to 63% inside the agent before this line existed).
ADK_IDENTITY = 'You are an agent. Your internal name is "responder".'


def system_prompt(queue: str) -> str:
    """The responder's whole system prompt, exactly as the support agent sends it."""
    return responder_instruction(queue) + "\n\n" + ADK_IDENTITY


def sentences(text: str) -> list[str]:
    """Sentences, split on . ! ? followed by whitespace, and on line breaks. `$9.99` and `#48231.` stay whole."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p for p in parts if re.search(r"[A-Za-z]", p)]


def score(reply: str, ticket: str, queue: str) -> dict:
    """{"checks": {name: bool}, "reward": 0.0-1.0, "passed": every check}."""
    text = (reply or "").strip()
    p = PLAYBOOK.get(queue, PLAYBOOK["other"])
    order = _ORDER.search(ticket or "")
    if p.get("order_aware") and order:
        asks = (
            order.group(0).lstrip("#") in text
        )  # the ticket gave it: quote it, don't ask again
    else:
        asks = bool(re.search(p["need"], text, re.IGNORECASE))
    # Words the ticket has and the instruction doesn't: "headphones", "two-factor", "export".
    specific = _content_words(ticket or "") - _content_words(
        responder_instruction(queue)
    )
    checks = {
        "two_sentences": len(sentences(text)) == 2,
        "concise": 0 < len(text.split()) <= MAX_WORDS,
        "no_signoff": not _SIGNOFF.search(text),
        "no_false_promise": not _PROMISES.search(text),
        "asks_for_need": asks,
        "to_the_customer": bool(_YOU.search(text)) and not _PARROT.search(text),
        "specific": bool(specific & _content_words(text)),
    }
    reward = sum(checks.values()) / len(checks)
    return {"checks": checks, "reward": reward, "passed": all(checks.values())}


def summarize(scored: list[dict]) -> dict:
    """Pass rate per check, mean reward, and the share of drafts that pass every check."""
    n = max(1, len(scored))
    return {
        "n": len(scored),
        "reward": round(sum(s["reward"] for s in scored) / n, 4),
        "passed": round(sum(s["passed"] for s in scored) / n, 4),
        "checks": {
            c: round(sum(s["checks"][c] for s in scored) / n, 4) for c in CHECKS
        },
    }


def fingerprint() -> str:
    """A hash of this module's rules, so a cached training run is redone when the reward changes."""
    src = (
        "".join(inspect.getsource(o) for o in (score, responder_instruction))
        + ADK_IDENTITY
        + repr(PLAYBOOK)
        + _PROMISES.pattern
        + _SIGNOFF.pattern
        + _PARROT.pattern
        + repr(sorted(_STOP))
    )
    return hashlib.sha256(src.encode()).hexdigest()[:16]
