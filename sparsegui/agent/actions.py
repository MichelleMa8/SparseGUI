"""Parse EvoCUA replies into tool calls and match them against gold actions.

Replies are parsed the way the EvoCUA agent executes them; equivalent multi-call patterns
are merged, and calls are compared per action type (e.g. pointer actions within a
coordinate tolerance).
"""

from __future__ import annotations

import dataclasses as _dc
import json
import math

from . import evocua

COORD_TOL = 20.0             # 2% of the 0-999 screen axis
_ALIASES = {"click": "left_click", "drag": "left_click_drag"}
_KEY_ALIASES = {"return": "enter", "escape": "esc"}
POINTER_ACTIONS = frozenset({
    "left_click", "right_click", "middle_click", "double_click", "triple_click",
    "mouse_move", "left_click_drag",
})
_POINTER = POINTER_ACTIONS | {"click"}
_CLICKS = {"left_click", "right_click", "middle_click", "double_click", "triple_click"}
_EXECUTED_NAMES = {"left_click", "click", "right_click", "middle_click", "double_click",
                   "triple_click", "type", "key", "key_down", "key_up", "scroll", "wait",
                   "terminate", "mouse_move", "left_click_drag"}


def point(v) -> tuple[float, float] | None:
    try:
        x, y = v[0], v[1]
        return float(x), float(y)
    except (TypeError, IndexError, ValueError):
        return None


def _dist(a, b) -> float:
    pa, pb = point(a), point(b)
    if pa is None or pb is None:
        return math.inf
    return math.hypot(pa[0] - pb[0], pa[1] - pb[1])


def _sign(v) -> int:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0
    return (f > 0) - (f < 0)


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def extract_tool_calls(text: str | None) -> list[dict | None]:
    """Argument dicts of the tool calls the agent would process, in order.

    Same line scanner as ``parse_response``; a call that is not valid JSON, has no
    ``arguments`` object or is not ``computer_use`` becomes ``None``.
    """
    _, answer = evocua.split_thinking(text or "")
    blocks: list[str] = []
    inside, cur = False, []
    for line in answer.split("\n"):
        line = line.strip()
        if not line or line.lower().startswith("action:"):
            continue
        if line.startswith("<tool_call>"):
            inside = True
            continue
        if line.startswith("</tool_call>"):
            if cur:
                blocks.append("\n".join(cur))
                cur = []
            inside = False
            continue
        if inside:
            cur.append(line)
            continue
        if line.startswith("{") and line.endswith("}"):
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                blocks.append(line)
    if cur:
        blocks.append("\n".join(cur))
    out: list[dict | None] = []
    for b in blocks:
        try:
            obj = json.loads(b)
            if obj.get("name") != "computer_use":
                raise ValueError("not computer_use")
            args = dict(obj["arguments"])
            str(args["action"])
        except (ValueError, KeyError, TypeError, AttributeError):
            out.append(None)
            continue
        out.append(args)
    return out


@_dc.dataclass
class ParsedReply:
    calls: list[dict]                 # executable calls (raw argument dicts)
    n_tool_calls: int                 # tool-call blocks seen by parse_response
    n_actions: int                    # actions parse_response emitted
    errors: list[str]
    action_line: str

    @property
    def ok(self) -> bool:
        return bool(self.calls)

    def to_json(self) -> dict:
        return _dc.asdict(self)


def parse_evocua_reply(text: str | None) -> ParsedReply:
    """Parse a reply with the agent's ``parse_response`` (on a 999 x 999 screen, so the
    coordinates stay on the 0-999 grid) and return the executable calls' arguments.

    A call counts as executable iff ``parse_response`` would execute it: valid JSON,
    ``computer_use``, a known action, and a well-formed coordinate where one is given.
    """
    pr = evocua.parse_response(text or "", 999, 999)
    raw = extract_tool_calls(text)
    if len(raw) != pr.num_tool_calls:
        raise AssertionError(f"tool-call scanner disagrees with parse_response: "
                             f"{len(raw)} vs {pr.num_tool_calls}")
    calls = []
    for a in raw:
        if a is None or str(a.get("action")) not in _EXECUTED_NAMES:
            continue
        if "coordinate" in a and str(a["action"]) in _POINTER and point(a["coordinate"]) is None:
            continue
        if "coordinate" in a and isinstance(a["coordinate"], (list, tuple)) and len(a["coordinate"]) != 2:
            continue
        calls.append(a)
    return ParsedReply(calls=calls, n_tool_calls=pr.num_tool_calls, n_actions=len(pr.actions),
                       errors=list(pr.errors), action_line=pr.low_level_instruction)


# --------------------------------------------------------------------------- #
# canonical calls and matching
# --------------------------------------------------------------------------- #
def norm_keys(keys) -> list:
    ks = keys if isinstance(keys, list) else [keys]
    out = []
    for k in evocua._clean_keys(ks):
        k = str(k)
        if len(k) > 1:
            k = k.lower()
            k = _KEY_ALIASES.get(k, k)
        out.append(k)
    return out


def canon_one(a: dict) -> dict:
    a = dict(a)
    name = _ALIASES.get(str(a["action"]), str(a["action"]))
    if name == "click":
        name = "left_click"
    a["action"] = name
    if name in ("key", "key_down", "key_up"):
        a["keys"] = norm_keys(a.get("keys", []))
    if name == "terminate":
        a["status"] = "failure" if str(a.get("status", "success")).lower() == "failure" else "success"
    return a


def canonical_calls(calls: list[dict] | None) -> list[dict]:
    """Normalize names / keys and merge the split multi-call patterns."""
    c = [canon_one(a) for a in (calls or [])]
    out: list[dict] = []
    i = 0
    while i < len(c):
        a = c[i]
        nxt = c[i + 1] if i + 1 < len(c) else None
        if a["action"] == "mouse_move" and nxt is not None and nxt["action"] == "scroll":
            out.append({**nxt, "coordinate": a.get("coordinate")})
            i += 2
            continue
        if a["action"] == "mouse_move" and nxt is not None and nxt["action"] == "left_click_drag":
            out.append({**nxt, "start": a.get("coordinate")})
            i += 2
            continue
        if (a["action"] == "key_down" and i + 2 < len(c) and c[i + 1]["action"] in _CLICKS
                and c[i + 2]["action"] == "key_up" and c[i + 2]["keys"] == a["keys"]):
            out.append({**c[i + 1], "modifiers": list(a["keys"])})
            i += 3
            continue
        if (a["action"] == "type" and nxt is not None and nxt["action"] == "key"
                and nxt["keys"] == ["enter"]):
            out.append({**a, "text": str(a.get("text", "")) + "\n"})
            i += 2
            continue
        out.append(a)
        i += 1
    return out


def _typed(text) -> str:
    return evocua.type_text_to_pyautogui(str(text if text is not None else ""))


def match_call(gold: dict, pred: dict, tol: float = COORD_TOL) -> tuple[bool, str, float | None]:
    """One canonical gold call vs one canonical predicted call.

    Returns ``(match, reason, coord_dist)``; reason is ``ok`` or the first failing
    criterion (``action`` / ``coord`` / ``modifiers`` / ``text`` / ``keys`` /
    ``direction`` / ``status``); ``coord_dist`` is the worst pointer distance or None.
    """
    name = gold["action"]
    if pred["action"] != name:
        return False, "action", None
    if name in POINTER_ACTIONS:
        has_g, has_p = gold.get("coordinate") is not None, pred.get("coordinate") is not None
        if has_g != has_p:
            return False, "coord", math.inf
        d = _dist(gold["coordinate"], pred["coordinate"]) if has_g else 0.0
        if name == "left_click_drag" and gold.get("start") is not None:
            d = max(d, _dist(gold["start"], pred.get("start")))
        if d > tol:
            return False, "coord", d
        if sorted(gold.get("modifiers") or []) != sorted(pred.get("modifiers") or []):
            return False, "modifiers", d
        return True, "ok", d
    if name == "type":
        ok = _typed(gold.get("text")) == _typed(pred.get("text"))
        return ok, "ok" if ok else "text", None
    if name in ("key", "key_down", "key_up"):
        ok = gold.get("keys") == pred.get("keys")
        return ok, "ok" if ok else "keys", None
    if name == "scroll":
        ok = _sign(gold.get("pixels")) == _sign(pred.get("pixels"))
        return ok, "ok" if ok else "direction", None
    if name == "terminate":
        ok = gold.get("status") == pred.get("status")
        return ok, "ok" if ok else "status", None
    return True, "ok", None          # wait and anything without arguments to compare


@_dc.dataclass
class StepMatch:
    first: bool               # primary metric: first canonical calls match
    all: bool                 # same number of canonical calls, all pairwise matching
    parsed: bool              # the reply had at least one executable call
    reason: str               # first-call reason ("no_call" when unparsed)
    coord_dist: float | None  # first call's pointer distance
    gold_action: str
    pred_action: str | None
    n_gold: int
    n_pred: int

    def to_json(self) -> dict:
        d = _dc.asdict(self)
        if d["coord_dist"] is not None and not math.isfinite(d["coord_dist"]):
            d["coord_dist"] = None
        return d


def match_step(gold_calls: list[dict], pred_calls: list[dict] | None,
               tol: float = COORD_TOL) -> StepMatch:
    """Gold tool calls of one step vs the calls parsed from a reply."""
    g = canonical_calls(gold_calls)
    if not g:
        raise ValueError("gold step without tool calls")
    p = canonical_calls(pred_calls)
    if not p:
        return StepMatch(False, False, False, "no_call", None, g[0]["action"], None, len(g), 0)
    ok, reason, d = match_call(g[0], p[0], tol)
    all_ok = ok and len(g) == len(p) and all(match_call(a, b, tol)[0] for a, b in zip(g[1:], p[1:]))
    return StepMatch(ok, all_ok, True, reason, d, g[0]["action"], p[0]["action"], len(g), len(p))


def replies_agree(calls_a: list[dict] | None, calls_b: list[dict] | None,
                  tol: float = COORD_TOL) -> bool:
    """Two model replies take the same first action (e.g. sparse vs dense)."""
    a, b = canonical_calls(calls_a), canonical_calls(calls_b)
    if not a or not b:
        return not a and not b
    return match_call(a[0], b[0], tol)[0]
