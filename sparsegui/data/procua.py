"""nvidia/ProCUA-SFT loader and pyautogui -> EvoCUA tool-call converter.

Loads each trajectory with the screenshot the agent saw before every action, converts
the pyautogui commands to EvoCUA ``computer_use`` calls and formats the replies as the
agent keeps them in its history.
"""
from __future__ import annotations

import ast
import json
import os
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

from sparsegui.agent import evocua

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
COORD_MAX = 999
DEFAULT_DRAG_DURATION = 0.5          # what EvoCUA-8B writes and parse_response defaults to

# Same physical key in pyautogui; the right-hand side is EvoCUA's spelling.
KEY_ALIASES: dict[str, str] = {"return": "enter", "escape": "esc"}

# Context-length bins used for sampling and reporting. Training samples also need at
# least `sampling.TRAIN_MIN_CTX` (10k) tokens, so the first bin is 10-25k for training.
CTX_BINS: tuple[tuple[str, int, int], ...] = (
    ("lt25k", 0, 25_000),
    ("25-50k", 25_000, 50_000),
    ("50-100k", 50_000, 100_000),
    ("100-160k", 100_000, 160_000),
)
CTX_CAP = 160_000                    # a step is usable iff its full-history prompt <= cap

TOOL_NAME = "computer_use"
_SLEEPS = {"pyautogui.sleep", "time.sleep"}


def ctx_bin(ctx: int, bins: Sequence[tuple[str, int, int]] = CTX_BINS) -> str | None:
    """Name of the length bin containing ``ctx`` (lower bound exclusive, upper inclusive)."""
    for name, lo, hi in bins:
        if lo < ctx <= hi or (lo == 0 and ctx <= hi):
            return name
    return None


# --------------------------------------------------------------------------- #
# pyautogui source -> calls
# --------------------------------------------------------------------------- #
class UnconvertibleAction(ValueError):
    """A command that has no faithful computer_use equivalent."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class PyCall:
    """One ``module.function(*args, **kwargs)`` statement with literal arguments."""

    name: str                         # e.g. "pyautogui.click", "time.sleep"
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)


class _NotCalls(Exception):
    pass


_MODULES = {"pyautogui", "time"}
# Statement boundaries used when the whole command is not valid Python. Typed text
# almost never contains "\npyautogui." or a bare "import time" line.
_CHUNK_SPLIT = re.compile(r"\n(?=pyautogui\.|time\.sleep|import (?:time|pyautogui)\s*(?:\n|$))")
_TYPE_FRAME = re.compile(
    r"pyautogui\.(?:typewrite|write)\(\s*(?:message\s*=\s*)?"
    r"(?P<q>\"\"\"|'''|\"|')(?P<body>.*)(?P=q)\s*(?:,\s*interval\s*=\s*[0-9.]+\s*)?\)\s*",
    re.S,
)
_PY_ESCAPE = re.compile(
    r"\\(\n|\\|'|\"|a|b|f|n|r|t|v|x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|[0-7]{1,3})")
_SIMPLE_ESC = {"\n": "", "\\": "\\", "'": "'", '"': '"', "a": "\a", "b": "\b", "f": "\f",
               "n": "\n", "r": "\r", "t": "\t", "v": "\v"}


def _py_unescape(body: str) -> str:
    """Value of a non-raw Python string literal body (unknown escapes kept, as Python does)."""
    def sub(m: re.Match) -> str:
        e = m.group(1)
        if e in _SIMPLE_ESC:
            return _SIMPLE_ESC[e]
        if e[0] in "xuU":
            return chr(int(e[1:], 16))
        return chr(int(e, 8))
    return _PY_ESCAPE.sub(sub, body)


def fix_surrogates(text: str) -> str:
    """Join UTF-16 surrogate pairs (source text like ``"\\ud83d\\ude00"``) into one character.

    A lone surrogate cannot be encoded as UTF-8 at all and raises ``UnconvertibleAction``.
    """
    if not any("\ud800" <= ch <= "\udfff" for ch in text):
        return text
    try:
        return text.encode("utf-16", "surrogatepass").decode("utf-16")
    except UnicodeDecodeError as exc:
        raise UnconvertibleAction("lone_surrogate", repr(text)[:40]) from exc


def _calls_from_tree(tree: ast.Module) -> list[PyCall]:
    out = []
    for st in tree.body:
        if isinstance(st, ast.Import) and all(a.name in _MODULES for a in st.names):
            continue
        if not (isinstance(st, ast.Expr) and isinstance(st.value, ast.Call)):
            raise _NotCalls(type(st).__name__)
        f = st.value.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name)
                and f.value.id in _MODULES):
            raise _NotCalls(ast.unparse(f))
        try:
            args = tuple(ast.literal_eval(a) for a in st.value.args)
            kwargs = {k.arg: ast.literal_eval(k.value) for k in st.value.keywords if k.arg}
        except ValueError as exc:
            raise UnconvertibleAction("non_literal", ast.unparse(st)[:80]) from exc
        out.append(PyCall(f"{f.value.id}.{f.attr}", args, kwargs))
    return out


def _parse_strict(src: str) -> list[PyCall]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return _calls_from_tree(ast.parse(src))


def _parse_chunk(chunk: str) -> list[PyCall]:
    variants = [chunk]
    if '\\"' in chunk:
        variants.append(chunk.replace('\\"', '"'))
    for v in variants:
        try:
            return _parse_strict(v)
        except (SyntaxError, _NotCalls):
            pass
        m = _TYPE_FRAME.fullmatch(v.strip())
        if m:
            return [PyCall("pyautogui.typewrite", (_py_unescape(m.group("body")),))]
    raise UnconvertibleAction("syntax", chunk[:80])


def parse_pyautogui(cmd: str) -> list[PyCall]:
    """Statements of a pyautogui command, in order (imports dropped).

    Valid Python is parsed with ``ast``. Otherwise the command is split into
    statements and each is parsed alone, recovering malformed ``typewrite`` text.
    """
    src = (cmd or "").strip()
    if not src:
        return []
    try:
        return _parse_strict(src)
    except (SyntaxError, _NotCalls):
        pass
    calls: list[PyCall] = []
    for chunk in _CHUNK_SPLIT.split(src):
        if chunk.strip():
            calls.extend(_parse_chunk(chunk.strip()))
    return calls


# --------------------------------------------------------------------------- #
# calls -> computer_use arguments
# --------------------------------------------------------------------------- #
def to_rel(v: float, size: float) -> int:
    """Pixel -> EvoCUA 0..999 grid: ``round(v / size * 999)``, clamped."""
    return min(COORD_MAX, max(0, round(float(v) / float(size) * COORD_MAX)))


def _arg(c: PyCall, i: int, name: str, default=None):
    if name in c.kwargs:
        return c.kwargs[name]
    return c.args[i] if len(c.args) > i else default


def _xy(c: PyCall) -> tuple[Any, Any]:
    x, y = _arg(c, 0, "x"), _arg(c, 1, "y")
    if isinstance(x, (tuple, list)) and y is None and len(x) == 2:
        x, y = x
    return x, y


def _key(k: Any, aliases: dict[str, str]) -> str:
    if not isinstance(k, str):
        raise UnconvertibleAction("key_arg", repr(k)[:40])
    return aliases.get(k, k)


def odd_key(k: str) -> bool:
    """A key name pyautogui cannot press (ProCUA has e.g. 'tab shift' from a bad export)."""
    return not k or any(ch.isspace() for ch in k) and len(k) > 1


_CLICK_ACTION = {("left", 1): "left_click", ("left", 2): "double_click",
                 ("left", 3): "triple_click", ("right", 1): "right_click",
                 ("middle", 1): "middle_click"}
_FIXED_CLICKS = {"pyautogui.doubleClick": "double_click", "pyautogui.tripleClick": "triple_click",
                 "pyautogui.rightClick": "right_click", "pyautogui.middleClick": "middle_click"}


def _click_button(c: PyCall) -> str:
    """``button`` of a click call; positional as in pyautogui's signatures: ``click(x, y,
    clicks, interval, button)``, ``doubleClick`` / ``tripleClick(x, y, interval, button)``."""
    pos = {"pyautogui.click": 4, "pyautogui.doubleClick": 3, "pyautogui.tripleClick": 3}
    i = pos.get(c.name)
    b = _arg(c, i, "button", "left") if i is not None else c.kwargs.get("button", "left")
    return str(b).lower()


def _n_clicks(c: PyCall) -> int:
    return int(_arg(c, 2, "clicks", 1))            # click(x, y, clicks, ...)


def _n_presses(c: PyCall) -> int:
    return int(_arg(c, 1, "presses", 1))           # press(keys, presses, interval)


def _convert_single(c: PyCall, coord: Callable[[Any, Any], list[int]],
                    aliases: dict[str, str]) -> list[dict]:
    n = c.name
    if n == "pyautogui.click" or n in _FIXED_CLICKS:
        if n == "pyautogui.click":
            button, clicks = _click_button(c), _n_clicks(c)
            action = _CLICK_ACTION.get((button, clicks))
            if action is None:
                raise UnconvertibleAction("click_variant", f"button={button} clicks={clicks}")
        else:
            if _click_button(c) != "left" and n != "pyautogui.rightClick":
                raise UnconvertibleAction("click_variant", repr(c.kwargs))
            action = _FIXED_CLICKS[n]
        x, y = _xy(c)
        if x is None or y is None:
            return [{"action": action}]
        return [{"action": action, "coordinate": coord(x, y)}]
    if n == "pyautogui.moveTo":
        x, y = _xy(c)
        if x is None or y is None:
            raise UnconvertibleAction("no_coordinate", n)
        return [{"action": "mouse_move", "coordinate": coord(x, y)}]
    if n == "pyautogui.dragTo":
        if str(c.kwargs.get("button", "left")).lower() != "left":
            raise UnconvertibleAction("drag_button", repr(c.kwargs.get("button")))
        x, y = _xy(c)
        if x is None or y is None:
            raise UnconvertibleAction("no_coordinate", n)
        dur = _arg(c, 2, "duration", None)
        dur = DEFAULT_DRAG_DURATION if dur is None else float(dur)
        return [{"action": "left_click_drag", "coordinate": coord(x, y), "duration": dur}]
    if n == "pyautogui.scroll":
        clicks = _arg(c, 0, "clicks")
        if clicks is None:
            raise UnconvertibleAction("scroll_amount", repr(c))
        x, y = _arg(c, 1, "x"), _arg(c, 2, "y")
        out = []
        if x is not None and y is not None:
            out.append({"action": "mouse_move", "coordinate": coord(x, y)})
        out.append({"action": "scroll", "pixels": float(clicks)})
        return out
    if n == "pyautogui.hscroll":
        raise UnconvertibleAction("hscroll", "EvoCUA's action enum has no hscroll")
    if n in ("pyautogui.typewrite", "pyautogui.write"):
        text = _arg(c, 0, "message")
        if not isinstance(text, str):
            raise UnconvertibleAction("typewrite_list", repr(text)[:40])
        return [{"action": "type", "text": fix_surrogates(text)}]
    if n == "pyautogui.press":
        keys = _arg(c, 0, "keys")
        keys = list(keys) if isinstance(keys, (list, tuple)) else [keys]
        presses = _n_presses(c)
        return [{"action": "key", "keys": [_key(k, aliases)]} for _ in range(presses) for k in keys]
    if n == "pyautogui.hotkey":
        keys = list(c.args[0]) if len(c.args) == 1 and isinstance(c.args[0], (list, tuple)) \
            else list(c.args)
        if not keys:
            raise UnconvertibleAction("key_arg", "empty hotkey")
        return [{"action": "key", "keys": [_key(k, aliases) for k in keys]}]
    if n in ("pyautogui.mouseDown", "pyautogui.mouseUp"):
        raise UnconvertibleAction("mouse_down_up", n)
    raise UnconvertibleAction("unknown_call", n)


@dataclass
class ConvertedAction:
    tool_calls: list[dict]
    dropped_sleeps: int = 0
    odd_keys: bool = False


def pyautogui_to_tool_calls(cmd: str, width: int, height: int, *,
                            aliases: dict[str, str] = KEY_ALIASES) -> ConvertedAction:
    """Convert one ``pyautogui_command`` (pixels) into computer_use argument dicts."""
    calls = parse_pyautogui(cmd)
    real = [c for c in calls if c.name not in _SLEEPS]
    if not real:
        if not calls:
            raise UnconvertibleAction("empty_command")
        secs = sum(float(_arg(c, 0, "secs", 0) or 0) for c in calls)
        return ConvertedAction([{"action": "wait", "time": secs}])

    def coord(x, y):
        return [to_rel(x, width), to_rel(y, height)]

    out: list[dict] = []
    downs: list[str] = []
    ups: list[str] = []

    def flush():
        if downs and ups and ups == downs[::-1]:
            out.append({"action": "key", "keys": list(downs)})
        else:
            if downs:
                out.append({"action": "key_down", "keys": list(downs)})
            if ups:
                out.append({"action": "key_up", "keys": ups[::-1]})
        downs.clear()
        ups.clear()

    for c in real:
        if c.name == "pyautogui.keyDown":
            if ups:
                flush()
            downs.append(_key(_arg(c, 0, "key"), aliases))
        elif c.name == "pyautogui.keyUp":
            ups.append(_key(_arg(c, 0, "key"), aliases))
        else:
            flush()
            out.extend(_convert_single(c, coord, aliases))
    flush()
    odd = any(odd_key(k) for tc in out for k in tc.get("keys", ()))
    return ConvertedAction(out, dropped_sleeps=len(calls) - len(real), odd_keys=odd)


def convert_procua_action(action_type: str, cmd: str, width: int, height: int,
                          *, aliases: dict[str, str] = KEY_ALIASES) -> ConvertedAction:
    """Tool calls for one ProCUA action, terminal / wait types included."""
    if action_type == "done":
        return ConvertedAction([{"action": "terminate", "status": "success"}])
    if action_type == "fail":
        return ConvertedAction([{"action": "terminate", "status": "failure"}])
    if action_type == "wait":
        calls = [c for c in parse_pyautogui(cmd) if c.name in _SLEEPS]
        secs = sum(float(_arg(c, 0, "secs", 0) or 0) for c in calls)
        return ConvertedAction([{"action": "wait", "time": secs}])
    if action_type != "pyautogui":
        raise UnconvertibleAction("action_type", str(action_type))
    return pyautogui_to_tool_calls(cmd, width, height, aliases=aliases)


# --------------------------------------------------------------------------- #
# Reply text
# --------------------------------------------------------------------------- #
def normalize_action_sentence(sentence: str) -> str:
    """One line, no surrounding space, no duplicated ``Action:`` label."""
    try:
        s = fix_surrogates((sentence or "").strip())
    except UnconvertibleAction:          # lone surrogate in free text: replace it
        s = (sentence or "").strip().encode("utf-8", "replace").decode("utf-8")
    s = re.sub(r"\s*\n\s*", " ", s)
    s = re.sub(r"^(?:#+\s*)?Action\s*:\s*", "", s, flags=re.I)
    return s.strip()


def format_tool_call(args: dict) -> str:
    return ("<tool_call>\n"
            + json.dumps({"name": TOOL_NAME, "arguments": args}, ensure_ascii=False)
            + "\n</tool_call>")


def format_reply(action_sentence: str, tool_calls: Sequence[dict]) -> str:
    """The assistant message as it appears in the agent's history (no thinking)."""
    if not tool_calls:
        raise ValueError("a reply needs at least one tool call")
    body = "\n".join(format_tool_call(tc) for tc in tool_calls)
    return f"Action: {normalize_action_sentence(action_sentence)}\n{body}"


# Function name parse_response reports for the first action of a reply without an
# ``Action:`` line ("Performing <name> action").
_FALLBACK_NAME = {"left_click": "click", "right_click": "rightClick", "middle_click": "middleClick",
                  "double_click": "doubleClick", "triple_click": "tripleClick",
                  "mouse_move": "moveTo", "left_click_drag": "dragTo", "scroll": "scroll",
                  "type": "press", "key_down": "keyDown", "key_up": "keyUp", "wait": "wait"}


def fallback_action_sentence(tool_calls: Sequence[dict]) -> str:
    """The low-level instruction the EvoCUA agent itself derives when a reply has no
    ``Action:`` line (``parse_response``): ``Performing <first pyautogui call> action``."""
    tc = tool_calls[0]
    a = tc["action"]
    if a == "key":
        name = "hotkey" if len(tc.get("keys", [])) > 1 else "press"
    elif a == "terminate":
        name = "fail" if tc.get("status") == "failure" else "done"
    else:
        name = _FALLBACK_NAME[a]
    return f"Performing {name} action"


_THINK_END = re.compile(r"</think>|◁/think▷")


def recover_action_sentence(raw_response: str | None) -> str:
    """``Action`` text from the raw response of Kimi-K2.5 (the agent model
    that generated ProCUA-SFT's trajectories) when ``action_generation.action`` is empty."""
    text = _THINK_END.split(raw_response or "")[-1]
    m = re.search(r"##\s*Action\s*:\s*(.*?)\s*(?:##\s*Code|```|$)", text, re.S)
    cand = m.group(1) if m else re.split(r"##\s*Code|```", text)[0]
    return normalize_action_sentence(cand)


# --------------------------------------------------------------------------- #
# Trajectory loading
# --------------------------------------------------------------------------- #
class TrajectoryDropped(ValueError):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass
class ConvertedStep:
    """One agent step in tool-call form; ``screenshot`` is the PRE-action image."""

    index: int
    screenshot: str                  # path relative to the source root
    action: str                      # the ``Action:`` sentence
    tool_calls: list[dict]
    reply: str
    action_type: str = "pyautogui"
    source_code: str = ""            # original pyautogui code
    flags: list[str] = field(default_factory=list)


@dataclass
class ConvertedTrajectory:
    traj_id: str
    source: str                      # "procua"
    instruction: str
    width: int
    height: int
    terminal: str                    # "success" | "failure" | "unfinished"
    steps: list[ConvertedStep]
    meta: dict = field(default_factory=dict)


def procua_traj_id(traj_dir: str | Path, root: str | Path) -> str:
    """``part_X/<run>/<traj>`` relative to the ProCUA root (same id as the dedup list)."""
    return os.path.relpath(str(traj_dir), str(root))


def iter_procua_dirs(root: str | Path) -> Iterator[Path]:
    for p in sorted(Path(root).glob("part_*/*/*/trajectory.json")):
        yield p.parent


def load_procua_trajectory(traj_dir: str | Path, root: str | Path,
                           stats: dict | None = None) -> ConvertedTrajectory:
    """Load and convert one ProCUA trajectory; raises ``TrajectoryDropped``.

    ``stats`` (optional) accumulates per-command counters across calls.
    """
    root = Path(root)
    traj_dir = Path(traj_dir)
    tid = procua_traj_id(traj_dir, root)
    st = stats if stats is not None else {}

    def bump(k, n=1):
        st[k] = st.get(k, 0) + n

    try:
        d = json.loads((traj_dir / "trajectory.json").read_text())
    except (OSError, ValueError) as exc:
        raise TrajectoryDropped("unreadable", repr(exc)) from exc
    md = d.get("metadata") or {}
    setup = md.get("osworld_setup") or {}
    W, H = (int(v) for v in str(md.get("screen_size") or "1920x1080").lower().split("x"))
    acts = [a for s in d.get("steps") or [] for a in s.get("actions") or []]
    if not acts:
        raise TrajectoryDropped("empty")

    initial = traj_dir / "0-0.png"
    if not initial.exists():
        raise TrajectoryDropped("missing_initial_screenshot", str(initial))
    steps: list[ConvertedStep] = []
    for k, a in enumerate(acts):
        atype = a.get("action_type") or ""
        cmd = a.get("pyautogui_command") or ""
        if k == 0:
            pre = os.path.relpath(str(initial), str(root))
        else:
            pre = acts[k - 1].get("screenshot") or ""
            if not pre or not (root / pre).exists():
                raise TrajectoryDropped("missing_screenshot", f"step {k}: {pre!r}")
        if atype in ("done", "fail") and k > 0 and a.get("screenshot") != pre:
            bump("terminal_screenshot_not_repeated")
        if atype in ("done", "fail") and k != len(acts) - 1:
            raise TrajectoryDropped("terminal_not_last", f"step {k}")

        gen = a.get("action_generation") or {}
        sentence = normalize_action_sentence(gen.get("action") or "")
        flags = []
        try:
            conv = convert_procua_action(atype, cmd, W, H)
        except UnconvertibleAction as exc:
            bump(f"unconvertible:{exc.reason}")
            raise TrajectoryDropped(f"unconvertible:{exc.reason}", f"step {k}: {cmd[:120]!r}") from exc
        if not sentence:
            sentence = recover_action_sentence(a.get("raw_response"))
            if sentence:
                bump("recovered_action_sentence")
                flags.append("recovered_action")
            else:
                # Kimi-K2.5 (ProCUA-SFT's agent) wrote code without an action
                # description. Dropping the whole trajectory would bias against long
                # ones (these average 53 steps), so use the agent's own fallback and
                # keep the step out of sampling.
                sentence = fallback_action_sentence(conv.tool_calls)
                bump("fallback_action_sentence")
                flags.append("fallback_action")
        if conv.dropped_sleeps:
            bump("dropped_inline_sleeps", conv.dropped_sleeps)
        if conv.odd_keys:
            flags.append("odd_keys")
            bump("steps_with_odd_keys")
        if len(conv.tool_calls) > 1:
            bump("steps_multi_call")
        steps.append(ConvertedStep(
            index=k, screenshot=pre, action=sentence, tool_calls=conv.tool_calls,
            reply=format_reply(sentence, conv.tool_calls), action_type=atype,
            source_code=cmd, flags=flags))

    last = acts[-1].get("action_type")
    terminal = {"done": "success", "fail": "failure"}.get(last, "unfinished")
    return ConvertedTrajectory(
        traj_id=tid, source="procua", instruction=(d.get("goal") or "").strip(),
        width=W, height=H, terminal=terminal, steps=steps,
        meta={"setup_id": setup.get("id"), "snapshot": setup.get("snapshot"),
              "data_source": setup.get("data_source"), "pipeline": md.get("pipeline")})


# --------------------------------------------------------------------------- #
# Full-history context length
# --------------------------------------------------------------------------- #
def visual_tokens(width: int, height: int) -> int:
    """Visual tokens of one screenshot after the agent's ``smart_resize(factor=32)``."""
    rw, rh = evocua.processed_size(int(width), int(height))
    return (rw // 32) * (rh // 32)


def full_history_context_lengths(tokenizer, instruction: str, replies: Sequence[str],
                                 image_sizes: Sequence[tuple[int, int]]) -> list[int]:
    """Prompt length (tokens) of every step when the agent sends the full history."""
    T = len(image_sizes)
    if T == 0:
        return []
    if len(replies) < T - 1:
        raise ValueError("need a reply for every step but the last")
    msgs = evocua.build_messages(
        instruction, ["AAAA"] * T, list(replies[:T - 1]), history_n=T)
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    parts = text.split("<|im_start|>")
    if parts[0] != "":
        raise ValueError("unexpected text before the first <|im_start|>")
    segs = ["<|im_start|>" + p for p in parts[1:]]
    if len(segs) != 2 * T + 1:
        raise ValueError(f"expected {2 * T + 1} messages, got {len(segs)}")
    n = [len(x) for x in tokenizer(segs, add_special_tokens=False)["input_ids"]]
    vis_cache: dict[tuple[int, int], int] = {}
    ctx: list[int] = []
    acc = n[0]
    for t in range(T):
        size = (int(image_sizes[t][0]), int(image_sizes[t][1]))
        if size not in vis_cache:
            vis_cache[size] = visual_tokens(*size)
        acc += n[1 + 2 * t] + vis_cache[size] - 1      # one <|image_pad|> already counted
        ctx.append(acc + n[-1])
        if t < T - 1:
            acc += n[2 + 2 * t]
    return ctx


# --------------------------------------------------------------------------- #
# Built dataset (<data-dir>/trajectories.jsonl, scripts/build_train_data.py)
# --------------------------------------------------------------------------- #
def screenshot_paths(rec: dict, image_root: str | Path) -> list[Path]:
    """Absolute pre-action screenshot paths of a record."""
    root = Path(image_root)
    return [root / s["screenshot"] for s in rec["steps"]]


def to_evocua_trajectory(rec: dict, image_root: str | Path):
    """An `agent.prompt.EvoCUATrajectory` for one dataset record."""
    from sparsegui.agent.prompt import EvoCUATrajectory
    return EvoCUATrajectory(instruction=rec["instruction"],
                            screenshots=screenshot_paths(rec, image_root),
                            replies=[s["reply"] for s in rec["steps"]], traj_id=rec["id"])
