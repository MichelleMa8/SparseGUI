"""The EvoCUA agent's prompt, screenshot preprocessing and reply parser.

Portions of this file are derived from the official EvoCUA agent
(https://github.com/meituan/EvoCUA, ``mm_agents/evocua/evocua_agent.py``), copyright the
EvoCUA authors and licensed under the Apache License 2.0. The prompt strings are copied
verbatim; the surrounding code was modified (split into standalone functions and adapted
to this package).
"""

from __future__ import annotations

import base64
import json
import logging
import math
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Sequence

from PIL import Image

logger = logging.getLogger("sparsegui.evocua")

# --------------------------------------------------------------------------- #
# prompts (verbatim upstream constants)
# --------------------------------------------------------------------------- #
ACTION_DESCRIPTION = """
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `key_down`: Press and HOLD the specified key(s) down in order (no release). Use this for stateful holds like holding Shift while clicking.
* `key_up`: Release the specified key(s) in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `hscroll`: Performs a horizontal scroll (mapped to regular scroll).
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status.
* `answer`: Answer a question.
"""

DESCRIPTION_PROMPT_TEMPLATE = """Use a mouse and keyboard to interact with a computer, and take screenshots.
* This is an interface to a desktop GUI. You must click on desktop icons to start applications.
* Some applications may take time to start or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on Firefox and a window doesn't open, try wait and taking another screenshot.
{resolution_info}
* Whenever you intend to move the cursor to click on an element like an icon, you should consult a screenshot to determine the coordinates of the element before moving the cursor.
* If you tried clicking on a program or link but it failed to load even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked."""

SYSTEM_PROMPT = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_xml}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>

# Response format

Response format for every step:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block containing only the JSON: {{"name": <function-name>, "arguments": <args-json-object>}}.

Rules:
- Output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything else outside those parts.
- If finishing, use action=terminate in the tool call."""


def build_tools_def(description_prompt):
    return {
        "type": "function",
        "function": {
            "name_for_human": "computer_use",
            "name": "computer_use",
            "description": description_prompt,
            "parameters": {
                "properties": {
                    "action": {
                        "description": ACTION_DESCRIPTION,
                        "enum": [
                            "key",
                            "type",
                            "mouse_move",
                            "left_click",
                            "left_click_drag",
                            "right_click",
                            "middle_click",
                            "double_click",
                            "triple_click",
                            "scroll",
                            "wait",
                            "terminate",
                            "key_down",
                            "key_up",
                        ],
                        "type": "string",
                    },
                    "keys": {
                        "description": "Required only by `action=key`.",
                        "type": "array",
                    },
                    "text": {
                        "description": "Required only by `action=type`.",
                        "type": "string",
                    },
                    "coordinate": {
                        "description": "The x,y coordinates for mouse actions.",
                        "type": "array",
                    },
                    "pixels": {
                        "description": "The amount of scrolling.",
                        "type": "number",
                    },
                    "time": {"description": "The seconds to wait.", "type": "number"},
                    "status": {
                        "description": "The status of the task.",
                        "type": "string",
                        "enum": ["success", "failure"],
                    },
                },
                "required": ["action"],
                "type": "object",
            },
            "args_format": "Format the arguments as a JSON object.",
        },
    }


def resolution_info(coordinate_type: str = "relative", processed_width: int | None = None,
                    processed_height: int | None = None) -> str:
    if coordinate_type == "absolute":
        return f"* The screen's resolution is {processed_width}x{processed_height}."
    return "* The screen's resolution is 1000x1000."


def build_system_prompt(coordinate_type: str = "relative", processed_width: int | None = None,
                        processed_height: int | None = None) -> str:
    """The system prompt exactly as the agent builds it for one step."""
    description_prompt = DESCRIPTION_PROMPT_TEMPLATE.format(
        resolution_info=resolution_info(coordinate_type, processed_width, processed_height))
    return SYSTEM_PROMPT.format(tools_xml=json.dumps(build_tools_def(description_prompt)))


def instruction_prompt(instruction: str, previous_actions_str: str) -> str:
    """Text attached to the first user message (the leading newline is part of it)."""
    return f"""
Please generate the next move according to the UI screenshot, instruction and previous actions.

Instruction: {instruction}

Previous actions:
{previous_actions_str}"""


# --------------------------------------------------------------------------- #
# screenshots
# --------------------------------------------------------------------------- #
RESIZE_FACTOR = 32                       # Qwen3-VL: patch 16 x spatial merge 2
MIN_PIXELS = 56 * 56
MAX_PIXELS = 16 * 16 * 4 * 12800


def round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(height: int, width: int, factor: int = 28, min_pixels: int = MIN_PIXELS,
                 max_pixels: int = 14 * 14 * 4 * 1280, max_long_side: int = 8192):
    """(height, width) divisible by ``factor``, total pixels within [min, max], longest
    side at most ``max_long_side``, aspect ratio approximately kept."""
    # The checks and their messages are kept exactly as upstream, although the messages
    # do not describe the conditions (2 px minimum, aspect ratio 200).
    if height < 2 or width < 2:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    elif max(height, width) / min(height, width) > 200:
        raise ValueError(f"absolute aspect ratio must be smaller than 100, got {height} / {width}")
    if max(height, width) > max_long_side:
        beta = max(height, width) / max_long_side
        height, width = int(height / beta), int(width / beta)
    h_bar = round_by_factor(height, factor)
    w_bar = round_by_factor(width, factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def encode_image(image_content: bytes) -> str:
    return base64.b64encode(image_content).decode("utf-8")


def processed_size(width: int, height: int, factor: int = RESIZE_FACTOR) -> tuple[int, int]:
    """(width, height) the model sees for a ``width x height`` screenshot."""
    resized_height, resized_width = smart_resize(height=height, width=width, factor=factor,
                                                 max_pixels=MAX_PIXELS)
    return resized_width, resized_height


def process_image(image_bytes: bytes, factor: int = RESIZE_FACTOR) -> tuple[str, int, int]:
    """Resize with ``smart_resize`` and re-encode as PNG; returns (b64, w, h).

    No RGB conversion, ``Image.resize`` with Pillow's default filter, always
    re-encoded as PNG (even when the size is unchanged), as the agent does.
    """
    image = Image.open(BytesIO(image_bytes))
    width, height = image.size
    resized_width, resized_height = processed_size(width, height, factor)
    image = image.resize((resized_width, resized_height))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return encode_image(buffer.getvalue()), resized_width, resized_height


def image_data_url(b64: str) -> str:
    return f"data:image/png;base64,{b64}"


# --------------------------------------------------------------------------- #
# reply parsing
# --------------------------------------------------------------------------- #
THINK_END = "</think>"


@dataclass
class ParsedResponse:
    low_level_instruction: str = ""
    actions: list[str] = field(default_factory=list)
    num_tool_calls: int = 0
    errors: list[str] = field(default_factory=list)


def split_thinking(text: str | None) -> tuple[str, str]:
    """Return (reasoning, answer). Without ``</think>`` the reasoning is ''."""
    text = text or ""
    if THINK_END in text:
        reasoning, _, answer = text.rpartition(THINK_END)
        return reasoning.replace("<think>", "").strip(), answer
    return "", text


def relative_to_pixels(
    x: float, y: float, original_width: int, original_height: int
) -> tuple[int, int]:
    """Relative mapping of the agent: 0..999 grid, ``int(x * W / 999)``.

    No clamping: 999 maps to exactly W.
    """
    x_scale = original_width / 999
    y_scale = original_height / 999
    return int(x * x_scale), int(y * y_scale)


def adjust_coordinates(
    x: float,
    y: float,
    original_width: int | None,
    original_height: int | None,
    coordinate_type: str = "relative",
    processed_width: int | None = None,
    processed_height: int | None = None,
) -> tuple[int, int]:
    """Model coordinates -> screen pixels, as the agent maps them."""
    if not (original_width and original_height):
        return int(x), int(y)
    if coordinate_type == "absolute":
        if processed_width and processed_height:
            x_scale = original_width / processed_width
            y_scale = original_height / processed_height
            return int(x * x_scale), int(y * y_scale)
        return int(x), int(y)
    return relative_to_pixels(x, y, original_width, original_height)


def _clean_keys(raw_keys):
    """Key-name cleanup of the agent, verbatim."""
    keys = raw_keys if isinstance(raw_keys, list) else [raw_keys]
    cleaned_keys = []
    for key in keys:
        if isinstance(key, str):
            if key.startswith("keys=["):
                key = key[6:]
            if key.endswith("]"):
                key = key[:-1]
            if key.startswith("['") or key.startswith('["'):
                key = key[2:] if len(key) > 2 else key
            if key.endswith("']") or key.endswith('"]'):
                key = key[:-2] if len(key) > 2 else key
            key = key.strip()
            cleaned_keys.append(key)
        else:
            cleaned_keys.append(key)
    return cleaned_keys


def type_text_to_pyautogui(text: str) -> str:
    """The agent's ``type`` handling: one ``press`` per character."""
    try:
        text = text.encode("latin-1", "backslashreplace").decode("unicode_escape")
    except Exception as e:  # noqa: BLE001 - as the agent does
        logger.error(f"Failed to unescape text: {e}")
    result = ""
    for char in text:
        if char == "\n":
            result += "pyautogui.press('enter')\n"
        elif char == "'":
            result += 'pyautogui.press("\'")\n'
        elif char == "\\":
            result += "pyautogui.press('\\\\')\n"
        elif char == '"':
            result += "pyautogui.press('\"')\n"
        else:
            result += f"pyautogui.press('{char}')\n"
    return result


def parse_response(
    response: str | None,
    original_width: int | None,
    original_height: int | None,
    coordinate_type: str = "relative",
    processed_width: int | None = None,
    processed_height: int | None = None,
) -> ParsedResponse:
    """Parse one model reply. Returns low-level instruction + pyautogui code.

    Special strings in ``actions``: ``WAIT``, ``DONE`` (terminate success or no
    status), ``FAIL`` (terminate failure). Unknown actions are dropped, as
    upstream does.
    """
    parsed = ParsedResponse()
    if response is None or not response.strip():
        return parsed
    _, text = split_thinking(response)
    out = parsed.actions

    def coord(args):
        x, y = args["coordinate"]
        return adjust_coordinates(
            x,
            y,
            original_width,
            original_height,
            coordinate_type,
            processed_width,
            processed_height,
        )

    def process_tool_call(json_str: str) -> None:
        parsed.num_tool_calls += 1
        try:
            tool_call = json.loads(json_str)
            if tool_call.get("name") != "computer_use":
                parsed.errors.append(f"unknown function {tool_call.get('name')!r}")
                return
            args = tool_call["arguments"]
            action = args["action"]
            if action in ("left_click", "click"):
                if "coordinate" in args:
                    x, y = coord(args)
                    out.append(f"pyautogui.click({x}, {y})")
                else:
                    out.append("pyautogui.click()")
            elif action == "right_click":
                if "coordinate" in args:
                    x, y = coord(args)
                    out.append(f"pyautogui.rightClick({x}, {y})")
                else:
                    out.append("pyautogui.rightClick()")
            elif action == "middle_click":
                if "coordinate" in args:
                    x, y = coord(args)
                    out.append(f"pyautogui.middleClick({x}, {y})")
                else:
                    out.append("pyautogui.middleClick()")
            elif action == "double_click":
                if "coordinate" in args:
                    x, y = coord(args)
                    out.append(f"pyautogui.doubleClick({x}, {y})")
                else:
                    out.append("pyautogui.doubleClick()")
            elif action == "triple_click":
                if "coordinate" in args:
                    x, y = coord(args)
                    out.append(f"pyautogui.tripleClick({x}, {y})")
                else:
                    out.append("pyautogui.tripleClick()")
            elif action == "type":
                out.append(type_text_to_pyautogui(args.get("text", "")))
            elif action == "key":
                keys = _clean_keys(args.get("keys", []))
                keys_str = ", ".join([f"'{key}'" for key in keys])
                if len(keys) > 1:
                    out.append(f"pyautogui.hotkey({keys_str})")
                else:
                    out.append(f"pyautogui.press({keys_str})")
            elif action == "key_down":
                for k in _clean_keys(args.get("keys", [])):
                    out.append(f"pyautogui.keyDown('{k}')")
            elif action == "key_up":
                for k in reversed(_clean_keys(args.get("keys", []))):
                    out.append(f"pyautogui.keyUp('{k}')")
            elif action == "scroll":
                out.append(f"pyautogui.scroll({args.get('pixels', 0)})")
            elif action == "wait":
                out.append("WAIT")
            elif action == "terminate":
                # success -> DONE, failure -> FAIL, missing status -> DONE.
                status = args.get("status", "success")
                out.append("FAIL" if str(status).lower() == "failure" else "DONE")
            elif action == "mouse_move":
                if "coordinate" in args:
                    x, y = coord(args)
                    out.append(f"pyautogui.moveTo({x}, {y})")
                else:
                    out.append("pyautogui.moveTo(0, 0)")
            elif action == "left_click_drag":
                if "coordinate" in args:
                    x, y = coord(args)
                    duration = args.get("duration", 0.5)
                    out.append(f"pyautogui.dragTo({x}, {y}, duration={duration})")
                else:
                    out.append("pyautogui.dragTo(0, 0)")
            else:
                parsed.errors.append(f"unsupported action {action!r}")
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
            logger.error(f"Failed to parse tool call: {e}")
            parsed.errors.append(f"{type(e).__name__}: {e}")

    # Line scanner of the agent.
    inside_tool_call = False
    current_tool_call: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith("action:"):
            if not parsed.low_level_instruction:
                parsed.low_level_instruction = line.split("Action:")[-1].strip()
            continue
        if line.startswith("<tool_call>"):
            inside_tool_call = True
            continue
        elif line.startswith("</tool_call>"):
            if current_tool_call:
                process_tool_call("\n".join(current_tool_call))
                current_tool_call = []
            inside_tool_call = False
            continue
        if inside_tool_call:
            current_tool_call.append(line)
            continue
        if line.startswith("{") and line.endswith("}"):
            try:
                json_obj = json.loads(line)
                if "name" in json_obj and "arguments" in json_obj:
                    process_tool_call(line)
            except json.JSONDecodeError:
                pass
    if current_tool_call:
        process_tool_call("\n".join(current_tool_call))

    if not parsed.low_level_instruction and out:
        first_action = out[0]
        if "." in first_action:
            action_type = first_action.split(".", 1)[1].split("(", 1)[0]
        else:
            action_type = first_action.lower()
        parsed.low_level_instruction = f"Performing {action_type} action"
    return parsed


# --------------------------------------------------------------------------- #
# chat request layout
# --------------------------------------------------------------------------- #
def low_level_instruction(response: str) -> str:
    """The ``Action:`` line the agent stores for "Previous actions"."""
    return parse_response(response, None, None).low_level_instruction


def previous_actions_text(actions: Sequence[str], step: int, history_n: int) -> str:
    """The steps before the screenshot window, or ``None``."""
    previous_actions = []
    history_start_idx = max(0, step - history_n)
    for i in range(history_start_idx):
        if i < len(actions):
            previous_actions.append(f"Step {i+1}: {actions[i]}")
    return "\n".join(previous_actions) if previous_actions else "None"


def image_item(b64: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": image_data_url(b64)}}


def build_messages(instruction: str, screenshots: Sequence[str], responses: Sequence[str],
                   history_n: int, actions: Sequence[str] | None = None,
                   system_prompt: str | None = None) -> list[dict[str, Any]]:
    """The agent's chat request after ``len(responses)`` steps: system prompt, the last
    ``history_n`` screenshots with their replies, and the current screenshot."""
    if len(screenshots) != len(responses) + 1:
        raise ValueError(f"need len(screenshots) == len(responses) + 1, got "
                         f"{len(screenshots)} and {len(responses)}")
    if history_n < 0:
        raise ValueError("history_n must be >= 0")
    if actions is None:
        actions = [low_level_instruction(r) for r in responses]
    if system_prompt is None:
        system_prompt = build_system_prompt()
    step = len(actions)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]}]
    task_text = instruction_prompt(instruction, previous_actions_text(actions, step, history_n))
    history_len = min(history_n, len(responses))
    if history_len > 0:
        first = len(responses) - history_len          # index of the oldest kept step
        for i in range(history_len):
            index = first + i
            content = [image_item(screenshots[index])]
            if i == 0:
                content.append({"type": "text", "text": task_text})
            messages.append({"role": "user", "content": content})
            messages.append({"role": "assistant",
                             "content": [{"type": "text", "text": responses[index]}]})
    current = [image_item(screenshots[-1])]
    if history_len == 0:
        current.append({"type": "text", "text": task_text})
    messages.append({"role": "user", "content": current})
    return messages
