"""serve/frontend.py - plan v0.3 P8: the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template (pack `tokenizer/chat_template.jinja`) exactly as Hugging Face
    does (checked against the pack's `chat_golden.json`, 10 cases incl. thinking and tools),
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    the template's XML form (`<tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>`),
    never emitting a partial tag to the client.

Design note: plan v0.3 describes a single C++ process. The frontend is Python first because the template is Jinja
and the formats change often; the engine boundary is token ids in, text deltas out, which keeps a later C++ port
(or a pybind wrapper) a local change.
"""
from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.sandbox import ImmutableSandboxedEnvironment


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the request's messages (e.g. "No user query found in messages."): a ValueError, so the
    client gets a 400 with the template's message instead of a dropped connection (#365)."""


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)


# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   ("text", "input_text", None))


IMAGE_PARTS = ("image_url", "input_image", "image")
# audio (a model whose encoder file has an audio encoder, MiMo-V2.6-Flash): OpenAI {"type": "input_audio",
# "input_audio": {"data": <base64>, "format": "wav" | "mp3" | "flac"}}, vLLM-style {"type": "audio_url", "audio_url":
# {"url": ...}}, and the template's own {"type": "audio", "source": ...}
AUDIO_PARTS = ("input_audio", "audio_url", "audio")
AUDIO_MIME = {"wav": "audio/wav", "mp3": "audio/mpeg", "flac": "audio/flac"}

# Thinking levels.  The model's template knows low, medium and xhigh (its default; "high" means xhigh), and
# enable_thinking=false for none.  Clients spell these many ways; everything maps onto those four.
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None,
          "low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh", "max": "xhigh", "maximum": "xhigh"}


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium or high")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K low, under 8K medium, else high."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "medium" if n < 8192 else "xhigh"}


def _has_image(content) -> bool:
    """True when the content has an image or an audio part (either needs the template's list form)."""
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + AUDIO_PARTS
                                             for p in content)


def _audio_source(part: dict) -> str:
    """An audio part's source as one string (a data: URL, an http(s) URL or a local file path)."""
    if part.get("type") == "audio" and isinstance(part.get("source"), str):
        return part["source"]
    if part.get("type") == "input_audio":
        a = part.get("input_audio") or {}
        if isinstance(a, dict) and a.get("data"):
            fmt = str(a.get("format") or "wav").lower()
            return f"data:{AUDIO_MIME.get(fmt, 'audio/' + fmt)};base64,{a['data']}"
        return ""
    url = part.get("audio_url") or part.get("source")
    if isinstance(url, dict):
        url = url.get("url") or url.get("data")
    return url or ""


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no image (unchanged behaviour), otherwise the
    template's list form - text items and image items, in order - whose image items carry their source."""
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in AUDIO_PARTS:
            items.append({"type": "audio", "source": _audio_source(part)})
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [src for kind, src in media_of(messages) if kind == "image"]


def media_of(messages: list[dict]) -> list[tuple[str, str]]:
    """The image and audio items of the rendered conversation as (kind, source), in prompt order."""
    return [(item["type"], item["source"]) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if isinstance(item, dict) and item.get("type") in ("image", "audio")]


# #537: a literal <think> / </think> inside a message's text is plain text, not the model's reasoning markers.  The
# tokenizer matches those two strings as their special tokens everywhere (GGUF token type 4, as llama.cpp does), so
# a user quoting "</think>" used to hand the model a real end-of-reasoning token.  Before the template is rendered
# they are swapped for these private-use characters, and the server encodes the spans they mark as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
THINK_MARKS = {v: k for k, v in THINK_TAGS.items()}
# DeepSeek-V4.1-Flash's image token, spelled in a message's text: marked the same way (mark_image_literals), so the
# prompt keeps it as text instead of a 400 (the model's encoding.py rejects it) or an image slot without an image
DS41_IMAGE = "<｜deepseek_image｜>"
DS41_IMAGE_MARK = "\U000F0E03"
THINK_MARKS[DS41_IMAGE_MARK] = DS41_IMAGE


def _mark(text: str) -> str:
    for tag, mark in THINK_TAGS.items():
        text = text.replace(tag, mark)
    return text


def _mark_deep(v):
    if isinstance(v, str):
        return _mark(v)
    if isinstance(v, dict):
        return {k: _mark_deep(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x) for x in v]
    return v


def _has_tag(v) -> bool:
    if isinstance(v, str):
        return "<think>" in v or "</think>" in v
    if isinstance(v, dict):
        return any(_has_tag(x) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x) for x in v)
    return False


def mark_think_literals(messages: list[dict], tools: list[dict] | None):
    """#537: (messages, tools) with every literal <think> / </think> in their text swapped for THINK_TAGS' marks, and
    whether there was one (None: no change, the same objects back - a prompt without them renders as it always did).
    An assistant message whose content opens with a whole <think>...</think> block (clients that send the reasoning
    inline) keeps that one block as the model's markers, as before."""
    if not _has_tag(messages) and not _has_tag(tools):
        return messages, tools, False
    out = []
    for m in messages:
        m = dict(m)
        content = m.get("content")
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v)
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = content[:i] + _mark(content[i:j]) + "</think>" + _mark(content[j + len("</think>"):])
        out.append(m)
    return out, _mark_deep(tools), True


_THINK_MARK_RE = re.compile("|".join(THINK_MARKS))


def _mark_image_deep(v):
    if isinstance(v, str):
        return v.replace(DS41_IMAGE, DS41_IMAGE_MARK)
    if isinstance(v, dict):
        return {k: _mark_image_deep(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_image_deep(x) for x in v]
    return v


def mark_image_literals(messages: list[dict]) -> tuple[list[dict], bool]:
    """(messages with every literal DS41_IMAGE swapped for its mark, whether there was one); unmark_think_literals
    turns it back into text the server encodes as plain."""
    marked = [{k: v if k == "role" else _mark_image_deep(v) for k, v in m.items()} for m in messages]
    if marked == messages:
        return messages, False
    return marked, True


def unmark_think_literals(prompt: str) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with THINK_TAGS' marks turned back into the tags' text, and the (start, end) spans of those
    tags in it: the server encodes them as ordinary text (the tokenizer's encode_plain_spans)."""
    out, spans, pos, n = [], [], 0, 0
    for m in _THINK_MARK_RE.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = THINK_MARKS[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """#460: a request's "messages" (or a message's "tool_calls") as a list of objects.  Some clients send the array
    double-encoded, as a JSON string, which used to be iterated character by character and crashed on m.get: such a
    string is decoded.  Anything that is still not a list of objects is a ValueError, which the server answers with
    a 400 naming the field.  None (or no field) is an empty list, as a missing field always was."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """#592: a request's "tools" as a list of tool objects, each with a name - in the OpenAI shape
    {"type": "function", "function": {"name": ...}} (`wrapper` "function"; a bare {"name": ...} is still taken), or
    in the Anthropic shape {"name": ...} (`wrapper` None).  A value that is not (a string such as "auto", a list of
    names, an object without a name) is a ValueError - a 400 naming the field - where it used to take the request
    thread down with no reply at all.  No value (or an empty one) is no tools, as always."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
    return tools


def openai_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content")) if role in ("user", "tool", "assistant") else _text_of(m.get("content"))}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                args = fn.get("arguments")
                if isinstance(args, str):               # the template requires a mapping, not a JSON string
                    args = json.loads(args) if args.strip() else {}
                calls.append({"function": {"name": fn.get("name"), "arguments": args or {}}})
            out["tool_calls"] = calls
        messages.append(out)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    kwargs.update(effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort")))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    return _late_system_to_user(messages), tools, kwargs


def anthropic_to_messages(req: dict, think_unasked: bool = True,
                          explicit: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, template tools, template kwargs).  `think_unasked`: a request
    without "thinking", an effort or a budget gets the template's default (it thinks), as through 0.1.31; False
    renders it without thinking (#278, the config's "anthropic_thinking": "on_request").  `explicit` (the config's
    "anthropic_thinking": "explicit"): only a "thinking" block (or a reasoning_budget_tokens) asks for thinking, as
    on Anthropic's API; an effort alone sets no level.  Claude Code with thinking off sends an effort and no block."""
    messages = []
    system = req.get("system")
    if system:
        messages.append({"role": "system", "content": _text_of(system)})
    for m in _object_list(req.get("messages"), "messages"):
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_image(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls = [], [], []
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"), "arguments": block.get("input") or {}}})
            elif kind == "tool_result":
                messages.append({"role": "tool", "content": _text_of(block.get("content"))})
        if text or calls or reasoning:
            out = {"role": m["role"], "content": "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("input_schema", {})}
             for t in _tool_list(req.get("tools"), None)] or None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif explicit and thinking is None and not req.get("reasoning_budget_tokens"):
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not req.get("reasoning_budget_tokens") and not think_unasked:
        # Opt-in (the config's "anthropic_thinking": "on_request"; the default thinks as 0.1.31 did, since a
        # client that never asks would otherwise lose the thinking on every turn).  Anthropic's thinking is
        # opt-in there. Claude Code's helper calls (a session title, a topic check) ask for none
        # and allow a few dozen tokens, which the model otherwise spent thinking and answered with no text at all.
        # A config's reasoning_effort still applies: Service.with_shared sets output_config before this runs.  A
        # request that gives its own reasoning_budget_tokens (#123) asks for thinking, so it thinks as before.
        kwargs["enable_thinking"] = False
    return _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
FUNC_END = "</function>"


def param_end(text: str, final: bool = False) -> int:
    """Where a parameter value in `text` ends: the first `</parameter>` followed (after whitespace) by the next
    `<parameter=` or `</function>` - the same text inside a value (a file that documents the call format, #210) is
    part of the value.  -1: none yet; -2: a candidate whose follower has not arrived (streaming; `final` accepts it)."""
    at = text.find(PARAM_END)
    while at >= 0:
        after = text[at + len(PARAM_END):].lstrip()
        if after.startswith(("<parameter=", FUNC_END)):
            return at
        if not after or "<parameter=".startswith(after) or FUNC_END.startswith(after):
            return at if final else -2
        at = text.find(PARAM_END, at + 1)
    return -1


def call_end(text: str) -> int:
    """Where a tool call's body ends (#210): the `</tool_call>` after the call's own `</function>`, found by walking
    its parameters with param_end, so a value may contain either tag.  -1: not complete yet.  A body that is not in
    the call format ends at the first `</tool_call>`, as before."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:])
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>` -> ToolCall. Values are JSON-decoded
    when the tool's schema says the parameter is not a string (or, without a schema, when they parse as JSON
    objects/arrays/numbers/booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")]
    rest = body[body.index(">") + 1:]
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        end = param_end(rest, final=True)
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        declared = (props.get(pname) or {}).get("type")
        if declared == "string":
            args[pname] = value
        else:
            try:
                args[pname] = json.loads(value)
            except ValueError:
                args[pname] = value
    return ToolCall(name=name, arguments=args)


# GLM-5.3-Flash writes its calls as `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`: a
# string value raw, any other JSON (its template's tojson), no newlines around either.
ARG_KEY, ARG_KEY_END, ARG_VAL, ARG_VAL_END = "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"


def glm_value_end(text: str, final: bool = False) -> int:
    """param_end for GLM: the first `</arg_value>` followed (after whitespace) by the next `<arg_key>` or the
    `</tool_call>` - or the next call's `<tool_call>`: Ling-3.2-air sometimes leaves out the `</tool_call>` between
    two calls (its file content then took the next call's tags along).  -1: none yet; -2: a candidate whose follower
    has not arrived (`final` accepts it)."""
    at = text.find(ARG_VAL_END)
    while at >= 0:
        after = text[at + len(ARG_VAL_END):].lstrip()
        if after.startswith((ARG_KEY, CALL_END, CALL_START)):
            return at
        if not after or ARG_KEY.startswith(after) or CALL_END.startswith(after) or CALL_START.startswith(after):
            return at if final else -2
        at = text.find(ARG_VAL_END, at + 1)
    return -1


def glm_call_end(text: str) -> int:
    """call_end for GLM: where the call's `</tool_call>` is, walking its values so one may contain the tag - or, when
    a value is followed by the next `<tool_call>` (the end tag left out), where that one starts."""
    k, e = text.find(ARG_KEY), text.find(CALL_END)
    if k < 0 or 0 <= e < k:
        return e
    pos = k
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith(ARG_KEY):
            m = text.find(ARG_KEY_END, pos)
            if m < 0:
                return -1
            pos = m + len(ARG_KEY_END)
            rest = text[pos:]
            s = rest.lstrip()
            pos += len(rest) - len(s)
            if not s.startswith(ARG_VAL):
                return -1 if not s or ARG_VAL.startswith(s) else text.find(CALL_END, pos)
            pos += len(ARG_VAL)
            end = glm_value_end(text[pos:])
            if end < 0:
                return -1
            pos += end + len(ARG_VAL_END)
        elif s.startswith((CALL_END, CALL_START)):
            return pos
        elif not s or ARG_KEY.startswith(s) or CALL_END.startswith(s) or CALL_START.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def glm_call_name(body: str) -> str:
    return body.split(ARG_KEY, 1)[0].strip()


def parse_glm_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...` -> ToolCall; values JSON-decoded as parse_tool_call's."""
    name = glm_call_name(body)
    if not name or "<" in name:
        raise ValueError("malformed tool call: " + body[:80])
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    rest = body[body.find(ARG_KEY):] if ARG_KEY in body else ""
    args = {}
    while ARG_KEY in rest:
        rest = rest[rest.index(ARG_KEY) + len(ARG_KEY):]
        if ARG_KEY_END not in rest:
            break
        pname = rest[:rest.index(ARG_KEY_END)].strip()
        rest = rest[rest.index(ARG_KEY_END) + len(ARG_KEY_END):]
        v = rest.find(ARG_VAL)
        if v < 0:
            break
        rest = rest[v + len(ARG_VAL):]
        end = glm_value_end(rest, final=True)
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(ARG_VAL_END):] if end >= 0 else ""
        if (props.get(pname) or {}).get("type") == "string":
            args[pname] = value
        else:
            try:
                args[pname] = json.loads(value)
            except ValueError:
                args[pname] = value
    return ToolCall(name=name, arguments=args)


# Hy4-flash writes GLM's call format with its own tags - each one token, so whole in any delta:
#   <tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>K</arg_key:opensource>
#   <arg_value:opensource>V</arg_value:opensource>...</tool_call:opensource>...</tool_calls:opensource>
# and reasoning up to </think:opensource>.  The tags are mapped onto GLM's (the block's wrapper dropped).
HY4_TAGS = {"<think:opensource>": "<think>", "</think:opensource>": THINK_END, "<tool_calls:opensource>": "",
            "</tool_calls:opensource>": "", "<tool_call:opensource>": CALL_START, "</tool_call:opensource>": CALL_END,
            "<arg_key:opensource>": ARG_KEY, "</arg_key:opensource>": ARG_KEY_END,
            "<arg_value:opensource>": ARG_VAL, "</arg_value:opensource>": ARG_VAL_END}
_HY4_TAG_RE = re.compile("|".join(re.escape(t) for t in HY4_TAGS))


def hy4_tags(text: str) -> str:
    return _HY4_TAG_RE.sub(lambda m: HY4_TAGS[m.group(0)], text) if ":opensource>" in text else text


# MiniMax-M3.1-Flash: reasoning in <mm:think>...</mm:think> (the template's adaptive mode: the model opens it itself,
# or answers right away - a reply may start with the closing tag alone), tool calls as XML whose every tag carries the
# namespace token ]<]minimax[>[ (a special token, so a tag can never come from text):
#   NS<tool_call>\n NS<invoke name="NAME"> NS<param>value NS</param> ... NS</invoke>\n ... NS</tool_call>
# One block may hold several invokes; a value with nested NS<key>...NS</key> elements is an object, one made of
# NS<item>...NS</item> elements a list (the template's to_xml).
MM_NS = "]<]minimax[>["
MM_CALL_START, MM_CALL_END = MM_NS + "<tool_call>", MM_NS + "</tool_call>"
MM_INVOKE, MM_INVOKE_END = MM_NS + '<invoke name="', MM_NS + "</invoke>"
MM_THINK_START, MM_THINK_END = "<mm:think>", "</mm:think>"


def mm_find_close(text: str, tag: str) -> int:
    """Where `tag`'s closing NS</tag> is in `text` (which starts inside the element), nested same-name elements
    skipped; -1: not there yet."""
    open_t, close_t = MM_NS + "<" + tag + ">", MM_NS + "</" + tag + ">"
    depth, pos = 0, 0
    while True:
        c = text.find(close_t, pos)
        if c < 0:
            return -1
        o = text.find(open_t, pos)
        if 0 <= o < c:
            depth += 1
            pos = o + len(open_t)
            continue
        if depth == 0:
            return c
        depth -= 1
        pos = c + len(close_t)


def mm_parse_value(text: str, schema: dict | None = None):
    """A value as the template's to_xml wrote it -> JSON: nested NS elements become an object (or, all <item>, a
    list); a scalar is the text for a "string" schema, else JSON when it parses (numbers, booleans), else the text."""
    schema = schema or {}
    if MM_NS + "<" not in text:
        if schema.get("type") == "string":
            return text
        try:
            return json.loads(text)
        except ValueError:
            return text
    items, pos = [], 0
    while True:
        i = text.find(MM_NS + "<", pos)
        if i < 0:
            break
        g = text.find(">", i + len(MM_NS))
        if g < 0:
            break
        tag = text[i + len(MM_NS) + 1:g]
        if tag.startswith("/"):
            pos = g + 1
            continue
        close = mm_find_close(text[g + 1:], tag)
        if close < 0:
            items.append((tag, text[g + 1:]))
            break
        items.append((tag, text[g + 1:g + 1 + close]))
        pos = g + 1 + close + len(MM_NS) + len(tag) + 3
    if items and all(t == "item" for t, _ in items) and schema.get("type") != "object":
        sub = schema.get("items") if isinstance(schema.get("items"), dict) else {}
        return [mm_parse_value(v, sub) for _, v in items]
    props = schema.get("properties") or {}
    return {t: mm_parse_value(v, props.get(t)) for t, v in items}


# DeepSeek-V4.1-Flash (its encoding.py, vendored as serve/ds41_encoding.py): reasoning up to </think> (the prompt opens
# it), then the answer, then - after exactly "\n\n" - at most one DSML block, whose tags all carry the special token
# ｜DSML｜ (so they can never come from text) and whose values are raw text up to their closing tag:
#   \n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="P" string="true">VALUE</｜DSML｜ parameter>\n
#   ...</｜DSML｜ invoke>\n<｜DSML｜ invoke name="NAME2">\n...</｜DSML｜ invoke>\n</｜DSML｜ calls>
# string="true": VALUE is the string itself; string="false": VALUE is JSON (numbers, booleans, arrays, objects).
DS_DSML = "｜DSML｜"
DS_CALLS, DS_CALLS_END = "<" + DS_DSML + " calls>", "</" + DS_DSML + " calls>"
DS_INVOKE, DS_INVOKE_END = "<" + DS_DSML + ' invoke name="', "</" + DS_DSML + " invoke>"
DS_PARAM, DS_PARAM_END = "<" + DS_DSML + ' parameter name="', "</" + DS_DSML + " parameter>"
# encoding.py's own pattern is name="(.*?)" string="(true|false)">; a missing or other string attribute is typed by the
# tool's schema instead of failing the call
DS_PARAM_RE = re.compile(re.escape(DS_PARAM) + r'(.*?)"(?:\s+string="([^"]*)")?\s*>', re.DOTALL)


def ds_parse_value(text: str, string: str | None, schema: dict | None = None):
    """A parameter value -> JSON, as encoding.decode_dsml_to_arguments does: string="true" is the text itself,
    string="false" its JSON (text that does not parse - which encoding.py would splice into invalid JSON - stays the
    text).  Without the attribute the schema decides, then whether the text parses."""
    if string == "true" or (string != "false" and (schema or {}).get("type") == "string"):
        return text
    try:
        return json.loads(text)
    except ValueError:
        return text


_DS_TAG_RE = re.compile("</?" + re.escape(DS_DSML))


def _ds_next_tag(s: str) -> int:
    """Where the next DSML tag starts in `s` after its first character (stray text is skipped up to it); -1: none."""
    m = _DS_TAG_RE.search(s, 1)
    return m.start() if m else -1


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 fmt: str = "qwen", open_reasoning: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.glm = fmt in ("glm", "hy4", "ling")   # the call format: Qwen's <function=...> or GLM's <arg_key>
        self.hy = fmt == "hy4"                  # Hy4-flash: GLM's calls with ":opensource" tags (see HY4_TAGS)
        self.mm = fmt == "minimax"              # MiniMax-M3: <mm:think>, namespaced XML calls (see MM_NS)
        self.ds = fmt == "deepseek41"           # DeepSeek-V4.1: DSML calls (see DS_DSML)
        self.think_end = MM_THINK_END if self.mm else THINK_END
        self.think_start = MM_THINK_START if self.mm else "<think>"
        self.call_start = MM_CALL_START if self.mm else DS_CALLS if self.ds else CALL_START
        # MiniMax, and a Qwen-format template whose generation prompt does not open the reasoning (MiMo-V2.6: the
        # model writes <think> itself; open_reasoning): the reply may still open its reasoning (or skip it)
        self.mm_open = (self.mm or open_reasoning) and thinking
        self.mstate, self.mparam, self.margs, self.mstring = "between", None, {}, None
        self.buf = ""
        self.lead = False
        self.schemas = {t.get("name"): t for t in tools or []}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        self._reset_scan()
        # what the reply has said so far: its reasoning text, and whether anything else (an answer, a call) came
        self.reasoning_text = []
        self.answered = False

    def _seen(self, out: list[Event]) -> list[Event]:
        for ev in out:
            if ev.kind == "reasoning":
                self.reasoning_text.append(ev.text)
            elif ev.kind != "reasoning" and (ev.kind != "content" or ev.text.strip()):
                self.answered = True
        return out

    def unclosed_answer(self) -> str | None:
        """MiMo-V2.6 sometimes writes a whole short answer (a transcription) inside a <think> it never closes and
        then ends: the text a client would otherwise not show as the answer at all.  None when the reply answered."""
        text = "".join(self.reasoning_text).strip()
        return text if self.state == "reasoning" and not self.answered and text else None

    def _reset_scan(self):
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.sclosed = False         # GLM: self.buf is the whole body (its </tool_call> has arrived)

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        if self.glm:
            return self._scan_glm()
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b]
                self.scall = ToolCall(name=name, arguments={})
                props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                self.sdeclared = {k: (v or {}).get("type") for k, v in props.items()}
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end = param_end(rest)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    continue
                # an undecided </parameter> (-2) is held from its start, like a tag still arriving
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # may be the trailing newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                end = param_end(rest)
                if end < 0:
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                try:
                    v = json.loads(value)
                except ValueError:
                    v = value
                args(json.dumps(v, ensure_ascii=False))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
            else:
                return out

    def _scan_glm(self) -> list[Event]:
        """_scan for GLM's format: the name ends at the first <arg_key> (or the body's end), the arguments at the
        body's end."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                a = rest.find(ARG_KEY)
                if a < 0 and not self.sclosed:
                    return out
                name = (rest[:a] if a >= 0 else rest).strip()
                self.scall = ToolCall(name=name, arguments={})
                props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                self.sdeclared = {k: (v or {}).get("type") for k, v in props.items()}
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += a if a >= 0 else len(rest)
                self.ss = "between"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if stripped.startswith(ARG_KEY):
                    m = stripped.find(ARG_KEY_END)
                    if m < 0:
                        return out
                    after = stripped[m + len(ARG_KEY_END):]
                    val = after.lstrip()
                    if not val.startswith(ARG_VAL):
                        return out      # its <arg_value> still arriving (or malformed: the final parse decides)
                    pname = stripped[len(ARG_KEY):m].strip()
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += m + len(ARG_KEY_END) + len(after) - len(val) + len(ARG_VAL)
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss = "str"
                    else:
                        self.ss = "raw"
                elif not stripped and self.sclosed:
                    args("}")
                    self.ss = "done"
                else:
                    return out
            elif self.ss == "str":
                end = glm_value_end(rest, final=self.sclosed)
                if end >= 0:
                    args(json.dumps(rest[:end])[1:-1] + '"')
                    self.sp += end + len(ARG_VAL_END)
                    self.ss = "between"
                    continue
                safe = rest.find(ARG_VAL_END) if end == -2 else len(rest) - self._hold(rest, (ARG_VAL_END,))
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "raw":
                end = glm_value_end(rest, final=self.sclosed)
                if end < 0:
                    return out
                value = rest[:end]
                try:
                    v = json.loads(value)
                except ValueError:
                    v = value
                args(json.dumps(v, ensure_ascii=False))
                self.sp += end + len(ARG_VAL_END)
                self.ss = "between"
            else:
                return out

    def _mm_call(self, final: bool = False) -> list[Event]:
        """MiniMax's call block (after its NS<tool_call>): each invoke as tool_start, its arguments streamed (string
        parameters as they arrive, other values whole), then its tool_call; NS</tool_call> back to content.  With
        `final` (the output ended): an invoke whose arguments are all there is completed."""
        out = []

        def args(text):
            if text and self.stream_tools:
                out.append(Event("tool_args", text, call=self.scall))
        while True:
            b = self.buf
            if self.mstate == "between":                 # between invokes
                s = b.lstrip()
                if s.startswith(MM_CALL_END):
                    self.buf = s[len(MM_CALL_END):]
                    self.state, self.lead = "content", True
                    return out
                if s.startswith(MM_INVOKE):
                    q = s.find('">', len(MM_INVOKE))
                    if q < 0:
                        self.buf = s
                        return out
                    name = s[len(MM_INVOKE):q]
                    self.scall = ToolCall(name=name, arguments={})
                    props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                    self.sdeclared = props
                    self.sfirst, self.margs = True, {}
                    if self.stream_tools:
                        out.append(Event("tool_start", call=self.scall))
                    args("{")
                    self.buf = s[q + 2:]
                    self.mstate = "params"
                    continue
                if not s or any(t.startswith(s) for t in (MM_CALL_END, MM_INVOKE)):
                    self.buf = s
                    return out
                k = s.find(MM_NS, 1)                     # stray text between invokes: skipped
                self.buf = s[k:] if k > 0 else ""
                if k <= 0:
                    return out
            elif self.mstate == "params":
                s = b.lstrip()
                if s.startswith(MM_INVOKE_END):
                    args("}")
                    call = ToolCall(name=self.scall.name, arguments=self.margs)
                    call.id = self.scall.id
                    out.append(Event("tool_call", call=call))
                    self.buf = s[len(MM_INVOKE_END):]
                    self.mstate, self.scall = "between", None
                    continue
                if s.startswith(MM_NS + "<") and not s.startswith(MM_NS + "</"):
                    g = s.find(">", len(MM_NS))
                    if g < 0:
                        self.buf = s
                        return out
                    self.mparam = s[len(MM_NS) + 1:g]
                    args(("" if self.sfirst else ",") + json.dumps(self.mparam) + ":")
                    self.sfirst = False
                    self.buf = s[g + 1:]
                    self.mval = ""
                    if (self.sdeclared.get(self.mparam) or {}).get("type") == "string":
                        args('"')
                        self.mstate = "str"
                    else:
                        self.mstate = "raw"
                    continue
                if not final and (not s or MM_INVOKE_END.startswith(s) or (MM_NS + "<").startswith(s)):
                    self.buf = s
                    return out
                if s.startswith(MM_CALL_END) or final:   # the block ends inside an invoke: complete it
                    args("}")
                    call = ToolCall(name=self.scall.name, arguments=self.margs)
                    call.id = self.scall.id
                    out.append(Event("tool_call", call=call))
                    self.mstate, self.scall = "between", None
                    self.buf = s
                    if final:
                        return out
                    continue
                k = s.find(MM_NS, 1)                     # stray text between parameters: skipped
                self.buf = s[k:] if k > 0 else ""
                if k <= 0:
                    return out
            elif self.mstate == "str":                   # a string parameter: streamed until NS</param>
                end_tag = MM_NS + "</" + self.mparam + ">"
                i = b.find(end_tag)
                if i >= 0:
                    self.mval += b[:i]
                    args(json.dumps(b[:i])[1:-1] + '"')
                    self.margs[self.mparam] = self.mval
                    self.buf = b[i + len(end_tag):]
                    self.mstate = "params"
                    continue
                safe = len(b) - self._hold(b, (end_tag,))
                if final:
                    safe = len(b)
                if safe > 0:
                    self.mval += b[:safe]
                    args(json.dumps(b[:safe])[1:-1])
                    self.buf = b[safe:]
                if final:
                    args('"')
                    self.margs[self.mparam] = self.mval
                    self.mstate = "params"
                    continue
                return out
            else:                                        # "raw": the whole value, nested elements and all
                end = mm_find_close(b, self.mparam)
                if end < 0 and not final:
                    return out
                raw = b if end < 0 else b[:end]
                v = mm_parse_value(raw, self.sdeclared.get(self.mparam))
                self.margs[self.mparam] = v
                args(json.dumps(v, ensure_ascii=False))
                self.buf = "" if end < 0 else b[end + len(MM_NS) + len(self.mparam) + 3:]
                self.mstate = "params"

    def _ds_call(self, final: bool = False) -> list[Event]:
        """DeepSeek's DSML block (after its <｜DSML｜ calls>), as _mm_call does MiniMax's: each invoke as tool_start,
        string values streamed as they arrive, other values whole, then its tool_call; </｜DSML｜ calls> back to
        content.  encoding.py checks the "\n" between tags exactly and raises on anything else; here whitespace
        between tags is skipped and stray text dropped, so one odd byte does not lose the call.  With `final` (the
        output ended): an invoke cut off is completed with what arrived."""
        out = []

        def args(text):
            if text and self.stream_tools:
                out.append(Event("tool_args", text, call=self.scall))

        def complete():
            args("}")
            call = ToolCall(name=self.scall.name, arguments=self.margs)
            call.id = self.scall.id
            out.append(Event("tool_call", call=call))
            self.mstate, self.scall = "between", None

        def skip(s):                                    # stray text: dropped up to the next tag
            k = _ds_next_tag(s)
            if k > 0:
                self.buf = s[k:]
                return True
            # none yet: keep what may be the start of one still arriving
            self.buf = s[len(s) - self._hold(s[1:], ("<" + DS_DSML, "</" + DS_DSML)):]
            return False
        while True:
            b = self.buf
            if self.mstate == "between":                 # between invokes
                s = b.lstrip()
                if s.startswith(DS_CALLS_END):
                    self.buf = s[len(DS_CALLS_END):]
                    self.state, self.lead = "content", True
                    return out
                if s.startswith(DS_INVOKE):
                    q = s.find('">', len(DS_INVOKE))
                    if q < 0:
                        self.buf = s
                        return out
                    # the name as written: a namespaced tool ("search::lookup") is the name the client gave it
                    # (encoding.py splits it into namespace and name, which OpenAI's tool calls have no field for)
                    name = s[len(DS_INVOKE):q]
                    self.scall = ToolCall(name=name, arguments={})
                    self.sdeclared = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
                    self.sfirst, self.margs = True, {}
                    if self.stream_tools:
                        out.append(Event("tool_start", call=self.scall))
                    args("{")
                    self.buf = s[q + 2:]
                    self.mstate = "params"
                    continue
                if not s or any(t.startswith(s) for t in (DS_CALLS_END, DS_INVOKE)):
                    self.buf = s
                    return out
                if not skip(s):
                    return out
            elif self.mstate == "params":
                s = b.lstrip()
                if s.startswith(DS_INVOKE_END):
                    complete()
                    self.buf = s[len(DS_INVOKE_END):]
                    continue
                if s.startswith(DS_PARAM):
                    m = DS_PARAM_RE.match(s)
                    if m is None:
                        if not final and DS_PARAM_END not in s and DS_INVOKE_END not in s:
                            self.buf = s                 # the header still arriving
                            return out
                        if not skip(s):                  # a header that cannot be read: skipped
                            if final:
                                complete()
                            return out
                        continue
                    self.mparam, self.mstring = m.group(1), m.group(2)
                    args(("" if self.sfirst else ",") + json.dumps(self.mparam) + ":")
                    self.sfirst = False
                    self.buf = s[m.end():]
                    self.mval = ""
                    schema = self.sdeclared.get(self.mparam) or {}
                    if self.mstring == "true" or (self.mstring != "false" and schema.get("type") == "string"):
                        args('"')
                        self.mstate = "str"
                    else:
                        self.mstate = "raw"
                    continue
                if not final and (not s or DS_INVOKE_END.startswith(s) or DS_PARAM.startswith(s)):
                    self.buf = s
                    return out
                if s.startswith(DS_CALLS_END) or final:  # the block ends inside an invoke: complete it
                    complete()
                    self.buf = s
                    if final:
                        return out
                    continue
                if not skip(s):
                    return out
            elif self.mstate == "str":                   # a string value: streamed until </｜DSML｜ parameter>
                i = b.find(DS_PARAM_END)
                if i >= 0:
                    self.mval += b[:i]
                    args(json.dumps(b[:i])[1:-1] + '"')
                    self.margs[self.mparam] = self.mval
                    self.buf = b[i + len(DS_PARAM_END):]
                    self.mstate = "params"
                    continue
                safe = len(b) - self._ds_tail(b, final)
                if safe > 0:
                    self.mval += b[:safe]
                    args(json.dumps(b[:safe])[1:-1])
                    self.buf = b[safe:]
                if final:
                    args('"')
                    self.margs[self.mparam] = self.mval
                    self.mstate = "params"
                    continue
                return out
            else:                                        # "raw": a JSON value, whole once its closing tag is there
                i = b.find(DS_PARAM_END)
                if i < 0 and not final:
                    return out
                v = ds_parse_value(b[:len(b) - self._ds_tail(b, True)] if i < 0 else b[:i], self.mstring,
                                   self.sdeclared.get(self.mparam))
                self.margs[self.mparam] = v
                args(json.dumps(v, ensure_ascii=False))
                self.buf = "" if i < 0 else b[i + len(DS_PARAM_END):]
                self.mstate = "params"

    def _ds_tail(self, value: str, final: bool) -> int:
        """How much of a value's end to hold back as a possible start of its closing tag.  At the end of the output
        only a piece that already has ｜DSML｜ in it is dropped (that is the tag, cut off); a lone "<" is value text."""
        n = self._hold(value, (DS_PARAM_END,))
        return n if not final or DS_DSML in value[len(value) - n:] else 0

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def feed(self, delta: str) -> list[Event]:
        return self._seen(self._feed(delta))

    def _feed(self, delta: str) -> list[Event]:
        if self.hy:
            delta = hy4_tags(delta)
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning" and self.mm_open:
                # MiniMax's adaptive thinking: <mm:think> opens the reasoning, a lone </mm:think> (or any other
                # start) means the reply answers right away (the same with <think> for open_reasoning)
                s = self.buf.lstrip("\n")
                ts, te = self.think_start, self.think_end
                if not s or (len(s) < len(ts) and ts.startswith(s)) or (len(s) < len(te) and te.startswith(s)):
                    return out
                self.mm_open = False
                if s.startswith(ts):
                    self.buf = s[len(ts):]
                elif s.startswith(te):
                    self.buf = s[len(te):]
                    self.state, self.lead = "content", True
                else:
                    self.buf = s
                    self.state = "content"
                continue
            if self.state == "reasoning":
                i = self.buf.find(self.think_end)
                if i < 0:
                    keep = self._hold(self.buf, (self.think_end,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if i:
                    out.append(Event("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(self.think_end):]
                # DeepSeek's answer starts right after </think> (encoding.py keeps it byte for byte)
                self.state, self.lead = "content", not self.ds
            elif self.state == "content":
                if self.lead:                                   # newlines right after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(self.call_start)
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (self.call_start,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self.buf[:j]))
                        self.buf = self.buf[j:]
                    return out
                if self.ds:
                    # the block's own "\n\n" (encoding.py's start token is "\n\n<｜DSML｜ calls") is not content
                    text = self.buf[:i]
                    text = text[:-2] if text.endswith("\n\n") else text
                    if text:
                        out.append(Event("content", text))
                    self.mstate, self.scall = "between", None
                elif i and self.buf[:i].strip():
                    out.append(Event("content", self.buf[:i].rstrip("\n")))
                self.buf = self.buf[i + len(self.call_start):]
                self.state = "call"
            elif self.mm or self.ds:
                out += self._ds_call() if self.ds else self._mm_call()
                if self.state == "call":
                    return out
            else:
                i = glm_call_end(self.buf) if self.glm else call_end(self.buf)
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        self.sclosed = True
                        out += self._scan()
                        out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0:
                    return out
                body = self.buf[:i]
                # GLM: a call whose </tool_call> was left out ends where the next one starts (kept for it)
                self.buf = self.buf[i + (len(CALL_END) if self.buf.startswith(CALL_END, i) else 0):]
                if self.glm:
                    call = parse_glm_tool_call(body, self.schemas.get(glm_call_name(body)))
                else:
                    name = body.strip()[len("<function="):].split(">", 1)[0]
                    call = parse_tool_call(body, self.schemas.get(name))
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call))
                self._reset_scan()
                self.state, self.lead = "content", True

    def finish(self) -> list[Event]:
        return self._seen(self._finish())

    def _finish(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content; one that was
        already announced stays unfinished: its JSON is not closed and no "tool_call" follows it, #211)."""
        out = []
        if (self.mm or self.ds) and self.state == "call":
            # an invoke cut off at the end: completed with what arrived
            out += self._ds_call(final=True) if self.ds else self._mm_call(final=True)
            self.buf, self.mstate, self.scall = "", "between", None
            self.state = "content"
            return out
        if self.state == "reasoning" and self.mm_open and self.buf:   # MiniMax: ended before it chose
            self.state = "content"
        if self.state == "call" and self.stream_tools and self.scall is not None:
            self.sclosed = self.glm             # GLM: a value's last </arg_value> needs no follower now
            out += self._scan()                 # the output ended inside a call that was already announced
            if self.ss == "done":               # only its </tool_call> is missing: the call itself is whole
                call = self.scall
                if self.glm:
                    call = parse_glm_tool_call(self.buf, self.schemas.get(self.scall.name))
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call))
            self.buf = ""
            self._reset_scan()
            return out
        if self.buf:
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else self.call_start + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
