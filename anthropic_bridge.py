"""Text/tool Anthropic Messages adapter for OpenAI-compatible vLLM servers."""
import json
import math
import uuid


def text_content(content):
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("Expected text or content blocks")
    if any(b.get("type") != "text" for b in content):
        raise ValueError("Only text tool results and system blocks are supported")
    return "\n".join(b["text"] for b in content)


def to_openai(data):
    messages = []
    if data.get("system"):
        messages.append({"role": "system", "content": text_content(data["system"])})
    for message in data["messages"]:
        role = message.get("role")
        if role not in ("user", "assistant"):
            raise ValueError("Messages roles must be user or assistant")
        content = message.get("content")
        if content is None:
            content = ""
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            raise ValueError("Expected content blocks")
        texts, calls, results = [], [], []
        for block in content:
            kind = block.get("type")
            if kind == "text":
                texts.append(block["text"])
            elif kind == "tool_use" and role == "assistant":
                calls.append({"id": block["id"], "type": "function", "function": {
                    "name": block["name"], "arguments": json.dumps(block["input"])}})
            elif kind == "tool_result" and role == "user":
                result = text_content(block.get("content") or "")
                if block.get("is_error"):
                    result = "Tool error: " + result
                results.append({"role": "tool", "tool_call_id": block["tool_use_id"], "content": result})
            elif kind in ("thinking", "redacted_thinking") and role == "assistant":
                continue  # Provider signatures are not portable to this model.
            else:
                raise ValueError(f"Unsupported content block: {kind}")
        messages.extend(results)
        if texts or calls or not results:
            entry = {"role": role, "content": "\n".join(texts) if texts else (None if calls else "")}
            if calls:
                entry["tool_calls"] = calls
            messages.append(entry)
    result = {"model": data["model"], "messages": messages,
              "chat_template_kwargs": {"enable_thinking": False}}
    for key in ("max_tokens", "temperature", "top_p", "top_k", "stream"):
        if key in data:
            result[key] = data[key]
    if "stop_sequences" in data:
        result["stop"] = data["stop_sequences"]
    if data.get("tools"):
        result["tools"] = []
        for tool in data["tools"]:
            if "input_schema" not in tool:
                raise ValueError("Server tools are unsupported; supply a client tool input_schema")
            result["tools"].append({"type": "function", "function": {
                "name": tool["name"], "description": tool.get("description", ""),
                "parameters": tool["input_schema"]}})
    choice = data.get("tool_choice")
    if choice:
        kind = choice["type"]
        if kind == "tool":
            result["tool_choice"] = {"type": "function", "function": {"name": choice["name"]}}
        elif kind in ("auto", "any", "none"):
            result["tool_choice"] = {"any": "required"}.get(kind, kind)
        else:
            raise ValueError("Unsupported tool_choice")
        if "disable_parallel_tool_use" in choice:
            result["parallel_tool_calls"] = not choice["disable_parallel_tool_use"]
    if result.get("stream"):
        result["stream_options"] = {"include_usage": True}
    return result


def estimate_tokens(data):
    # Deliberately local, approximate, and independent of an inference wake-up.
    prompt = {k: data[k] for k in ("system", "messages", "tools") if k in data}
    return max(1, math.ceil(len(json.dumps(prompt, ensure_ascii=False).encode()) / 3))


def usage_counts(usage):
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {"input_tokens": max(0, usage.get("prompt_tokens", 0) - cached),
            "output_tokens": usage.get("completion_tokens", 0),
            "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0}


def stop_reason(reason, has_tools=False):
    if reason == "length":
        return "max_tokens"
    if has_tools:
        return "tool_use"
    return {"tool_calls": "tool_use", "stop": "end_turn"}.get(reason, "end_turn")


def from_openai(data, model):
    choice = data["choices"][0]
    message = choice["message"]
    blocks = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        blocks.append({"type": "tool_use", "id": call["id"], "name": call["function"]["name"],
                       "input": json.loads(call["function"].get("arguments") or "{}")})
    has_tools = any(b["type"] == "tool_use" for b in blocks)
    return {"id": "msg_" + data.get("id", uuid.uuid4().hex), "type": "message", "role": "assistant",
            "model": model, "content": blocks, "stop_reason": stop_reason(choice.get("finish_reason"), has_tools),
            "stop_sequence": None, "usage": usage_counts(data.get("usage") or {})}


def event(kind, **data):
    return ("event: " + kind + "\ndata: " + json.dumps({"type": kind, **data}) + "\n\n").encode()


async def sse_data(content):
    """Frame events independently of network/UTF-8 chunk boundaries."""
    buffer, lines = b"", []
    async for chunk in content.iter_any():
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if not line:
                if lines:
                    yield b"\n".join(lines).decode("utf-8")
                    lines = []
            elif line.startswith(b"data:"):
                lines.append(line[5:].lstrip(b" "))
        if len(buffer) > 8 * 1024 * 1024:
            raise ValueError("Upstream SSE frame too large")
    if buffer.strip() or lines:
        raise ValueError("Truncated upstream SSE frame")


async def stream_from_openai(content, model, input_estimate):
    started, text_open, finished = False, False, False
    calls, index, reason = {}, 0, None
    usage = {"input_tokens": input_estimate, "output_tokens": 0}
    async for raw in sse_data(content):
        if raw == "[DONE]":
            finished = True
            break
        data = json.loads(raw)
        if data.get("error"):
            raise ValueError("Upstream stream error")
        if not started:
            started = True
            yield event("message_start", message={"id": "msg_" + uuid.uuid4().hex,
                "type": "message", "role": "assistant", "model": model, "content": [],
                "stop_reason": None, "stop_sequence": None, "usage": usage.copy()})
        if data.get("usage"):
            usage = usage_counts(data["usage"])
        for choice in data.get("choices", []):
            if choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if delta.get("content"):
                if not text_open:
                    text_open = True
                    yield event("content_block_start", index=index, content_block={"type": "text", "text": ""})
                yield event("content_block_delta", index=index,
                            delta={"type": "text_delta", "text": delta["content"]})
            for call in delta.get("tool_calls") or []:
                current = calls.setdefault(call["index"], {"id": "", "name": "", "arguments": ""})
                if call.get("id") and not current["id"]:
                    current["id"] = call["id"]
                function = call.get("function") or {}
                current["name"] += function.get("name") or ""
                current["arguments"] += function.get("arguments") or ""
            if choice.get("finish_reason"):
                reason = choice["finish_reason"]
    if not started or not finished or reason is None:
        raise ValueError("Upstream stream ended without a completion")
    if text_open:
        yield event("content_block_stop", index=index)
        index += 1
    # Buffer tool fragments so split names and interleaved parallel calls are valid.
    for _, call in sorted(calls.items()):
        if not call["id"] or not call["name"]:
            raise ValueError("Incomplete upstream tool call")
        json.loads(call["arguments"] or "{}")
        yield event("content_block_start", index=index, content_block={
            "type": "tool_use", "id": call["id"], "name": call["name"], "input": {}})
        yield event("content_block_delta", index=index,
                    delta={"type": "input_json_delta", "partial_json": call["arguments"] or "{}"})
        yield event("content_block_stop", index=index)
        index += 1
    yield event("message_delta", delta={"stop_reason": stop_reason(reason, bool(calls)), "stop_sequence": None}, usage=usage)
    yield event("message_stop")
