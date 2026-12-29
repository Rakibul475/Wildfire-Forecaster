"""The question-answering loop: Claude decides which tool to call, our code runs it.

How one question flows:
    1. We send the question, a short system prompt and the tool list to the Claude API.
    2. If Claude needs data, it answers with stop_reason "tool_use" and one or more
       tool calls (name + arguments) instead of text.
    3. We run those functions locally (assistant/tools.py) and send the results back.
    4. Repeat until Claude answers in plain text (stop_reason "end_turn").

The client is passed in, so tests can use a fake client and no API key is needed.
"""
import json

from .tools import run_tool, tool_definitions

MODEL = "claude-opus-5-6"
MAX_STEPS = 8   # safety limit on tool round-trips for one question

SYSTEM = """You answer questions about a wildfire hotspot forecaster for California.
It predicts, for each 0.5 degree grid cell (about 50 x 55 km), the probability of active \
fire next week, from NASA FIRMS MODIS satellite detections. It was trained on 2015-2022 \
and tested on 2023-2025, and compared with two baselines: persistence (burning now) and \
climatology (how often the cell burns at this time of year).

Use the tools for every number you give. Never invent figures. If a tool returns an \
error, fix the arguments or say what is not available. Say plainly that MODIS sees fire, \
not weather, so the model is weakest on brand-new fires. Keep answers short and in plain \
English, and give locations as latitude and longitude."""


def ask(question, client, model=MODEL, history=None, log=None):
    """Answer one question. Returns (answer_text, messages) so a chat can continue."""
    messages = list(history or []) + [{"role": "user", "content": question}]
    for _ in range(MAX_STEPS):
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM,
            tools=tool_definitions(),
            messages=messages,
            output_config={"effort": "medium"},
            # If a safety check declines the request, the API retries on another model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason == "end_turn":
            text = "".join(b.text for b in response.content if b.type == "text")
            return text, messages
        if response.stop_reason == "pause_turn":
            continue
        if response.stop_reason != "tool_use":
            raise RuntimeError(f"Claude stopped early: {response.stop_reason}")

        results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            output, is_error = run_tool(block.name, dict(block.input))
            if log:
                log(f"  [tool] {block.name}({json.dumps(dict(block.input))})")
            results.append({"type": "tool_result", "tool_use_id": block.id,
                            "content": json.dumps(output), "is_error": is_error})
        messages.append({"role": "user", "content": results})

    raise RuntimeError(f"No answer after {MAX_STEPS} tool rounds")
