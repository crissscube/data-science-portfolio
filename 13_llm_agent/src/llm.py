"""Provider adapters for tool calling: Ollama (local) and Claude (API).

Both backends expose the same three operations, so the agent loop never knows
which model it is driving:

    start(system, question)        -> begin a conversation
    step()                         -> Turn(text, tool_calls, usage)
    add_tool_results(results)      -> feed tool outputs back

The two APIs disagree on message shapes (Ollama follows the OpenAI style,
Anthropic nests tool_use / tool_result blocks), and keeping that difference
inside this module is what lets the evaluation compare models fairly: the
prompt, tools and loop are byte-identical across providers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import config


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Turn:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class OllamaBackend:
    tools: list[dict]
    model: str = config.OLLAMA_MODEL
    messages: list[dict] = field(default_factory=list)

    def start(self, system: str, question: str) -> None:
        self.messages = [{"role": "system", "content": system},
                         {"role": "user", "content": question}]

    def step(self) -> Turn:
        import ollama

        client = ollama.Client(timeout=config.LLM_TIMEOUT_S)
        resp = client.chat(model=self.model, messages=self.messages,
                           tools=[_to_openai_tool(t) for t in self.tools],
                           options={"temperature": 0, "num_predict": config.MAX_OUTPUT_TOKENS})
        msg = resp.message
        calls = [ToolCall(id=str(i), name=c.function.name, arguments=dict(c.function.arguments or {}))
                 for i, c in enumerate(msg.tool_calls or [])]
        self.messages.append(msg.model_dump(exclude_none=True))
        return Turn(text=msg.content or "", tool_calls=calls,
                    input_tokens=resp.prompt_eval_count or 0,
                    output_tokens=resp.eval_count or 0)

    def add_tool_results(self, results: list[tuple[ToolCall, str]]) -> None:
        for call, output in results:
            self.messages.append({"role": "tool", "tool_name": call.name, "content": output})

    def add_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


@dataclass
class ClaudeBackend:
    tools: list[dict]
    # Read at creation time, so evaluate.py --model can switch models.
    model: str = field(default_factory=lambda: config.CLAUDE_MODEL)
    system: str = ""
    messages: list[dict] = field(default_factory=list)

    def start(self, system: str, question: str) -> None:
        self.system = system
        self.messages = [{"role": "user", "content": question}]

    def step(self) -> Turn:
        import anthropic

        client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY, timeout=config.LLM_TIMEOUT_S)
        # No temperature: API version 2026-10-21 (anthropic SDK 2.x) rejects it on
        # every model, so Claude runs are not deterministic and are repeated instead.
        resp = client.messages.create(model=self.model, max_tokens=config.CLAUDE_MAX_OUTPUT_TOKENS,
                                      output_config={"effort": config.CLAUDE_EFFORT},
                                      system=self.system, tools=self.tools,
                                      messages=self.messages)
        self.messages.append({"role": "assistant", "content": [b.model_dump(exclude_none=True) for b in resp.content]})
        text = "".join(b.text for b in resp.content if b.type == "text")
        calls = [ToolCall(id=b.id, name=b.name, arguments=dict(b.input))
                 for b in resp.content if b.type == "tool_use"]
        return Turn(text=text, tool_calls=calls,
                    input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)

    def add_tool_results(self, results: list[tuple[ToolCall, str]]) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call.id, "content": output}
            for call, output in results
        ]})

    def add_user_message(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})


def _to_openai_tool(tool: dict) -> dict:
    """Anthropic-style tool spec -> the OpenAI-style spec Ollama expects."""
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool["description"],
        "parameters": tool["input_schema"]}}


def make_backend(tools: list[dict], provider: str | None = None):
    provider = provider or config.LLM_PROVIDER
    if provider == "ollama":
        return OllamaBackend(tools=tools)
    if provider == "claude":
        if not config.ANTHROPIC_API_KEY:
            raise RuntimeError("Set ANTHROPIC_API_KEY in 13_llm_agent/.env")
        return ClaudeBackend(tools=tools)
    raise ValueError(f"Unknown provider: {provider}")


def dumps(obj) -> str:
    """Compact JSON for tool outputs: every token here is paid for on every later step."""
    return json.dumps(obj, default=str, ensure_ascii=False, separators=(",", ":"))
