"""Ask an AI model for an answer of a fixed shape.

By default this runs Claude Code on this machine in headless mode, with the user's own sign-in.
With AI_BASE_URL or AI_API_KEY set it calls that Messages API instead, so any Claude-compatible
service works. The model gets no tools: headlines in a prompt cannot make it do anything.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from config import AppConfig
from data.exceptions import AIError

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

LOCAL_MODEL = "opus"                   # Claude Code's name for its newest Opus
API_MODEL = "claude-opus-5-6"
_MAX_TOKENS = 32_000
_TRIES = 3


def uses_api(config: AppConfig) -> bool:
    return bool(config.ai_base_url or config.ai_api_key)


def model_name(config: AppConfig) -> str:
    return config.ai_model or (API_MODEL if uses_api(config) else LOCAL_MODEL)


def ask(config: AppConfig, system: str, prompt: str, shape: type[T],
        problems: Callable[[T], list[str]] = lambda answer: []) -> T:
    """The model's answer as a `shape`. `problems` lists what is wrong with one; it is then asked again."""
    send = _ask_api if uses_api(config) else _ask_local
    found: list[str] = []
    for _ in range(_TRIES):
        again = ("\n\nYour previous answer was rejected. Write a new one without these problems:\n- "
                 + "\n- ".join(found[:20])) if found else ""
        try:
            answer = shape.model_validate(send(config, system, prompt + again, shape.model_json_schema()))
        except (ValidationError, json.JSONDecodeError) as exc:
            found = [str(exc)[:1000]]
            continue
        found = problems(answer)
        if not found:
            return answer
    raise AIError(f"no usable answer after {_TRIES} tries: {'; '.join(found)[:500]}")


def _ask_local(config: AppConfig, system: str, prompt: str, schema: dict) -> dict:
    """One headless Claude Code run without tools, settings, project notes or a saved session."""
    program = shutil.which(config.ai_command)
    if program is None:
        raise AIError(f"'{config.ai_command}' was not found. Install Claude Code, or set AI_BASE_URL and AI_API_KEY.")
    command = [program, "--print", "--safe-mode", "--tools", "", "--strict-mcp-config",
               "--no-session-persistence", "--model", model_name(config), "--output-format", "json",
               "--system-prompt", system, "--json-schema", json.dumps(schema)]
    env = {k: v for k, v in os.environ.items() if k != "CLAUDECODE"}     # set when started from Claude Code
    try:
        # Elsewhere than the project, so nothing in it is picked up as instructions
        with tempfile.TemporaryDirectory() as folder:
            done = subprocess.run(command, input=prompt, capture_output=True, text=True, cwd=folder, env=env,
                                  timeout=config.ai_timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        raise AIError(f"Claude Code gave no answer in {config.ai_timeout_seconds} seconds") from exc
    try:
        reply = json.loads(done.stdout)
    except json.JSONDecodeError as exc:
        raise AIError(f"Claude Code failed: {(done.stderr or done.stdout).strip()[:300]}") from exc
    if reply.get("is_error"):
        raise AIError(f"Claude Code failed: {str(reply.get('result'))[:300]}")
    answer = reply.get("structured_output")
    return answer if isinstance(answer, dict) else _json_in(str(reply.get("result", "")))


def _ask_api(config: AppConfig, system: str, prompt: str, schema: dict) -> dict:
    """One Messages API call. The shape goes in the prompt, since not every service can enforce one."""
    import anthropic
    wanted = f"{system}\n\nReply with one JSON object only, matching this JSON Schema:\n{json.dumps(schema)}"
    # The SDK sends the key as "Authorization: Bearer"; many compatible services only read the older header
    older = {"x-api-key": config.ai_api_key} if config.ai_base_url and config.ai_api_key else {}
    try:
        client = anthropic.Anthropic(base_url=config.ai_base_url or None, api_key=config.ai_api_key or None,
                                     default_headers=older, timeout=config.ai_timeout_seconds)
        with client.messages.stream(model=model_name(config), max_tokens=_MAX_TOKENS, system=wanted,
                                    messages=[{"role": "user", "content": prompt}]) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError as exc:
        raise AIError("the AI service rejected AI_API_KEY") from exc
    except anthropic.APIStatusError as exc:
        raise AIError(f"the AI service answered with error {exc.status_code}: {exc.message[:300]}") from exc
    except anthropic.AnthropicError as exc:
        raise AIError(f"cannot use the AI service: {exc}") from exc
    if message.stop_reason in ("refusal", "max_tokens"):
        raise AIError(f"the AI service stopped early: {message.stop_reason}")
    return _json_in("".join(b.text for b in message.content if b.type == "text"))


def _json_in(text: str) -> dict:
    """The JSON object in a reply, with or without text or a code fence around it."""
    start = text.find("{")
    if start < 0:
        raise json.JSONDecodeError("no JSON object in the reply", text[:200], 0)
    return json.JSONDecoder().raw_decode(text[start:])[0]
