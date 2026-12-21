"""
nvidia_client.py
Shared helper for calling NVIDIA NIM hosted models via the OpenAI-compatible API.
"""

import os
import re
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
MODEL_ID = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def get_client() -> OpenAI:
    """Create and return an OpenAI client configured for NVIDIA NIM."""
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError(
            "NVIDIA_API_KEY is not set. Add it to your .env file or environment."
        )
    return OpenAI(base_url=NVIDIA_BASE_URL, api_key=api_key)


def chat_completion(
    prompt: str,
    *,
    model: str = MODEL_ID,
    system_prompt: str | None = None,
    temperature: float | None = None,
    response_format: dict | None = None,
    think: bool = False,
    client: OpenAI | None = None,
) -> str:
    """Send a single-turn prompt to an NVIDIA NIM model and return text."""
    active_client = client or get_client()
    messages = []

    system_parts = []
    # Nemotron reasoning models use "/think" or "/no_think" in the system message.
    if "nemotron" in model.lower():
        system_parts.append("/think" if think else "/no_think")
    if system_prompt:
        system_parts.append(system_prompt)

    if system_parts:
        messages.append({"role": "system", "content": "\n".join(system_parts)})
    messages.append({"role": "user", "content": prompt})

    kwargs: dict = {"model": model, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature
    if response_format is not None:
        kwargs["response_format"] = response_format

    response = active_client.chat.completions.create(**kwargs)
    content = (response.choices[0].message.content or "").strip()
    if not think:
        content = _THINK_BLOCK_RE.sub("", content).strip()
    return content
