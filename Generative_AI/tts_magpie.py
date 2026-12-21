"""
tts_magpie.py
Text-to-Speech (TTS) using NVIDIA Magpie Multilingual NIM.

Replicates the two Groq TTS audio examples ("Orpheus" and "Groq TTS replacing PlayAI")
using NVIDIA's Magpie Multilingual TTS cloud endpoint.
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

MAGPIE_TTS_URL = (
    "https://877104f7-e885-42b9-8de8-f6e4c6303969"
    ".invocation.api.nvcf.nvidia.com/v1/audio/synthesize"
)

TTS_SAMPLES = [
    {
        "text": "Hello, this is NVIDIA's Magpie text to speech model.",
        "voice": "Magpie-Multilingual.EN-US.Aria",
        "output_path": "magpie_tts_1.wav",
    },
    {
        "text": "Hello, this is the new NVIDIA Magpie multilingual TTS model.",
        "voice": "Magpie-Multilingual.EN-US.Jason",
        "output_path": "magpie_tts_2.wav",
    },
]


def synthesize_speech(
    text: str,
    output_path: str,
    *,
    voice: str = "Magpie-Multilingual.EN-US.Aria",
    language: str = "en-US",
    sample_rate_hz: int = 44100,
) -> str:
    """Synthesize speech via NVIDIA Magpie TTS NIM and write a WAV file."""
    api_key = os.getenv("NVIDIA_API_KEY")
    if not api_key:
        raise ValueError(
            "NVIDIA_API_KEY is not set. Add it to your .env file or environment."
        )

    headers = {"Authorization": f"Bearer {api_key}"}
    files = {
        "text": (None, text),
        "language": (None, language),
        "voice": (None, voice),
        "encoding": (None, "LINEAR_PCM"),
        "sample_rate_hz": (None, str(sample_rate_hz)),
    }

    response = requests.post(MAGPIE_TTS_URL, headers=headers, files=files, timeout=60)
    if response.status_code != 200:
        raise RuntimeError(
            f"NVIDIA Magpie TTS failed ({response.status_code}): {response.text}"
        )

    with open(output_path, "wb") as wav_file:
        wav_file.write(response.content)

    return output_path


if __name__ == "__main__":
    for sample in TTS_SAMPLES:
        saved_file = synthesize_speech(
            text=sample["text"],
            output_path=sample["output_path"],
            voice=sample["voice"],
        )
        print(f"Saved {saved_file} ({sample['voice']})")
