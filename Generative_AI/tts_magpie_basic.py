"""
tts_magpie_basic.py
Replicates the standard Groq Orpheus TTS example using NVIDIA Magpie Multilingual TTS.
"""

from tts_magpie import synthesize_speech

output_path = "output.wav"
synthesize_speech(
    text="Hello, this is the new NVIDIA Magpie TTS model.",
    output_path=output_path,
    voice="Magpie-Multilingual.EN-US.Aria",
)
print(f"Saved audio to {output_path}")
