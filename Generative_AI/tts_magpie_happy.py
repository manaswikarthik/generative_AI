"""
tts_magpie_happy.py
Replicates the expressive ("[cheerful]") Groq Orpheus TTS example using
NVIDIA Magpie Multilingual TTS with the Happy voice style.
"""

from tts_magpie import synthesize_speech

text = "Hello! This is NVIDIA's Magpie text-to-speech model."
if len(text) > 200:
    raise ValueError(f"Input text exceeds the 200-character limit ({len(text)} chars).")

output_path = "output1.wav"
synthesize_speech(
    text=text,
    output_path=output_path,
    voice="Magpie-Multilingual.EN-US.Jason.Happy",
)
print(f"Saved audio to {output_path}")
