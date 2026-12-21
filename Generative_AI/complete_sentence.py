"""
complete_sentence.py
Basic sentence completion using NVIDIA NIM.
"""

from nvidia_client import chat_completion


def complete_sentence(sentence: str) -> str:
    """Complete a partial sentence using the configured NVIDIA model."""
    prompt = f"Complete the sentence:\n{sentence}"
    return chat_completion(prompt, temperature=0.7)


if __name__ == "__main__":
    print(complete_sentence("Artificial Intelligence is "))
