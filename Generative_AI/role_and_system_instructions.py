"""
role_and_system_instructions.py
Beginner: Role Prompting & System Instructions (NVIDIA NIM API)

System messages establish a consistent persona, tone, and set of constraints
that govern how the model responds across the request.
"""

from nvidia_client import chat_completion


def explain_concept(concept: str) -> str:
    """Explain a technical concept in a simple, encouraging teacher persona."""
    system_instruction = (
        "You are an encouraging high school computer science teacher. "
        "Explain technical concepts using simple everyday analogies. "
        "Keep explanations under 4 sentences and avoid unnecessary jargon."
    )
    return chat_completion(
        f"Explain: {concept}",
        system_prompt=system_instruction,
        temperature=0.7,
    )


if __name__ == "__main__":
    print(explain_concept("API Rate Limiting"))
