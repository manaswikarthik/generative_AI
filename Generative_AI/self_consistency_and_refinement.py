"""
self_consistency_and_refinement.py
Intermediate: Iterative Critique & Refinement (NVIDIA NIM API)

This pattern asks the model to generate a first draft, then critique its own
draft against explicit quality criteria, and finally rewrite an improved version.
"""

from nvidia_client import chat_completion, get_client


def draft_and_refine(topic: str) -> dict[str, str]:
    """Draft, critique, and refine a short LinkedIn post in three passes."""
    client = get_client()

    # Pass 1: Initial Draft
    draft = chat_completion(
        f"Write a short LinkedIn post about: {topic}",
        client=client,
    )

    # Pass 2: Critique against rubric
    critique_prompt = f"""Critique the following LinkedIn post.
Check for:
1. Strong opening hook
2. Clarity and conciseness (no fluff or buzzwords)
3. Clear call-to-action or takeaway at the end

Post:
{draft}"""
    critique = chat_completion(critique_prompt, client=client)

    # Pass 3: Rewrite incorporating critique
    refine_prompt = f"""Rewrite the original LinkedIn post using the feedback below.
Output only the improved post.

Original Post:
{draft}

Feedback:
{critique}"""
    final_post = chat_completion(refine_prompt, client=client)

    return {
        "draft": draft,
        "critique": critique,
        "final_post": final_post,
    }


if __name__ == "__main__":
    output = draft_and_refine("Why writing clear docstrings saves engineering teams hours")
    print("=== Draft ===\n", output["draft"])
    print("\n=== Critique ===\n", output["critique"])
    print("\n=== Final Post ===\n", output["final_post"])
