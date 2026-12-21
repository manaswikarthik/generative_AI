"""
chain_of_thought.py
Intermediate: Chain-of-Thought (CoT) Prompting (NVIDIA NIM API)

Encouraging the model to break down a problem step by step significantly
improves accuracy on multi-step logic, math, and planning tasks.
"""

from nvidia_client import chat_completion


def solve_with_cot(problem: str) -> str:
    """Solve a multi-step problem with explicit step-by-step reasoning."""
    prompt = f"""Solve the following problem carefully.
Think step by step, show your intermediate calculations, and verify your final answer.

Problem:
{problem}

Format your response as:
Reasoning:
<step-by-step work>

Final Answer: <concise answer>"""

    return chat_completion(prompt, temperature=0.0)


if __name__ == "__main__":
    word_problem = (
        "A bakery sells muffins in boxes of 6 for $15 and single muffins for $3 each. "
        "A customer has $40 and wants to buy the maximum number of muffins possible. "
        "How many muffins can they buy, and how much change will they have left?"
    )
    print(solve_with_cot(word_problem))
