"""
few_shot.py
Few-shot prompting gives the model 2-5 input/output examples so it learns the
exact tone, formatting, or classification rules before processing new input.
"""

from nvidia_client import chat_completion


def extract_support_tag(ticket: str) -> str:
    """Classify a customer support ticket using few-shot examples."""
    prompt = f"""Categorize each customer support ticket into one tag and assign a priority (High/Medium/Low).

Example 1:
Ticket: "I was charged twice for my monthly subscription."
Output: Tag: Billing | Priority: High

Example 2:
Ticket: "How do I change my profile picture?"
Output: Tag: Account | Priority: Low

Example 3:
Ticket: "The mobile app crashes every time I open the settings page."
Output: Tag: Bug | Priority: High

Now process this ticket:
Ticket: "{ticket}"
Output:"""

    return chat_completion(prompt, temperature=0.0)


if __name__ == "__main__":
    new_ticket = "My discount code isn't applying during checkout."
    print(f"Ticket: {new_ticket}")
    print(extract_support_tag(new_ticket))
