"""
prompt_chaining.py
Intermediate: Prompt Chaining (NVIDIA NIM API)

Prompt chaining breaks a complex task into smaller, sequential prompts where
the output of one step becomes the input to the next. This makes prompts easier
to debug, test, and control.
"""

from nvidia_client import chat_completion, get_client


def run_prompt_chain(raw_notes: str) -> dict[str, str]:
    """Extract action items from meeting notes and draft a follow-up email."""
    client = get_client()

    # Step 1: Extract action items from raw meeting notes
    step1_prompt = (
        "Extract a clean bulleted list of action items (with owner if mentioned) "
        f"from these meeting notes:\n\n{raw_notes}"
    )
    action_items = chat_completion(step1_prompt, client=client)

    # Step 2: Draft a concise follow-up email based on the extracted action items
    step2_prompt = (
        "Write a polite, concise team follow-up email summarizing the following "
        f"action items. Include a clear subject line.\n\n{action_items}"
    )
    email_draft = chat_completion(step2_prompt, client=client)

    return {
        "action_items": action_items,
        "email_draft": email_draft,
    }


if __name__ == "__main__":
    notes = (
        "Launch sync: Maya will finalize the landing page copy by Wednesday. "
        "Devon needs to run load tests on the checkout API before Friday. "
        "We also agreed to schedule a quick QA review next Monday morning."
    )
    result = run_prompt_chain(notes)
    print("=== Step 1: Extracted Action Items ===")
    print(result["action_items"])
    print("\n=== Step 2: Follow-up Email ===")
    print(result["email_draft"])
