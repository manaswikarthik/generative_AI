"""
zero_shot.py
Zero-Shot Prompting (NVIDIA NIM API)

Zero-shot prompting asks the model to perform a task directly without providing
any prior examples. It works well for straightforward classification,
summarization, translation, and Q&A tasks.
"""

from nvidia_client import chat_completion


def classify_sentiment(review: str) -> str:
    """Classify a customer review as Positive, Negative, or Neutral."""
    prompt = (
        "Classify the sentiment of the following customer review as "
        "Positive, Negative, or Neutral. Respond with only one word.\n\n"
        f"Review: {review}"
    )
    return chat_completion(prompt, temperature=0.0)


if __name__ == "__main__":
    sample_reviews = [
        "The battery life is incredible and the screen is super sharp!",
        "Arrived two days late and the packaging was damaged.",
        "It does the job, nothing particularly special about it.",
    ]
    for r in sample_reviews:
        print(f"Review: {r}")
        print(f"Sentiment: {classify_sentiment(r)}\n")
