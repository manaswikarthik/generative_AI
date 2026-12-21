"""
word_guessing_game.py
Word Guessing Game powered by NVIDIA NIM.
"""

import random

from nvidia_client import chat_completion, get_client

# Word list
WORDS = ["python", "database", "algorithm", "network", "javascript"]


def generate_hint(word: str, client=None) -> str:
    """Generate a short hint for the target word without revealing it."""
    prompt = f"Give a short hint (without using the word) for: {word}"
    return chat_completion(prompt, temperature=0.7, client=client)


def check_guess(word: str, guess: str, client=None) -> bool:
    """Check whether the user's guess matches or is close in meaning to the target word."""
    prompt = f"""
    Target word: {word}
    User guess: {guess}

    Is the guess correct or close in meaning?
    Reply only YES or NO.
    """
    reply = chat_completion(prompt, temperature=0, client=client)
    return reply.upper() == "YES"


def play_game() -> None:
    """Run the interactive 3-attempt word guessing game."""
    client = get_client()
    word = random.choice(WORDS)
    attempts = 3

    print("\n=== Word Guessing Game (NVIDIA NIM Powered) ===")

    hint = generate_hint(word, client=client)
    print(f"Hint: {hint}")

    while attempts > 0:
        guess = input("\nEnter your guess: ").lower()

        if check_guess(word, guess, client=client):
            print("Correct!")
            return

        attempts -= 1
        print(f"Wrong! Attempts left: {attempts}")

    print(f"\nThe correct word was: {word}")


if __name__ == "__main__":
    play_game()
