"""
chatbot_gui.py
Simple Tkinter desktop chatbot powered by NVIDIA NIM.
"""

import threading
import tkinter as tk
from tkinter import scrolledtext

from nvidia_client import chat_completion, get_client

_client = None


def _get_cached_client():
    """Lazily initialize and cache the NVIDIA NIM OpenAI client."""
    global _client
    if _client is None:
        _client = get_client()
    return _client


# Create main window
root = tk.Tk()
root.title("NVIDIA Chatbot")
root.geometry("500x600")

# Chat display area (read-only transcript)
chat_area = scrolledtext.ScrolledText(
    root, wrap=tk.WORD, font=("Arial", 12), bg="#f8f9fa"
)
chat_area.pack(padx=10, pady=(10, 5), fill=tk.BOTH, expand=True)
chat_area.config(state="disabled")

# Label + user input field
input_label = tk.Label(root, text="Type your message below:", anchor="w", font=("Arial", 10))
input_label.pack(padx=10, fill=tk.X)

user_input = tk.Entry(
    root, font=("Arial", 14), relief=tk.SOLID, borderwidth=1, bg="white"
)
user_input.pack(padx=10, pady=(2, 10), fill=tk.X)


def append_chat(text: str) -> None:
    """Append a line or block of text to the read-only chat display."""
    chat_area.config(state="normal")
    chat_area.insert(tk.END, text)
    chat_area.config(state="disabled")
    chat_area.yview(tk.END)


def _fetch_reply(user_msg: str) -> None:
    """Call NVIDIA NIM off the UI thread and display the response safely."""
    try:
        bot_reply = chat_completion(
            user_msg, temperature=0.7, client=_get_cached_client()
        )
    except Exception as exc:
        bot_reply = f"[Error calling NVIDIA NIM API: {exc}]"

    def _finish() -> None:
        append_chat(f"Bot: {bot_reply}\n\n")
        send_button.config(state="normal")
        user_input.focus_set()

    root.after(0, _finish)


def send_message() -> None:
    """Send the user's message to the NVIDIA NIM model without freezing the UI."""
    user_msg = user_input.get().strip()
    if not user_msg:
        return

    append_chat(f"You: {user_msg}\n")
    user_input.delete(0, tk.END)
    send_button.config(state="disabled")

    threading.Thread(target=_fetch_reply, args=(user_msg,), daemon=True).start()


# Send button
send_button = tk.Button(root, text="Send", command=send_message)
send_button.pack(pady=(0, 10))

# Enter key binding + initial focus on the input box
user_input.bind("<Return>", lambda event: send_message())
root.bind("<Return>", lambda event: send_message())
user_input.focus_set()
root.after(100, user_input.focus_force)

if __name__ == "__main__":
    root.mainloop()
