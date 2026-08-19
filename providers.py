"""
LLM provider abstraction.

Set LLM_PROVIDER=groq or LLM_PROVIDER=gemini in .env to switch backends
without touching any other code. Both providers implement the same
`generate(system_prompt, user_message, history)` interface.
"""

import os
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, system_prompt: str, user_message: str, history: list[dict]) -> str:
        """Return the assistant's reply as plain text."""
        raise NotImplementedError


class GroqProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile"):
        from groq import Groq
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate(self, system_prompt: str, user_message: str, history: list[dict]) -> str:
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history:
            messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": user_message})

        completion = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.4,
            max_tokens=400,
        )
        return completion.choices[0].message.content.strip()


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str, model: str = "gemini-2.0-flash"):
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self._model_name = model
        self._genai = genai

    def generate(self, system_prompt: str, user_message: str, history: list[dict]) -> str:
        model = self._genai.GenerativeModel(
            model_name=self._model_name, system_instruction=system_prompt
        )
        chat_history = []
        for turn in history:
            role = "user" if turn["role"] == "user" else "model"
            chat_history.append({"role": role, "parts": [turn["content"]]})

        chat = model.start_chat(history=chat_history)
        response = chat.send_message(user_message)
        return response.text.strip()


def get_provider() -> LLMProvider:
    provider_name = os.getenv("LLM_PROVIDER", "groq").lower()

    if provider_name == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set in .env")
        return GroqProvider(api_key=api_key, model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))

    if provider_name == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        return GeminiProvider(api_key=api_key, model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))

    raise ValueError(f"Unknown LLM_PROVIDER: {provider_name!r}. Use 'groq' or 'gemini'.")
