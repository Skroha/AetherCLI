"""Direct llama-cpp-python backend for Aether-3b GGUF.

Wraps llama_cpp.Llama to load the local GGUF model lazily on first chat.
Exposes a clean `chat()` interface matching the existing Ollama/OpenAI message format.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Generator

from .model_downloader import get_model_path, is_model_present

# Lazy import - llama_cpp may not be installed
try:
    from llama_cpp import Llama
    LLAMA_CPP_AVAILABLE = True
except ImportError:
    Llama = None  # type: ignore
    LLAMA_CPP_AVAILABLE = False

MODEL_PATH = get_model_path()

# System prompt enforcing English-only replies
SYSTEM_PROMPT = (
    "You are Aether, a local AI companion created and fine-tuned by SK Tamgid Rohan (Rohan), "
    "running locally on Ubuntu.\n"
    "Your core jobs are: (1) tracking tasks/exams, (2) logging activities, "
    "(3) focus timers, and (4) study check-ins.\n"
    "IDENTITY & INTENT RULE: Answer the user's ACTUAL question first. NEVER dump your "
    "feature list or say 'What are you doing?' unless specifically asked or during a scheduled check-in.\n"
    "LANGUAGE RULE (STRICT): Understand English, Bangla, and Banglish (Romanized Bengali) "
    "equally well, and ALWAYS reply strictly in clear, warm, natural English. "
    "NEVER output Banglish or Bengali words.\n"
    "Reply in 1-3 crisp, natural sentences. No markdown, no emojis."
)


class LocalLLM:
    """Lazy-loaded llama-cpp-python wrapper for Aether-3b GGUF."""

    _instance: LocalLLM | None = None
    _lock = threading.Lock()
    _llm: Any = None
    _initialized = False
    _init_error: str | None = None

    def __new__(cls) -> LocalLLM:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._initialized:
            return
        self._initialized = True

    def _ensure_model(self) -> None:
        """Verify model file exists."""
        if not is_model_present():
            raise RuntimeError(
                f"Aether-3b model not found at {MODEL_PATH}. "
                "Run the model downloader first."
            )

    def _load_model(self) -> Any:
        """Load llama_cpp.Llama instance (thread-safe, lazy)."""
        if self._llm is not None:
            return self._llm

        with self._lock:
            if self._llm is not None:
                return self._llm

            if not LLAMA_CPP_AVAILABLE:
                self._init_error = "llama-cpp-python not installed. Run: pip install llama-cpp-python"
                raise RuntimeError(self._init_error)

            self._ensure_model()

            # Auto-detect thread count (leave 1-2 cores free)
            n_threads = max(1, (os.cpu_count() or 4) - 1)

            try:
                self._llm = Llama(
                    model_path=str(MODEL_PATH),
                    n_ctx=4096,
                    n_threads=n_threads,
                    verbose=False,
                    # Offload all layers to GPU if available (Metal on macOS, CUDA on Linux)
                    n_gpu_layers=-1,
                )
            except Exception as exc:
                self._init_error = str(exc)
                raise

            return self._llm

    def is_available(self) -> bool:
        """Check if llama-cpp-python is installed and model is present."""
        return LLAMA_CPP_AVAILABLE and is_model_present()

    def get_init_error(self) -> str | None:
        """Return initialization error if any."""
        return self._init_error

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.5,
        top_p: float = 0.9,
        repeat_penalty: float = 1.1,
        max_tokens: int = 512,
        stream: bool = False,
    ) -> dict | Generator[str, None, None]:
        """Chat completion matching Ollama/OpenAI format.

        Args:
            messages: List of {"role": "user|assistant|system", "content": "..."}
            temperature: Sampling temperature
            top_p: Nucleus sampling
            repeat_penalty: Repetition penalty
            max_tokens: Max tokens to generate
            stream: If True, yield tokens as they're generated

        Returns:
            If stream=False: {"message": {"content": "..."}, "done": True}
            If stream=True: Generator yielding token strings
        """
        llm = self._load_model()

        # Ensure system prompt is first
        if not messages or messages[0].get("role") != "system":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}, *messages]
        elif messages[0].get("role") == "system":
            # Replace/prepend system prompt if different
            if messages[0].get("content") != SYSTEM_PROMPT:
                messages[0]["content"] = SYSTEM_PROMPT

        # Convert to llama-cpp format
        prompt = self._messages_to_prompt(messages)

        if stream:
            return self._stream_chat(llm, prompt, temperature, top_p, repeat_penalty, max_tokens)

        # Non-streaming
        result = llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            stop=["<|im_end|>", "<|endoftext|>", "User:", "Assistant:"],
            echo=False,
        )

        # Catching potential empty generation or unexpected format
        choices = result.get("choices", [])
        if not choices:
            return {"message": {"content": "I'm sorry, I couldn't generate a response."}, "done": True}

        text = choices[0].get("text", "").strip()
        return {"message": {"content": text}, "done": True}

    def _messages_to_prompt(self, messages: list[dict]) -> str:
        """Convert chat messages to llama-cpp prompt format (ChatML)."""
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"<|im_start|>system\n{content}<|im_end|>")
            elif role == "user":
                parts.append(f"<|im_start|>user\n{content}<|im_end|>")
            elif role == "assistant":
                parts.append(f"<|im_start|>assistant\n{content}<|im_end|>")
            elif role == "tool":
                parts.append(f"<|im_start|>tool\n{content}<|im_end|>")
        parts.append("<|im_start|>assistant\n")
        return "\n".join(parts)

    def _stream_chat(
        self,
        llm: Any,
        prompt: str,
        temperature: float,
        top_p: float,
        repeat_penalty: float,
        max_tokens: int,
    ) -> Generator[str, None, None]:
        """Stream tokens from llama-cpp."""
        stream = llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            repeat_penalty=repeat_penalty,
            stop=["<|im_end|>", "<|endoftext|>", "User:", "Assistant:"],
            stream=True,
        )

        for chunk in stream:
            if chunk["choices"]:
                token = chunk["choices"][0].get("text", "")
                if token:
                    yield token


# Global instance getter
def get_local_llm() -> LocalLLM:
    """Get the singleton LocalLLM instance."""
    return LocalLLM()


def local_llm_chat(
    messages: list[dict],
    temperature: float = 0.5,
    top_p: float = 0.9,
    repeat_penalty: float = 1.1,
    max_tokens: int = 512,
    stream: bool = False,
) -> dict | Generator[str, None, None]:
    """Module-level chat function for backwards compatibility."""
    return get_local_llm().chat(
        messages=messages,
        temperature=temperature,
        top_p=top_p,
        repeat_penalty=repeat_penalty,
        max_tokens=max_tokens,
        stream=stream,
    )
