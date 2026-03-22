"""Groq API client — unified wrapper for text and vision LLM/VLM calls."""

import base64
import io
import os
import time

from dotenv import load_dotenv
from groq import Groq
from PIL import Image

load_dotenv()


class GroqClient:
    """Wrapper around the Groq API for text and vision model calls."""

    # Models that use chain-of-thought reasoning and need more tokens
    REASONING_MODELS = {"openai/gpt-oss-120b", "openai/gpt-oss-20b"}

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("GROQ_API_KEY not found. Set it in .env or pass directly.")
        self.client = Groq(api_key=self.api_key)

    def _encode_image(self, image: Image.Image, max_size: int = 1280) -> str:
        """Encode a PIL Image as base64 string, resizing if needed.

        Args:
            image: PIL Image to encode.
            max_size: Maximum dimension (width or height) before resizing.

        Returns:
            Base64-encoded PNG string.
        """
        # Resize if too large (Groq has limits on image size)
        w, h = image.size
        if max(w, h) > max_size:
            ratio = max_size / max(w, h)
            image = image.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)

        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def vision_query(self, image: Image.Image, prompt: str,
                     model: str = "meta-llama/llama-4-scout-17b-16e-instruct",
                     max_tokens: int = 4096, temperature: float = 0.1,
                     max_retries: int = 3) -> str:
        """Send an image + text prompt to a vision model.

        Args:
            image: PIL Image to analyze.
            prompt: Text prompt describing what to do with the image.
            model: Groq model ID (must support vision).
            max_tokens: Maximum response tokens.
            temperature: Sampling temperature.
            max_retries: Number of retries on rate limit.

        Returns:
            Model response text.
        """
        b64_image = self._encode_image(image)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64_image}",
                        },
                    },
                ],
            }
        ]

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                return response.choices[0].message.content
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    wait = 2 ** attempt * 5
                    print(f"Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError(f"Failed after {max_retries} retries")

    def text_query(self, prompt: str, system_prompt: str | None = None,
                   model: str = "llama-3.3-70b-versatile",
                   max_tokens: int = 4096, temperature: float = 0.1,
                   max_retries: int = 3) -> str:
        """Send a text-only prompt to an LLM.

        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            model: Groq model ID.
            max_tokens: Maximum response tokens.
            temperature: Sampling temperature.
            max_retries: Number of retries on rate limit.

        Returns:
            Model response text.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Reasoning models need more tokens for chain-of-thought
        if model in self.REASONING_MODELS:
            max_tokens = max(max_tokens, 8192)

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )
                content = response.choices[0].message.content
                # Reasoning models may return empty content if tokens were
                # consumed by reasoning — retry with more tokens
                if not content and model in self.REASONING_MODELS and max_tokens < 16384:
                    max_tokens = 16384
                    continue
                return content or ""
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    wait = 2 ** attempt * 5
                    print(f"Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                else:
                    raise
        raise RuntimeError(f"Failed after {max_retries} retries")
