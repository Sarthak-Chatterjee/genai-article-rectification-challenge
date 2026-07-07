"""
Thin wrapper around litellm.completion with retry/backoff.

Kept dependency-free beyond litellm itself (no tenacity, etc.) -- 104
sequential calls against Groq's free/low tier can hit transient rate limits,
so a simple retry loop is worth having, but doesn't need a new dependency.
"""

import os
import time
import logging
from dotenv import load_dotenv
from litellm import completion

load_dotenv()

logger = logging.getLogger(__name__)

MODEL = os.getenv('LLM_MODEL_NAME')
API_KEY = os.getenv('LLM_API_KEY')
API_BASE = os.getenv('LLM_API_BASE')

MAX_RETRIES = 4
BASE_DELAY_SECONDS = 2  # exponential: 2s, 4s, 6s, 8s...


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
    """Call the configured LLM with retries + linear backoff.
    Raises the last exception if all retries are exhausted, so the caller
    (rectification_system.run) can decide on a safe fallback."""
    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = completion(
                model=MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                api_key=API_KEY,
                api_base=API_BASE,
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            last_err = e
            logger.warning(f"LLM call failed (attempt {attempt}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY_SECONDS * attempt)
    raise last_err
