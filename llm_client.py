"""
Thin wrapper around litellm.completion with retry/backoff, sized to fit a
Groq free-tier account's tokens-per-minute (TPM) ceiling.

Kept dependency-free beyond litellm itself -- no tokenizer library, no
tenacity. Token counts are estimated with a cheap heuristic (see
estimate_tokens); the goal isn't precision, it's staying safely under the
account's hard per-request ceiling.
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
BASE_DELAY_SECONDS = 2  # linear backoff for genuinely transient errors: 2s, 4s, 6s, 8s...

# --- Token budgeting -----------------------------------------------------
# Groq's error message is explicit: "Request too large ... on tokens per
# minute (TPM): Limit 8000, Requested <prompt_tokens + max_tokens>". This is
# a per-request ceiling check, not a "you've used up this minute" backoff --
# retrying the *same* request four times fails identically every time, which
# is exactly what was observed. The fix is to size max_tokens so that
# prompt_tokens + max_tokens comfortably stays under the account's limit.
#
# If your account's limit differs from 8000 (e.g. a paid tier), update this.
TPM_LIMIT = 8000
SAFETY_MARGIN = 600          # buffer for estimation error + message overhead
MIN_COMPLETION_TOKENS = 800  # floor -- still enough room for a modest edit list
MAX_COMPLETION_TOKENS_CEILING = 4000  # no benefit to going higher even if budget allows

# Substrings that indicate the request itself is structurally too large for
# the account's per-request TPM ceiling -- retrying identically can't help,
# only shrinking max_tokens can.
_TOO_LARGE_MARKERS = ('tokens per minute', 'request too large', 'reduce your message size')


def estimate_tokens(text: str) -> int:
    """Cheap token-count estimate, deliberately conservative for non-Latin
    scripts. English-centric BPE tokenizers average ~4 chars/token for plain
    ASCII text, but tend to fragment non-Latin scripts (Devanagari, etc.)
    into far more tokens per character -- roughly 2 chars/token is a safer
    assumption there. Getting this exactly right isn't the goal; staying on
    the safe side of the account's hard ceiling is."""
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    non_ascii_chars = len(text) - ascii_chars
    return int(ascii_chars / 4 + non_ascii_chars / 2) + 50


def _compute_max_tokens(prompt_tokens_estimate: int) -> int:
    available = TPM_LIMIT - SAFETY_MARGIN - prompt_tokens_estimate
    max_tokens = max(MIN_COMPLETION_TOKENS, min(MAX_COMPLETION_TOKENS_CEILING, available))
    if available < MIN_COMPLETION_TOKENS:
        logger.warning(
            f"Prompt is large (~{prompt_tokens_estimate} est. tokens) -- only ~{available} "
            f"tokens would remain under the {TPM_LIMIT} TPM limit. Using the floor of "
            f"{MIN_COMPLETION_TOKENS} anyway; this article's request may still be rejected "
            f"by Groq if this estimate runs low, in which case the retry loop will shrink "
            f"it further automatically."
        )
    return max_tokens


def _is_too_large_error(err: Exception) -> bool:
    msg = str(err).lower()
    return any(marker in msg for marker in _TOO_LARGE_MARKERS)


def call_llm(system_prompt: str, user_prompt: str, temperature: float = 0.0, max_tokens: int = None):
    """Call the configured LLM with retries + adaptive token budgeting.

    Returns (content: str, finish_reason: str | None). finish_reason == 'length'
    means the response was cut off before the model finished.

    Raises the last exception if all retries are exhausted, so the caller
    (rectification_system.run) can decide on a safe fallback."""
    prompt_tokens_estimate = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)
    current_max_tokens = max_tokens if max_tokens is not None else _compute_max_tokens(prompt_tokens_estimate)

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
                max_tokens=current_max_tokens,
            )
            choice = response.choices[0]
            content = (choice.message.content or "").strip()
            finish_reason = getattr(choice, 'finish_reason', None)
            return content, finish_reason
        except Exception as e:
            last_err = e
            if _is_too_large_error(e):
                # Retrying the identical request can never succeed here --
                # shrink the completion budget and try again instead.
                new_max_tokens = max(MIN_COMPLETION_TOKENS // 2, current_max_tokens // 2)
                logger.warning(
                    f"Request exceeded the account's TPM ceiling with max_tokens="
                    f"{current_max_tokens} (attempt {attempt}/{MAX_RETRIES}). Shrinking to "
                    f"{new_max_tokens} and retrying."
                )
                current_max_tokens = new_max_tokens
                if attempt < MAX_RETRIES:
                    time.sleep(BASE_DELAY_SECONDS)
                continue

            logger.warning(f"LLM call failed (attempt {attempt}/{MAX_RETRIES}): {e}")
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY_SECONDS * attempt)
    raise last_err
