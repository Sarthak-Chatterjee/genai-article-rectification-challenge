"""
Article Rectification System

APPROACH -- "surgeon, not author":
Instead of asking the LLM to rewrite the whole article (which tends to change
tone/phrasing even under explicit instruction not to), we ask it to return a
short list of minimal (old_text -> new_text) edits, and apply those edits with
plain string replacement (edit_engine.apply_edits). This guarantees every
untouched span of the article stays byte-for-byte identical to the
AI-generated draft, which is exactly the "preservation" requirement in the
brief -- and it costs fewer output tokens than a full rewrite.

Safety guarantees (so `rectify-all` can never get stuck on one bad article):
- LLM call failures are retried, then fall back to returning the original
  content unchanged.
- Malformed / non-JSON model output falls back to the original content.
- Ambiguous or unlocatable edits are skipped individually and logged --
  they don't block the other valid edits for that same article.
- Nothing in this module raises an exception out to the caller.
"""

import logging
from pathlib import Path

from prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE
from llm_client import call_llm
from edit_engine import extract_json_array, apply_edits, preservation_ratio

LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler(LOG_DIR / 'rectification.log')],
)
logger = logging.getLogger(__name__)

# Below this preservation ratio, an article is flagged in the log for manual
# review -- it still gets saved, this is just a signal, not a hard block.
LOW_PRESERVATION_WARNING_THRESHOLD = 0.7


def run(ai_generated_content: str, source_content: str = "", article_id: str = "") -> str:
    """
    Rectify an AI-generated article by cross-referencing it with the source text.

    Args:
        ai_generated_content: The AI-generated article text to be corrected
        source_content: The ground-truth source article(s) this draft was based on
        article_id: Identifier used only for logging

    Returns:
        str: The rectified article content. Never raises -- any internal
        failure falls back to the original content unchanged, so `rectify-all`
        always produces a file for every article.
    """
    try:
        if not source_content.strip():
            logger.warning(f"[{article_id}] No source content available -- returning draft unchanged.")
            return ai_generated_content

        user_prompt = USER_PROMPT_TEMPLATE.format(source=source_content, draft=ai_generated_content)

        try:
            raw_response = call_llm(SYSTEM_PROMPT, user_prompt)
        except Exception as e:
            logger.error(f"[{article_id}] LLM call failed after retries: {e}. Returning draft unchanged.")
            return ai_generated_content

        try:
            edits = extract_json_array(raw_response)
        except Exception as e:
            logger.error(f"[{article_id}] Failed to parse LLM JSON output: {e}\nRaw (first 500 chars): {raw_response[:500]}")
            return ai_generated_content

        if not isinstance(edits, list):
            logger.error(f"[{article_id}] Expected a JSON list of edits, got {type(edits).__name__}. Returning draft unchanged.")
            return ai_generated_content

        rectified, applied, skipped = apply_edits(ai_generated_content, edits)
        ratio = preservation_ratio(ai_generated_content, rectified)

        logger.info(
            f"[{article_id}] proposed={len(edits)} applied={len(applied)} "
            f"skipped={len(skipped)} preservation_ratio={ratio:.3f}"
        )
        for s in skipped:
            logger.warning(f"[{article_id}] skipped edit ({s.get('skip_reason')}): "
                            f"old_text={s.get('old_text', '')[:80]!r}")

        if ratio < LOW_PRESERVATION_WARNING_THRESHOLD:
            logger.warning(f"[{article_id}] LOW preservation ratio ({ratio:.3f}) -- flag for manual review.")

        # Guard against the model wrapping output in a fence despite instructions.
        rectified = rectified.strip()
        if rectified.startswith('```'):
            rectified = rectified.strip('`').strip()

        return rectified

    except Exception as e:
        # Absolute last-resort safety net -- rectify-all must never stop.
        logger.exception(f"[{article_id}] Unexpected error during rectification: {e}")
        return ai_generated_content
