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
- Malformed / truncated JSON model output is repaired where possible, and
  falls back to the original content if it can't be salvaged at all.
- Ambiguous or unlocatable edits are skipped individually and logged --
  they don't block the other valid edits for that same article.
- UNGROUNDED edits are blocked: if a proposed new_text shares no meaningful
  vocabulary with the source material, it's skipped rather than applied.
  This catches a real failure mode where the model correctly flags a claim
  as false but then invents a *different*, equally unverified replacement
  instead of using what the source actually says.
- POSSIBLE CONTRADICTIONS (e.g. a swap/reversal edit that only got fixed on
  one side, producing "X instead of X") are detected and logged as a
  manual-review flag -- this is a heuristic scan, not an automatic fix.
- Nothing in this module raises an exception out to the caller.

Debugging aids:
- Logs go to both the console and logs/rectification.log (UTF-8 -- earlier
  version used the platform default encoding, which crashes on Windows for
  non-Latin scripts like Hindi/Nepali).
- If the model's response can't be parsed at all, the raw response is dumped
  to logs/raw_responses/<article_id>.txt for post-mortem inspection.
- run() itself only returns the rectified string (required by rectifier.py's
  contract); _rectify_with_stats() is the same logic but also returns a stats
  dict, used by evaluate.py for richer per-article diagnostics.
"""

import logging
from pathlib import Path

from prompts import SYSTEM_PROMPT, build_user_prompt
from llm_client import call_llm
from edit_engine import (
    extract_json_array, apply_edits, preservation_ratio,
    filter_grounded_edits, detect_possible_contradictions,
)

LOG_DIR = Path('logs')
LOG_DIR.mkdir(exist_ok=True)
RAW_RESPONSE_DIR = LOG_DIR / 'raw_responses'
RAW_RESPONSE_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler(LOG_DIR / 'rectification.log', encoding='utf-8'),
        logging.StreamHandler(),  # mirror to console so you don't have to open the log file
    ],
)
logger = logging.getLogger(__name__)

# Below this preservation ratio, an article is flagged in the log for manual
# review -- it still gets saved, this is just a signal, not a hard block.
LOW_PRESERVATION_WARNING_THRESHOLD = 0.7


def _rectify_with_stats(ai_generated_content: str, source_content: str = "", article_id: str = ""):
    """Same logic as run(), but also returns a stats dict for debugging/eval.

    Returns (rectified_text, stats) where stats has keys:
        proposed, applied, skipped, skip_details, preservation_ratio,
        finish_reason, llm_error, parse_error
    """
    stats = {
        'proposed': 0, 'applied': 0, 'skipped': 0, 'skip_details': [],
        'ungrounded': 0, 'contradictions': [],
        'preservation_ratio': 1.0, 'finish_reason': None,
        'llm_error': None, 'parse_error': None,
    }

    try:
        if not source_content.strip():
            logger.warning(f"[{article_id}] No source content available -- returning draft unchanged.")
            return ai_generated_content, stats

        user_prompt = build_user_prompt(source=source_content, draft=ai_generated_content)

        try:
            raw_response, finish_reason = call_llm(SYSTEM_PROMPT, user_prompt)
            stats['finish_reason'] = finish_reason
            if finish_reason == 'length':
                logger.warning(
                    f"[{article_id}] Response was TRUNCATED (finish_reason='length') -- "
                    f"the model ran out of output tokens. Attempting JSON repair; "
                    f"consider raising max_tokens in llm_client.py if this recurs."
                )
            dump_path = RAW_RESPONSE_DIR / f'{article_id or "unknown"}.txt'
            dump_path.write_text(raw_response, encoding='utf-8')
        except Exception as e:
            stats['llm_error'] = str(e)
            logger.error(f"[{article_id}] LLM call failed after retries: {e}. Returning draft unchanged.")
            return ai_generated_content, stats

        try:
            edits = extract_json_array(raw_response)
        except Exception as e:
            stats['parse_error'] = str(e)
            # dump_path = RAW_RESPONSE_DIR / f'{article_id or "unknown"}.txt'
            # dump_path.write_text(raw_response, encoding='utf-8')
            logger.error(
                f"[{article_id}] Failed to parse LLM JSON output ({e}). "
                f"Raw response saved to {dump_path} for inspection. Returning draft unchanged."
            )
            return ai_generated_content, stats

        if not isinstance(edits, list):
            stats['parse_error'] = f"expected list, got {type(edits).__name__}"
            logger.error(f"[{article_id}] Expected a JSON list of edits, got {type(edits).__name__}. Returning draft unchanged.")
            return ai_generated_content, stats

        # Groundedness filter: an edit is only applied if its new_text shares
        # meaningful vocabulary with the source material. This catches the
        # model detecting a real error but then inventing a *different*
        # ungrounded replacement instead of using what the source actually
        # says -- a confidently-stated new error is worse than an uncorrected
        # known one.
        grounded_edits, ungrounded_edits = filter_grounded_edits(edits, source_content)
        for u in ungrounded_edits:
            logger.warning(
                f"[{article_id}] UNGROUNDED edit blocked (new_text has no meaningful support "
                f"in source): old_text={u.get('old_text', '')[:80]!r} -> "
                f"new_text={u.get('new_text', '')[:80]!r}"
            )

        rectified, applied, skipped = apply_edits(ai_generated_content, grounded_edits)
        skipped = skipped + [
            {**u, 'skip_reason': 'ungrounded: new_text not supported by source'}
            for u in ungrounded_edits
        ]
        ratio = preservation_ratio(ai_generated_content, rectified)

        stats.update({
            'proposed': len(edits), 'applied': len(applied), 'skipped': len(skipped),
            'ungrounded': len(ungrounded_edits), 'skip_details': skipped,
            'preservation_ratio': ratio,
        })

        logger.info(
            f"[{article_id}] proposed={len(edits)} applied={len(applied)} "
            f"skipped={len(skipped)} (of which ungrounded={len(ungrounded_edits)}) "
            f"preservation_ratio={ratio:.3f}"
        )
        for s in skipped:
            logger.warning(f"[{article_id}] skipped edit ({s.get('skip_reason')}): "
                            f"old_text={s.get('old_text', '')[:80]!r}")

        if ratio < LOW_PRESERVATION_WARNING_THRESHOLD:
            logger.warning(f"[{article_id}] LOW preservation ratio ({ratio:.3f}) -- flag for manual review.")

        contradictions = detect_possible_contradictions(rectified)
        stats['contradictions'] = contradictions
        for c in contradictions:
            logger.warning(
                f"[{article_id}] POSSIBLE CONTRADICTION near '{c['connector']}' -- "
                f"same word(s) {c['overlapping_words']} on both sides. Likely an incompletely-"
                f"fixed swap/reversal; flagging for manual review. Context: ...{c['context']}..."
            )

        rectified = rectified.strip()
        if rectified.startswith('```'):
            rectified = rectified.strip('`').strip()

        return rectified, stats

    except Exception as e:
        logger.exception(f"[{article_id}] Unexpected error during rectification: {e}")
        return ai_generated_content, stats


def run(ai_generated_content: str, source_content: str = "", article_id: str = "") -> str:
    """
    Rectify an AI-generated article by cross-referencing it with the source text.

    Returns:
        str: The rectified article content. Never raises -- any internal
        failure falls back to the original content unchanged, so `rectify-all`
        always produces a file for every article.
    """
    rectified_text, _stats = _rectify_with_stats(ai_generated_content, source_content, article_id)
    return rectified_text
