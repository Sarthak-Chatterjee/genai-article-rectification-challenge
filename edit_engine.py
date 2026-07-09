"""
Core logic for turning a list of proposed (old_text -> new_text) edits into a
rectified article, safely.

Design goals:
- Never crash on malformed model output (caller relies on that for rectify-all
  to process all 104 articles without stopping).
- Never silently apply an ambiguous edit (if old_text appears more than once,
  we don't guess which occurrence was meant -- we skip and log it).
- Tolerate small formatting drift between what the model "quotes" as old_text
  and the actual draft text (curly vs straight quotes, doubled spaces), via a
  regex-based fuzzy fallback -- using only the standard library.
"""

import json
import re
import difflib
import unicodedata


def normalize(s: str) -> str:
    """Canonicalize Unicode composition (NFC). Needed because the model's
    output and the on-disk text can render identically but use different
    underlying byte sequences for the same visual characters -- this is
    common with Indic scripts (Devanagari, etc.) where a character can be a
    single precomposed codepoint or a base+combining-mark sequence. Without
    this, exact-match AND the whitespace/quote fuzzy fallback both fail
    silently on such text."""
    return unicodedata.normalize('NFC', s)


def _attempt_json_repair(text: str):
    """Best-effort recovery for a truncated JSON array (e.g. the model ran out
    of output tokens mid-response). Trims back to the last fully-closed `{...}`
    object and discards whatever incomplete object came after it, rather than
    throwing away every edit the model did manage to finish.

    This is inherently a heuristic (it assumes '}' marks a real object boundary,
    which could rarely be wrong if a value itself contains a literal '}'), but
    it recovers real, usable edits from a truncated response instead of falling
    back to zero edits."""
    last_close = text.rfind('}')
    if last_close == -1:
        raise ValueError("no complete edit objects found to repair")
    repaired = text[:last_close + 1].rstrip().rstrip(',')
    if not repaired.endswith(']'):
        repaired += ']'
    return json.loads(repaired)


def extract_json_array(raw_text: str):
    """Extract a JSON array from raw LLM output, tolerating markdown fences,
    stray preamble/postamble text, and truncated (cut-off) responses."""
    text = raw_text.strip()

    text = re.sub(r'^```(?:json)?\s*', '', text)
    text = re.sub(r'\s*```$', '', text)
    text = text.strip()

    start = text.find('[')
    if start == -1:
        raise ValueError("no JSON array found in model output")
    text = text[start:]

    end = text.rfind(']')
    if end != -1:
        try:
            return json.loads(text[:end + 1])
        except json.JSONDecodeError:
            pass  # falls through to repair below

    # Either there's no closing ']' at all, or the naive slice didn't parse --
    # both point to a truncated response. Try to salvage the complete objects.
    return _attempt_json_repair(text)


def _build_fuzzy_pattern(old_text: str):
    """Build a regex that matches `old_text` while tolerating whitespace-run
    differences and straight/curly quote variants."""
    tokens = old_text.split()
    if not tokens:
        return None
    escaped_tokens = [re.escape(t) for t in tokens]
    pattern = r'\s+'.join(escaped_tokens)
    pattern = pattern.replace("'", "['\u2018\u2019]").replace('"', '["\u201c\u201d]')
    try:
        return re.compile(pattern)
    except re.error:
        return None


def _fuzzy_find(haystack: str, needle: str):
    pattern = _build_fuzzy_pattern(needle)
    if pattern is None:
        return None
    m = pattern.search(haystack)
    if m:
        return m.start(), m.end()
    return None


def apply_edits(text: str, edits: list):
    """Apply a list of {old_text, new_text} edits to `text`.

    Returns (rectified_text, applied_edits, skipped_edits). Never raises --
    any edit that can't be safely located is skipped and reported, not guessed at.
    """
    text = normalize(text)
    applied, skipped = [], []

    for edit in edits:
        if not isinstance(edit, dict):
            skipped.append({'raw': edit, 'skip_reason': 'edit is not an object'})
            continue

        old = normalize((edit.get('old_text') or '').strip())
        new = normalize(edit.get('new_text', ''))

        if not old:
            skipped.append({**edit, 'skip_reason': 'empty old_text'})
            continue

        occurrences = text.count(old)

        if occurrences == 1:
            text = text.replace(old, new, 1)
            applied.append(edit)
        elif occurrences == 0:
            match = _fuzzy_find(text, old)
            if match:
                start, end = match
                text = text[:start] + new + text[end:]
                applied.append(edit)
            else:
                skipped.append({**edit, 'skip_reason': 'old_text not found in draft'})
        else:
            skipped.append({**edit, 'skip_reason': f'ambiguous: {occurrences} occurrences'})

    return text, applied, skipped


def preservation_ratio(original: str, rectified: str) -> float:
    """Similarity ratio between original and rectified text.
    1.0 = untouched, closer to 0 = heavily rewritten.
    Used as a guardrail metric, not to block saving the file."""
    return difflib.SequenceMatcher(None, original, rectified).ratio()
