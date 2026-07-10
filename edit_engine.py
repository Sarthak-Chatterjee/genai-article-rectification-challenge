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
import logging

logger = logging.getLogger(__name__)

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

        # if there's exactly one occurrence, replace it;
        # if none, try fuzzy find; 
        # if multiple, 
        # 1. for single word old_text, replace all occurrences; 2. for multi-word old_text, skip and log ambiguity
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
            logger.warning(f"Ambiguous edit: old_text '{old}' occurs {occurrences} times in draft.")
            print(f"Ambiguous edit: old_text '{old}' occurs {occurrences} times in draft.")
            if len(old.split()) == 1:  # single word
                logger.warning(f"Single-word old_text '{old}' occurs multiple times; replacing all occurrences.")
                print(f"Single-word old_text '{old}' occurs multiple times; replacing all occurrences.")
                text = text.replace(old, new)
                applied.append(edit)
            else:
                skipped.append({**edit, 'skip_reason': f'ambiguous: {occurrences} occurrences'})

    return text, applied, skipped


def preservation_ratio(original: str, rectified: str) -> float:
    """Similarity ratio between original and rectified text.
    1.0 = untouched, closer to 0 = heavily rewritten.
    Used as a guardrail metric, not to block saving the file."""
    return difflib.SequenceMatcher(None, original, rectified).ratio()


# --- Groundedness check ---------------------------------------------------
# A real failure mode observed in practice: the model correctly identifies
# that a claim is FALSE, but then invents a DIFFERENT, equally ungrounded
# replacement instead of using what the source actually says (e.g. "won the
# World Cup" -> a fabricated "played in a Tri-Series" that appears nowhere in
# the source). Prompting alone can't fully prevent this, so this is a
# deterministic second line of defense: an edit is only applied if its
# new_text shares meaningful vocabulary with the source material.

_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "by",
    "with", "is", "are", "was", "were", "this", "that", "its", "their", "his",
    "her", "as", "from", "it", "be", "has", "have", "had", "but", "not",
    "than", "then", "also", "into", "over", "after", "before", "which",
}


def _significant_tokens(text: str) -> set:
    """Tokens worth checking for source support: numbers and acronyms
    regardless of length (facts like '56' or 'UAE' matter most and are
    exactly the tokens a length-only filter would wrongly discard), plus
    longer content words minus stopwords."""
    tokens = re.findall(r"[A-Za-z0-9']+", text)
    sig = set()
    for t in tokens:
        tl = t.lower()
        if t.isdigit():
            sig.add(tl)
        elif t.isupper() and len(t) >= 2:
            sig.add(tl)
        elif len(t) > 3 and tl not in _STOPWORDS:
            sig.add(tl)
    return sig


def is_grounded(new_text: str, source_content: str, min_overlap_ratio: float = 0.35) -> bool:
    """Heuristic check: does new_text share enough vocabulary with the source
    material to be plausibly supported by it? Deliberately permissive (a
    moderate overlap ratio, not 100%) since source and draft often phrase the
    same fact with different wording/formatting -- the goal is to catch
    wholesale fabrication (near-zero overlap), not to demand identical
    phrasing. An empty new_text (a deletion) always passes -- there's nothing
    to verify support for when removing content."""
    sig_tokens = _significant_tokens(new_text)
    if not sig_tokens:
        return True
    source_tokens = _significant_tokens(source_content)
    found = sum(1 for t in sig_tokens if t in source_tokens)
    return (found / len(sig_tokens)) >= min_overlap_ratio


def filter_grounded_edits(edits: list, source_content: str):
    """Split proposed edits into (grounded, ungrounded) based on is_grounded().
    Ungrounded edits are never applied -- an uncorrected known error is safer
    than a confidently-stated new one."""
    grounded, ungrounded = [], []
    for e in edits:
        if isinstance(e, dict) and not is_grounded(e.get('new_text', ''), source_content):
            ungrounded.append(e)
        else:
            grounded.append(e)
    return grounded, ungrounded


# --- Contradiction / duplicate-wording detector ---------------------------
# Catches the specific artifact that shows up when a "swap" error (two facts
# reversed relative to each other) only gets fixed on one side, e.g. "an
# aluminium build instead of aluminium body" -- the same word ends up on both
# sides of a contrast connector. This is a heuristic flag for manual review,
# not an automatic fix -- resolving it properly requires re-reasoning about
# the sentence, which is the prompt's job, not this scan's.

_CONTRAST_CONNECTORS = ['instead of', 'rather than', 'unlike', 'as opposed to']


def detect_possible_contradictions(text: str):
    """Return a list of {connector, context, overlapping_words} for any spot
    where the same content word appears on both sides of a contrast phrase --
    a strong signal that a swap/reversal edit only got applied to one side."""
    findings = []
    for connector in _CONTRAST_CONNECTORS:
        for m in re.finditer(re.escape(connector), text, re.IGNORECASE):
            start, end = m.span()
            before = text[max(0, start - 60):start]
            after = text[end:end + 60]
            before_words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", before)}
            after_words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", after)}
            overlap = before_words & after_words
            if overlap:
                findings.append({
                    'connector': connector,
                    'context': text[max(0, start - 60):end + 60].strip(),
                    'overlapping_words': sorted(overlap),
                })
    return findings
