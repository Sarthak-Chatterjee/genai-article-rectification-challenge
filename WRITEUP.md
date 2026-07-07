# Approach Write-up: AI Article Rectification

## The core problem
The brief has two competing constraints: fix every factual error, but barely touch the text.
Most naive approaches ("ask the LLM to rewrite this article and fix the errors") fail the second
constraint — even with an explicit instruction not to, models tend to reword correct sentences
during a full rewrite (different synonyms, re-ordered clauses, "improved" phrasing).

## Design choice: edits-as-data, not rewrite-as-text
Instead of asking the LLM to output a corrected article, I ask it to output a **JSON list of minimal
`{old_text, new_text}` edits** — the smallest possible span that needs to change, copied verbatim from
the draft. I then apply those edits with plain Python string replacement (`edit_engine.apply_edits`),
never touching anything the model didn't explicitly flag.

This gives three benefits over a full rewrite:
1. **Preservation is structural, not hoped-for.** Anything not named in an edit is byte-identical to
   the AI-generated draft, by construction.
2. **Cheaper.** Output tokens are a short edit list, not a full ~500-word article, which matters
   given the fixed token budget.
3. **Auditable.** Every change has a `reason` and is logged individually — I can see exactly what
   was changed and why, per article, which also makes debugging much faster than diffing two full
   article rewrites by eye.

## Safety / robustness (the "must process all 104" requirement)
Since a single failed article can't be allowed to stop the batch, every layer has a safe fallback
that returns the article unchanged rather than raising:
- **LLM call**: retried up to 4 times with linear backoff (`llm_client.py`) before giving up.
- **JSON parsing**: tolerates markdown fences and stray pre/postamble text the model might add
  despite instructions (`edit_engine.extract_json_array`).
- **Edit application**: if `old_text` appears 0 times, I try a whitespace/quote-tolerant fuzzy
  match; if it appears more than once, the edit is **skipped, not guessed at** — I'd rather leave
  a real error uncorrected in a rare edge case than risk corrupting the wrong occurrence of a
  common phrase.
- **Any unexpected exception** anywhere in the pipeline is caught in `rectification_system.run()`,
  logged, and falls back to returning the original draft, so `rectify_all()`'s own try/except never
  even needs to fire in practice.

All decisions (edits applied, edits skipped and why, per-article preservation ratio) are written to
`logs/rectification.log` for post-hoc review.

## Evaluation methodology
`rectified_articles/article_001.txt`–`article_010.txt` are human-authored gold corrections shipped
with the challenge. `evaluate.py` backs these up (running `rectify-all` would otherwise overwrite
them), reruns the pipeline on just those 10, and reports:
- **Similarity to gold** (sequence-match ratio between our output and the human correction)
- **Our preservation ratio** vs. **the gold-standard's own preservation ratio** as a sanity baseline

I used this to iterate on the prompt (e.g., tightening the instruction to keep `old_text` short and
unique) before spending budget on the full 104-article run.

## Key assumptions
- The `source_articles/` files sometimes concatenate more than one original article (as seen in
  `article_001.txt`) — the prompt treats the whole file as one pool of ground-truth facts to check
  against, not a single article.
- "Factual error" is interpreted broadly: wrong numbers/dates/names/specs/prices, and claims present
  in the draft that aren't supported anywhere in the source (hallucinated details), not just
  outright contradictions.
- `budget_checker.py` targets a LiteLLM-proxy-style `/key/info` endpoint, which isn't part of Groq's
  direct OpenAI-compatible API. Since this project uses a personal Groq key (per the setup
  instructions), that script isn't expected to return meaningful data against `api.groq.com` — usage
  can instead be checked on the Groq console.

## What I'd improve with more time/budget
- A second "critic" LLM pass that reviews the proposed edit list against the source before
  applying it, to catch cases where the first pass missed a subtler hallucination.
- Replacing the whitespace-tolerant regex fallback with a proper fuzzy-match library for edge cases
  where the model paraphrases `old_text` slightly instead of quoting it exactly.

## Dependencies
No new dependencies were needed beyond the starter kit's `litellm` and `python-dotenv` —
`edit_engine.py`'s JSON extraction, fuzzy matching, and diff-based preservation metric are all
implemented with the standard library (`json`, `re`, `difflib`), so `requirements.txt` is unchanged.
