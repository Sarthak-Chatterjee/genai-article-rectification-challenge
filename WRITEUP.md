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

## Debugging notes from the eval run
Running `evaluate.py` against the 10 gold references on a free Groq key surfaced two real
issues, both now fixed:

1. **Windows log-encoding crash on non-Latin scripts.** One of the source articles is in
   Hindi/Nepali (Devanagari script). The log file was opened with the platform-default encoding
   (`cp1252` on Windows), which can't represent those characters, so every log line touching that
   content silently failed to write. Fixed by opening the log file with `encoding='utf-8'`
   explicitly, and by mirroring all logs to the console too, so failures are visible immediately
   instead of requiring a separate log file to debug.
2. **Silent truncation on the reasoning model.** `gpt-oss-120b` spends output tokens on internal
   reasoning before writing its final answer. Without an explicit `max_tokens`, articles needing
   many corrections could have their JSON edit list cut off mid-response, which failed to parse and
   fell back (correctly, but silently) to returning the article unchanged — 7 of the first 10 test
   articles got zero edits applied as a result, despite the gold references proving real corrections
   were needed. Fixed three ways: (a) explicit, generous `max_tokens`; (b) surfacing `finish_reason`
   so a `'length'` (truncated) response is logged as an actionable warning instead of a silent
   no-op; (c) a best-effort JSON-repair step that salvages whichever edits were fully written before
   the cutoff, rather than discarding the entire response over one incomplete trailing object.

`evaluate.py` now prints `proposed/applied/skipped/finish_reason` per article directly to the
console, so this kind of issue is visible on the very next run instead of requiring a log-file dive.

3. **Rate-limit risk over 104 sequential calls.** The eval run showed noticeable latency variance
   between calls (a few seconds to ~90s), consistent with a free-tier rate limit occasionally being
   brushed up against. Added a small fixed pacing delay between articles in `rectifier.py`'s
   `rectify_all()`/`test()` loops to reduce how often that happens across the full 104-article run,
   on top of the existing per-call retry/backoff in `llm_client.py`.

4. **Hard TPM (tokens-per-minute) ceiling, not a transient rate limit.** Once `max_tokens` was
   raised to fix the truncation issue above, every request started failing with `413 Request too
   large ... tokens per minute (TPM): Limit 8000`. This account's free tier caps `openai/gpt-oss-120b`
   at 8,000 tokens per request (prompt + `max_tokens` combined) -- and critically, this is a
   **structural** rejection, not a transient one: retrying the identical request four times in a row
   failed identically every time, since a request that's too large can never succeed by simply
   waiting and resending it. Fixed by:
   - Estimating prompt size with a cheap heuristic (`llm_client.estimate_tokens`) and sizing
     `max_tokens` adaptively so `prompt + max_tokens` stays safely under the 8,000 limit, instead of
     using one fixed value regardless of how long a given article's source material is.
   - Detecting this specific error pattern in the retry loop and **shrinking** `max_tokens` before
     the next attempt, rather than retrying unchanged -- so a bad initial estimate self-corrects
     within the same article instead of exhausting all retries on a doomed request.
   - The token estimator is deliberately more conservative for non-ASCII text (Devanagari, etc.),
     since English-centric BPE tokenizers typically use more tokens per character for those scripts
     than for plain ASCII, and under-estimating would just recreate the same 413.

## What I'd improve with more time/budget
- A second "critic" LLM pass that reviews the proposed edit list against the source before
  applying it, to catch cases where the first pass missed a subtler hallucination.
- Replacing the whitespace-tolerant regex fallback with a proper fuzzy-match library for edge cases
  where the model paraphrases `old_text` slightly instead of quoting it exactly.

## Dependencies
No new dependencies were needed beyond the starter kit's `litellm` and `python-dotenv` —
`edit_engine.py`'s JSON extraction, fuzzy matching, and diff-based preservation metric are all
implemented with the standard library (`json`, `re`, `difflib`), so `requirements.txt` is unchanged.
