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

## Quality issues found by comparing against the gold-standard articles

Running against the 10 gold references surfaced four distinct failure modes beyond the
infrastructure bugs above -- these are reasoning/quality issues, not crashes, so they needed a
different kind of fix (prompting + a couple of deterministic guardrails, rather than retry logic).

1. **Swapped/reversed facts fixed on only one side.** E.g. "titanium build instead of aluminium
   body" (both words swapped relative to source) was corrected to "aluminium build instead of
   aluminium body" -- the model fixed one occurrence and left a self-contradictory duplicate.
   Added a worked few-shot example in `prompts.py` showing that a swap must be fixed as **one**
   edit spanning both halves, not two independent single-word edits. As a safety net that doesn't
   depend on the model getting this right, `edit_engine.detect_possible_contradictions()` scans the
   final text for "same word on both sides of a contrast connector" (instead of / rather than /
   unlike) and logs it as a manual-review flag. It's a heuristic, not an automatic fix -- properly
   resolving it requires re-reasoning about the sentence, which is the prompt's job.

2. **Grammar cascades (a/an) left behind.** Fixing "12MP" to "18MP" without updating the preceding
   "a" to "an" produces "a 18MP", which is wrong. Added an explicit rule + worked example instructing
   the model to extend the edit span to cover agreement words whenever the correction changes what's
   grammatically required.

3. **Over-broad deletions swallowing true content.** A paragraph mixing one true sentence with two
   fabricated ones got deleted in its entirety, when only the fabricated tail should have been
   removed. Added a worked example contrasting the wrong (delete-everything) and correct
   (delete-only-the-fake-part) edits for exactly this pattern.

4. **The most serious one: inventing a *different* ungrounded fact to replace a detected error.**
   In the Afghanistan cricket example, the model correctly identified "winning the tournament" as
   false, but replaced it with a fabricated "UAE T20I Tri-Series" that appears nowhere in the source,
   instead of the source's actual "reached the semi-final". This can't be fully solved by prompting
   alone (though Example E in the few-shot set now explicitly instructs the model not to guess), so
   it's also enforced in code: `edit_engine.is_grounded()` checks whether a proposed `new_text` shares
   meaningful vocabulary (numbers, acronyms, and content words) with the source material, and
   `filter_grounded_edits()` blocks any edit that fails this check before it's ever applied. The
   design choice here is deliberate: an uncorrected known error is safer than a confidently-stated
   new one, because the former is at least recognizable as unfixed, while the latter looks like a
   deliberate, verified correction.

5. **Formatting/symbol substitution.** ₹1,34,900 (source) was "corrected" to Rs. 1,34,900 -- factually
   equivalent, but not what the source actually uses. Added a worked example instructing the model to
   copy the exact symbol/format from the source rather than an equivalent representation.

The groundedness check (#4) is a heuristic word-overlap ratio, not a semantic entailment check --
it will occasionally under- or over-trust an edit if the source phrases the same fact very
differently (e.g. "18-megapixel" vs "18MP"). It's tuned to a moderate threshold specifically so it
catches wholesale fabrication (near-zero vocabulary overlap) without being so strict that it
rejects legitimate corrections phrased slightly differently than the source.

## What I'd improve with more time/budget
- A second "critic" LLM pass that reviews the proposed edit list (or the final rectified text)
  against the source before finalizing -- this would catch groundedness and contradiction issues
  semantically instead of via the heuristic word-overlap/regex checks currently used, at the cost
  of a second API call (and a second chance to hit the TPM ceiling) per article.
- Replacing the whitespace-tolerant regex fallback with a proper fuzzy-match library for edge cases
  where the model paraphrases `old_text` slightly instead of quoting it exactly.

## Dependencies
No new dependencies were needed beyond the starter kit's `litellm` and `python-dotenv` —
`edit_engine.py`'s JSON extraction, fuzzy matching, and diff-based preservation metric are all
implemented with the standard library (`json`, `re`, `difflib`), so `requirements.txt` is unchanged.
