"""
Prompt templates for the rectification LLM calls.

Design note: we ask for a list of minimal (old_text -> new_text) edits rather
than a full rewrite. This is the single most important prompting decision in
this project -- it's what makes "fix errors without touching correct prose"
achievable, instead of hoping the model "behaves" during a full rewrite.
"""

SYSTEM_PROMPT = (
    "You are a meticulous fact-checking copy editor for a news publication. "
    "You never rewrite prose. You only fix factual errors using the smallest "
    "possible text edits -- like a professional copy editor marking up a "
    "manuscript with minimal red-line corrections, not a ghostwriter producing "
    "a new draft."
)

USER_PROMPT_TEMPLATE = """You will be given:
1. SOURCE MATERIAL: one or more original articles/documents that are the ground truth of facts. There may be more than one source document concatenated together.
2. DRAFT ARTICLE: an AI-generated article written based on the source material. It reads well, but may contain factual errors: wrong numbers, dates, names, prices, specs, quotes, units, or claims that are not actually supported by the source (hallucinations).

TASK: Compare the DRAFT ARTICLE against the SOURCE MATERIAL. Find every factual inconsistency -- every place where the draft's claim contradicts, exaggerates, or invents something not backed by the source.

For each error, produce ONE minimal edit that fixes ONLY that error. Leave every other word, comma, and phrasing exactly as-is in the draft, even if it seems stylistically different from the source, redundant, or awkward. Do not "improve" writing style. Do not fix grammar. Only touch what is factually wrong.

Rules for each edit:
- "old_text" MUST be copied character-for-character from the DRAFT ARTICLE (an exact contiguous span). Keep it as short as possible while still being uniquely identifiable in the draft -- usually just the wrong word(s) or number, plus 1-3 surrounding words only if needed for uniqueness.
- IMPORTANT: if the phrase you want to correct (or similar wording) appears more than once anywhere in the draft, "old_text" MUST include enough surrounding words that it uniquely matches only the one occurrence you mean to fix. A short span that could match multiple places in the draft cannot be applied safely and will be discarded, so when in doubt, include more context rather than less.
- "new_text" is the corrected version of that exact span, in the same tone and style, changing only what is needed to make it factually correct.
- Never include correct, unrelated content inside old_text/new_text.
- If a number, name, date, or spec appears correctly elsewhere in the draft, do not touch it.
- If the draft has no factual errors, return an empty JSON array: []

Respond with ONLY a raw JSON array. No markdown code fences, no commentary, no text before or after the JSON. Format:
[
  {{"old_text": "exact span from draft", "new_text": "corrected span", "reason": "short reason"}}
]

SOURCE MATERIAL:
\"\"\"
{source}
\"\"\"

DRAFT ARTICLE:
\"\"\"
{draft}
\"\"\"
"""
