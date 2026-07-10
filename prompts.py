"""
Prompt templates for the rectification LLM calls.

Design note: we ask for a list of minimal (old_text -> new_text) edits rather
than a full rewrite -- see rectification_system.py's module docstring for why.
The few-shot examples below were added after reviewing real failures against
the gold-standard reference articles: single-word "fixes" that ignore a
grammar cascade (a/an), swap errors fixed on only one side (which creates a
contradiction), fabricated content deleted along with true adjoining text,
and -- most importantly -- the model inventing a *different* ungrounded fact
to replace a detected error instead of using what the source actually says.
"""

SYSTEM_PROMPT = (
    "You are a meticulous fact-checking copy editor for a news publication. "
    "You never rewrite prose. You only fix factual errors using the smallest "
    "possible text edits -- like a professional copy editor marking up a "
    "manuscript with minimal red-line corrections, not a ghostwriter producing "
    "a new draft. You are also extremely conservative: you would rather leave "
    "a suspected error untouched than invent a plausible-sounding replacement "
    "you cannot verify against the source material."
)

FEW_SHOT_EXAMPLES = """
WORKED EXAMPLES:

Example A -- simple factual fix:
Draft: "The ocean covers approximately 63 million square kilometers."
Source: "...approximately 165 million square kilometers..."
Edit: {"old_text": "63 million", "new_text": "165 million", "reason": "wrong area figure"}

Example B -- reversed / swapped facts must be fixed TOGETHER, not one side at a time:
Draft: "The new phone has a titanium build, unlike the aluminium body of its predecessor."
Source: "...the new phone has an aluminium build, unlike the titanium body used in previous models..."
WRONG -- fixes only one side, leaving a contradictory/duplicated result ("aluminium ... instead of aluminium"):
  {"old_text": "titanium build", "new_text": "aluminium build"}
CORRECT -- both halves of the comparison are fixed in one edit, so the result stays internally consistent:
  {"old_text": "a titanium build, unlike the aluminium body of its predecessor", "new_text": "an aluminium build, unlike the titanium body of its predecessor"}
Note the article "a" was also updated to "an" as part of the same edit, because the corrected word requires it.

Example C -- a grammar cascade (a/an, singular/plural) must travel with the fix, not be left behind:
Draft: "It now has a 18-megapixel front camera."
Source confirms: "...18-megapixel front camera..."
Edit: {"old_text": "a 18-megapixel", "new_text": "an 18-megapixel", "reason": "article agreement: 18 starts with a vowel sound"}

Example D -- deleting fabricated content: touch ONLY the fabricated span, never the true text next to it:
Draft: "The film faced criticism for its portrayal of a real historical figure. His grandson praised the depiction and sent a letter of appreciation to the producer."
The source only supports the first sentence; the second sentence is fabricated and appears nowhere in the source.
WRONG -- deletes the true first sentence along with the fabricated second one:
  {"old_text": "The film faced criticism for its portrayal of a real historical figure. His grandson praised the depiction and sent a letter of appreciation to the producer.", "new_text": ""}
CORRECT -- keeps the true sentence untouched, removes only the fabricated one:
  {"old_text": " His grandson praised the depiction and sent a letter of appreciation to the producer.", "new_text": ""}

Example E -- do NOT invent a replacement fact you cannot verify. This is the single most important rule:
Draft: "The team scripted history by winning the tournament."
If the source clearly states what actually happened (e.g. "...reached the semi-final..."), use exactly that:
  {"old_text": "winning the tournament", "new_text": "reaching the semi-final", "reason": "source states they reached the semi-final, not that they won"}
If instead the source is vague, silent, or you are not fully certain what it says about this specific claim,
DO NOT GUESS a specific-sounding replacement. Propose no edit for that span at all. A wrong guess that reads
as confidently correct is worse than an uncorrected error, because nobody will know to double-check it.

Example F -- copy the exact formatting/symbol used in the source, don't substitute an equivalent:
Draft: "...priced at $1,34,900."
Source: "...priced at \u20b91,34,900."
WRONG -- a valid alternative notation, but not what the source actually uses:
  {"old_text": "$1,34,900", "new_text": "Rs. 1,34,900"}
CORRECT -- copies the precise symbol from the source:
  {"old_text": "$1,34,900", "new_text": "\u20b91,34,900"}
"""

USER_PROMPT_TEMPLATE = """You will be given:
1. SOURCE MATERIAL: one or more original articles/documents that are the ground truth of facts. There may be more than one source document concatenated together.
2. DRAFT ARTICLE: an AI-generated article written based on the source material. It reads well, but may contain factual errors: wrong numbers, dates, names, prices, specs, quotes, units, reversed/swapped facts, or claims not actually supported by the source (hallucinations).

TASK: Compare the DRAFT ARTICLE against the SOURCE MATERIAL. Find every factual inconsistency and produce minimal edits that fix them.

RULES:
- "old_text" MUST be copied character-for-character from the DRAFT ARTICLE. Keep it as short as possible while still being uniquely identifiable and complete enough to fix the whole problem in one edit (see Example B: a swap needs both halves in one edit, not two separate ones).
- "new_text" is the corrected version of that exact span, in the same tone and style.
- If your fix changes what article (a/an), plural/singular, or other agreement is needed in the surrounding words, EXTEND old_text/new_text to include that word too -- never leave a dangling "a" before a word that now needs "an", or vice versa (see Example C).
- When removing fabricated content that sits next to true content in the same sentence or paragraph, scope old_text to ONLY the fabricated portion. Never delete true, source-supported text just because it's adjacent to something fake (see Example D).
- Only propose a correction if the exact corrected fact is clearly and explicitly stated in the SOURCE MATERIAL. If you suspect an error but the source doesn't clearly state the specific correct fact, do not propose an edit for it at all -- do not invent a plausible-sounding replacement (see Example E). This is the most important rule: an invented "correction" is a worse error than the one it replaces.
- When fixing a number, unit, currency, or symbol, copy the exact character/format used in the source material rather than an equivalent representation (see Example F).
- Never include correct, unrelated content inside old_text/new_text.
- If the draft has no factual errors, return an empty JSON array: []

Respond with ONLY a raw JSON array. No markdown code fences, no commentary, no text before or after the JSON. Format:
[
  {{"old_text": "exact span from draft", "new_text": "corrected span", "reason": "short reason"}}
]
{few_shot}
SOURCE MATERIAL:
\"\"\"
{source}
\"\"\"

DRAFT ARTICLE:
\"\"\"
{draft}
\"\"\"
"""


def build_user_prompt(source: str, draft: str) -> str:
    return USER_PROMPT_TEMPLATE.format(few_shot=FEW_SHOT_EXAMPLES, source=source, draft=draft)
