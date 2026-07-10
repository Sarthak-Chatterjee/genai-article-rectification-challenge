"""
Lightweight self-contained tests for edit_engine.py -- no network/LLM calls,
so these run instantly and can be part of a CI step or a pre-submission sanity check.

Run with: python test_edit_engine.py
"""
from edit_engine import (
    extract_json_array, apply_edits, preservation_ratio,
    is_grounded, filter_grounded_edits, detect_possible_contradictions,
)


def test_extract_json_array_plain():
    raw = '[{"old_text": "a", "new_text": "b", "reason": "x"}]'
    assert extract_json_array(raw) == [{"old_text": "a", "new_text": "b", "reason": "x"}]


def test_extract_json_array_with_fences():
    raw = '```json\n[{"old_text": "a", "new_text": "b"}]\n```'
    assert extract_json_array(raw) == [{"old_text": "a", "new_text": "b"}]


def test_extract_json_array_with_preamble_and_postamble():
    raw = 'Here are the edits:\n[{"old_text": "a", "new_text": "b"}]\nHope that helps!'
    assert extract_json_array(raw) == [{"old_text": "a", "new_text": "b"}]


def test_extract_json_array_empty_list():
    raw = '  []  '
    assert extract_json_array(raw) == []


def test_extract_json_array_repairs_truncated_response():
    # Simulates a reasoning model running out of output tokens mid-response --
    # the array never closes and the last object is cut off mid-field.
    raw = '[{"old_text": "a", "new_text": "b", "reason": "x"}, {"old_text": "c", "new_te'
    result = extract_json_array(raw)
    assert result == [{"old_text": "a", "new_text": "b", "reason": "x"}]


def test_extract_json_array_repairs_truncated_with_trailing_comma_only():
    raw = '[{"old_text": "a", "new_text": "b"},'
    result = extract_json_array(raw)
    assert result == [{"old_text": "a", "new_text": "b"}]


def test_extract_json_array_no_array_at_all_raises():
    raw = 'The article has no factual errors.'
    try:
        extract_json_array(raw)
        assert False, "expected an error when no '[' is present"
    except ValueError:
        pass


def test_apply_single_exact_edit():
    text = "The Pacific Ocean covers 63 million square kilometers."
    edits = [{"old_text": "63 million", "new_text": "165 million"}]
    rectified, applied, skipped = apply_edits(text, edits)
    assert rectified == "The Pacific Ocean covers 165 million square kilometers."
    assert len(applied) == 1 and len(skipped) == 0


def test_apply_edit_ambiguous_is_skipped_not_guessed():
    text = "It is 12MP. It is 12MP again."
    edits = [{"old_text": "12MP", "new_text": "48MP"}]
    rectified, applied, skipped = apply_edits(text, edits)
    assert rectified == text, "ambiguous edits must not be blindly applied"
    assert len(applied) == 0 and len(skipped) == 1


def test_apply_edit_fuzzy_whitespace_tolerance():
    text = "The price is $1,099   for the base model."
    edits = [{"old_text": "The price is $1,099 for the base model.",
              "new_text": "The price is $1,199 for the base model."}]
    rectified, applied, skipped = apply_edits(text, edits)
    assert "1,199" in rectified
    assert len(applied) == 1


def test_apply_edit_not_found_is_skipped_not_crashed():
    text = "Nothing to see here."
    edits = [{"old_text": "this text does not exist anywhere", "new_text": "replacement"}]
    rectified, applied, skipped = apply_edits(text, edits)
    assert rectified == text
    assert len(skipped) == 1


def test_apply_edits_multiple_sequential():
    text = "Alpha is 10. Beta is 20. Gamma is 30."
    edits = [
        {"old_text": "10", "new_text": "15"},
        {"old_text": "30", "new_text": "35"},
    ]
    rectified, applied, skipped = apply_edits(text, edits)
    assert rectified == "Alpha is 15. Beta is 20. Gamma is 35."
    assert len(applied) == 2 and len(skipped) == 0


def test_malformed_edit_object_does_not_crash():
    text = "Some text."
    edits = ["not a dict", {"old_text": "", "new_text": "x"}]
    rectified, applied, skipped = apply_edits(text, edits)
    assert rectified == text
    assert len(skipped) == 2


def test_preservation_ratio_identical():
    assert preservation_ratio("abc", "abc") == 1.0


def test_preservation_ratio_partial_change():
    ratio = preservation_ratio("abcdefgh", "abcXefgh")
    assert 0 < ratio < 1.0


def test_grounded_edit_passes():
    source = "The Pacific Ocean covers 165 million square kilometers."
    assert is_grounded("165 million square kilometers", source) is True


def test_deletion_always_grounded():
    # Empty new_text (a deletion) has nothing to verify support for.
    assert is_grounded("", "any source content") is True


def test_ungrounded_fabrication_is_blocked():
    # Reproduces the reported Afghanistan case: the model correctly flags
    # "winning the tournament" as false, but invents an unrelated fact
    # instead of using what the source says.
    source = (
        "Afghanistan, led by Rashid Khan, reached the semi-final of the 2024 "
        "ICC T20 World Cup before losing to South Africa in Tarouba."
    )
    fabricated = "playing in the 2024 UAE T20I Tri-Series"
    assert is_grounded(fabricated, source) is False


def test_grounded_correction_using_actual_source_fact_passes():
    source = (
        "Afghanistan, led by Rashid Khan, reached the semi-final of the 2024 "
        "ICC T20 World Cup before losing to South Africa in Tarouba."
    )
    correct_replacement = "reaching the 2024 ICC T20 World Cup semi-final"
    assert is_grounded(correct_replacement, source) is True


def test_filter_grounded_edits_splits_correctly():
    source = "The device has an aluminium build, unlike the titanium body used before."
    edits = [
        {"old_text": "a", "new_text": "aluminium build", "reason": "real fact"},
        {"old_text": "b", "new_text": "invented nonexistent specification xyz123", "reason": "fabricated"},
    ]
    grounded, ungrounded = filter_grounded_edits(edits, source)
    assert len(grounded) == 1 and len(ungrounded) == 1
    assert grounded[0]['old_text'] == 'a'
    assert ungrounded[0]['old_text'] == 'b'


def test_detect_contradiction_from_incomplete_swap():
    # Reproduces the reported iPhone case: only one side of a swap got fixed,
    # leaving the same word on both sides of "instead of".
    text = "iPhone 17 has a aluminium build instead of aluminium body."
    findings = detect_possible_contradictions(text)
    assert len(findings) == 1
    assert 'aluminium' in findings[0]['overlapping_words']


def test_no_contradiction_when_swap_fixed_correctly():
    text = "iPhone 17 has an aluminium build instead of the titanium body of its predecessor."
    findings = detect_possible_contradictions(text)
    assert findings == []


if __name__ == '__main__':
    tests = [obj for name, obj in list(globals().items()) if name.startswith('test_')]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"OK   {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    if failed:
        raise SystemExit(1)
