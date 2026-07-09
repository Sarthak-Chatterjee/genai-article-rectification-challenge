"""
Offline evaluation harness.

`rectified_articles/article_001.txt` .. `article_010.txt` are human-authored
gold-standard corrections shipped with the challenge. Everything from
article_011 onward doesn't have a gold reference.

IMPORTANT: `python rectifier.py rectify-all` OVERWRITES all 104 files in
rectified_articles/, including these 10 gold references. Run this script
BEFORE rectify-all -- it backs the 10 gold files up on first run (to
reference_gold_backup/) so you don't lose your only ground truth, and writes
its own output to eval_output/ instead of touching rectified_articles/.

Usage:
    python evaluate.py
"""
import json
import shutil
from pathlib import Path
import difflib

from rectification_system import _rectify_with_stats

GOLD_BACKUP_DIR = Path('reference_gold_backup')
EVAL_OUTPUT_DIR = Path('eval_output')
REFERENCE_IDS = [f'article_{i:03d}' for i in range(1, 11)]


def backup_gold_once():
    GOLD_BACKUP_DIR.mkdir(exist_ok=True)
    for aid in REFERENCE_IDS:
        src = Path('rectified_articles') / f'{aid}.txt'
        dst = GOLD_BACKUP_DIR / f'{aid}.txt'
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)


def main():
    backup_gold_once()
    EVAL_OUTPUT_DIR.mkdir(exist_ok=True)

    with open('article_mapping.json') as f:
        mapping = {a['article_id']: a for a in json.load(f)}

    results = []
    for aid in REFERENCE_IDS:
        gold_path = GOLD_BACKUP_DIR / f'{aid}.txt'
        if not gold_path.exists():
            print(f"No gold reference for {aid}, skipping.")
            continue

        ai_content = Path(mapping[aid]['ai_generated_file']).read_text(encoding='utf-8')
        source_content = Path(mapping[aid]['source_file']).read_text(encoding='utf-8')
        gold_content = gold_path.read_text(encoding='utf-8')

        our_output, edit_stats = _rectify_with_stats(ai_content, source_content, aid)
        (EVAL_OUTPUT_DIR / f'{aid}.txt').write_text(our_output, encoding='utf-8')

        sim_to_gold = difflib.SequenceMatcher(None, our_output, gold_content).ratio()
        our_preservation = difflib.SequenceMatcher(None, ai_content, our_output).ratio()
        gold_preservation = difflib.SequenceMatcher(None, ai_content, gold_content).ratio()

        results.append({
            'article_id': aid,
            'similarity_to_gold': round(sim_to_gold, 3),
            'our_preservation': round(our_preservation, 3),
            'gold_preservation': round(gold_preservation, 3),
            **edit_stats,
        })

        print(f"{aid}: similarity_to_gold={sim_to_gold:.3f}  "
              f"our_preservation={our_preservation:.3f}  gold_preservation={gold_preservation:.3f}")
        print(f"    edits: proposed={edit_stats['proposed']} applied={edit_stats['applied']} "
              f"skipped={edit_stats['skipped']} finish_reason={edit_stats['finish_reason']}"
              + (f" llm_error={edit_stats['llm_error']}" if edit_stats['llm_error'] else "")
              + (f" parse_error={edit_stats['parse_error']}" if edit_stats['parse_error'] else ""))

    if results:
        avg_sim = sum(r['similarity_to_gold'] for r in results) / len(results)
        avg_pres = sum(r['our_preservation'] for r in results) / len(results)
        print(f"\nAverage similarity to gold:  {avg_sim:.3f}")
        print(f"Average preservation ratio:  {avg_pres:.3f}  "
              f"(gold-standard average is a useful sanity target here)")


if __name__ == '__main__':
    main()
