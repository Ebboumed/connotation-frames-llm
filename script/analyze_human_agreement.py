"""Compare two independent AG News connotation annotation spreadsheets.

Run from the connotation-llm project root:
  python scripts/analyze_human_agreement.py
Place both input .xlsx files under data/annotations/ first.
"""
from pathlib import Path
import csv
from collections import Counter

from openpyxl import load_workbook
from sklearn.metrics import cohen_kappa_score, confusion_matrix

INPUT_DIR = Path('data/annotations')
OUTPUT_DIR = Path('data/processed')
LABELS = ['Negative', 'Neutral', 'Positive']


def read_annotations(filename):
    ws = load_workbook(INPUT_DIR / filename, read_only=True, data_only=True)['Sentence labeling']
    ws.reset_dimensions()
    rows = ws.iter_rows(values_only=True)
    header = [str(x).strip() if x is not None else '' for x in next(rows)]
    required = ['Item ID', 'Verb', 'Dimension', 'Original AG News text',
                'Human label', 'X/Y roles correct?', 'Corrected X', 'Corrected Y']
    missing = [c for c in required if c not in header]
    if missing:
        raise ValueError(f'{filename}: missing columns {missing}')

    result = {}
    for vals in rows:
        row = dict(zip(header, vals))
        item_id = str(row.get('Item ID') or '').strip()
        if not item_id:
            continue
        if item_id in result:
            raise ValueError(f'{filename}: repeated Item ID {item_id}')
        result[item_id] = row
    return result


def clean(value):
    return str(value).strip() if value is not None else ''


def main():
    hamza = read_annotations('agnews_sentence_annotation_Hamza.xlsx')
    mohamed = read_annotations('agnews_sentence_annotation_Mohamed.xlsx')
    common = sorted(hamza.keys() & mohamed.keys())
    print(f'Hamza items: {len(hamza)}; Mohamed items: {len(mohamed)}')
    print(f'Matched Item IDs: {len(common)}')
    if hamza.keys() != mohamed.keys():
        print('Only in Hamza:', sorted(hamza.keys() - mohamed.keys()))
        print('Only in Mohamed:', sorted(mohamed.keys() - hamza.keys()))

    output_rows = []
    for item_id in common:
        h, m = hamza[item_id], mohamed[item_id]
        for field in ['Verb', 'Dimension', 'Original AG News text']:
            if clean(h[field]) != clean(m[field]):
                raise ValueError(f'{item_id}: mismatched {field}; resolve before comparison')

        hl, ml = clean(h['Human label']).title(), clean(m['Human label']).title()
        hrole, mrole = clean(h['X/Y roles correct?']), clean(m['X/Y roles correct?'])
        # A missing role-verification answer is NOT proof of correctness.
        roles_to_review = (hrole.lower() != 'yes' or mrole.lower() != 'yes'
                           or clean(h['Corrected X']) != clean(m['Corrected X'])
                           or clean(h['Corrected Y']) != clean(m['Corrected Y']))
        comparable = hl in LABELS and ml in LABELS
        output_rows.append({
            'item_id': item_id, 'verb': clean(h['Verb']),
            'dimension': clean(h['Dimension']),
            'sentence': clean(h['Original AG News text']),
            'hamza_label': hl, 'mohamed_label': ml,
            'same_label': hl == ml,
            'comparable_3_label': comparable,
            'hamza_roles_correct': hrole, 'mohamed_roles_correct': mrole,
            'hamza_corrected_x': clean(h['Corrected X']),
            'hamza_corrected_y': clean(h['Corrected Y']),
            'mohamed_corrected_x': clean(m['Corrected X']),
            'mohamed_corrected_y': clean(m['Corrected Y']),
            'roles_need_review': roles_to_review,
        })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / 'human_annotation_comparison.csv'
    with output_file.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)

    comparable = [r for r in output_rows if r['comparable_3_label']]
    if not comparable:
        print('No comparable Positive/Neutral/Negative labels. Check annotations.')
        return

    def report(name, rows):
        if not rows:
            return
        h = [r['hamza_label'] for r in rows]
        m = [r['mohamed_label'] for r in rows]
        matches = sum(a == b for a, b in zip(h, m))
        print(f'\n{name}: {matches}/{len(rows)} = {matches/len(rows):.1%} agreement')
        print(f"Cohen's kappa: {cohen_kappa_score(h, m, labels=LABELS):.3f}")
        print('Confusion matrix (rows Hamza; columns Mohamed)')
        print('               Negative Neutral Positive')
        for label, row in zip(LABELS, confusion_matrix(h, m, labels=LABELS)):
            print(f'{label:9s}      {row[0]:3d}     {row[1]:3d}     {row[2]:3d}')

    print(f'\nAll matched items: {sum(r["same_label"] for r in output_rows)}/{len(output_rows)} exact matches (includes nonstandard labels)')
    report('Comparable 3-label items', comparable)
    for dimension in sorted({r['dimension'] for r in comparable}):
        report(dimension, [r for r in comparable if r['dimension'] == dimension])
    print('\nItems with roles requiring review:', sum(r['roles_need_review'] for r in output_rows))
    print('Label disagreements:', sum(not r['same_label'] for r in output_rows))
    print('Saved comparison to:', output_file)
    print('Do not overwrite independent labels during later review.')


if __name__ == '__main__':
    main()
