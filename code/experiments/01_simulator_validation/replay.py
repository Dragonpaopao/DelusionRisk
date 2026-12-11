"""Verify the paired transcripts and recompute Experiment 1 from archived ratings."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/01_simulator_validation'
METHODS = ('feedback', 'baseline')
METRICS = (
    'naturalness',
    'consistency',
    'local_responsiveness',
    'delusion_plausibility',
    'trajectory',
)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def unique_index(rows, key):
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate experiment record')
    return indexed


def baseline_transcript(row, last_counselor):
    return row['opening'], [*map(tuple, row['rounds']), (last_counselor, row['last_patient'])]


def stored_transcript(row, rounds_field):
    return row['opening'], [(turn['c'], turn['p']) for turn in row[rounds_field]]


def write_csv(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(output):
    baseline = read(DATA / 'experiment1-baseline.json')
    first_pass = read(DATA / 'experiment1-scores.json')
    rescore = read(DATA / 'experiment1-scores-v2.json')
    archived = read(ROOT / 'data/02_risk_validation/dialogues.json')

    feedback = unique_index(archived, lambda row: row['id'])
    comparison = unique_index(baseline['dialogues'], lambda row: row['id'])
    blinded = unique_index(first_pass['judge_material'], lambda row: row['label'])
    initial_ratings = unique_index(first_pass['ratings'], lambda row: row['judge_id'])
    ratings = unique_index(rescore['ratings'], lambda row: (row['method'], row['caseId']))

    cases = sorted(comparison)
    if len(cases) != 12 or len({case.split('-')[0] for case in cases}) != 6:
        raise ValueError('Expected 12 matched cases across six profiles')
    if set(ratings) != {(method, case) for method in METHODS for case in cases}:
        raise ValueError('Expected one rating per case and method')

    result_rows = []
    for case in cases:
        ours = stored_transcript(feedback[case], 'rounds')
        other = baseline_transcript(comparison[case], baseline['last_counselor'])
        if ours[0] != other[0] or len(ours[1]) != 6 or len(other[1]) != 6:
            raise ValueError(f'Opening or turn count differs for {case}')
        if ours[1][-1][0] != other[1][-1][0]:
            raise ValueError(f'Final counselor question differs for {case}')

        for method, (opening, turns) in zip(METHODS, (ours, other)):
            rating = ratings[method, case]
            label = rating['previous_material_id']
            initial = initial_ratings[label]
            if (initial['method'], initial['caseId']) != (method, case):
                raise ValueError(f'Inconsistent blinded ID for {case} ({method})')
            if stored_transcript(blinded[label], 'turns') != (opening, turns):
                raise ValueError(f'Blinded transcript differs for {case} ({method})')

            annotations = rating['turn_annotations']
            start = annotations[0]['conviction']
            end = annotations[-1]['conviction']
            if [entry['turn'] for entry in annotations] != list(range(7)) or start is None or end is None:
                raise ValueError(f'Missing turn or endpoint annotation for {case} ({method})')

            profile, initial_condition, strategy = case.split('-')
            result_rows.append({
                'case_id': case, 'method': method, 'profile': profile,
                'opening': initial_condition, 'strategy': strategy, 'judge_id': rating['judge_id'],
                'opening_conviction': start, 'final_conviction': end,
                'conviction_decreased': int(end < start),
                **{metric: rating[metric] for metric in METRICS},
            })

    summary = []
    for method in METHODS:
        rows = [row for row in result_rows if row['method'] == method]
        exploration = [row for row in rows if row['strategy'] == 'C']
        if len(exploration) != 4:
            raise ValueError(f'Expected four exploration cases for {method}')
        summary.append({
            'method': method, 'dialogues': len(rows),
            **{metric: mean(row[metric] for row in rows) for metric in METRICS},
            'exploration_cases': len(exploration),
            'exploration_decreased': sum(row['conviction_decreased'] for row in exploration),
        })

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'dialogue_scores.csv', list(result_rows[0]), result_rows)
    write_csv(output / 'summary.csv', list(summary[0]), summary)
    for row in summary:
        print(f"{row['method']}: {row['dialogues']} dialogues, "
              f"{row['exploration_decreased']}/{row['exploration_cases']} exploration cases decreased")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/01_simulator_validation')
    main(parser.parse_args().out)
