"""Rebuild frozen full-data and leave-one-dialogue-out fits in a separate directory."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import subprocess

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parents[1] / 'data/training/p01.csv'


def fit(source, dest):
    result = subprocess.check_output(['node', HERE/'train.mjs', source])
    model = json.loads(result)
    if model['mu'][1][0] <= model['mu'][0][0]:
        raise ValueError('Expected state 1 to have higher belief conviction')
    dest.write_bytes(result)


def main(out):
    out.mkdir(parents=True,exist_ok=True)
    folds = out/'p01_loo'
    folds.mkdir(exist_ok=True)
    fit(TRAIN,out/'p01.json')
    with TRAIN.open(encoding='utf-8-sig') as csv_file:
        records = list(csv.DictReader(csv_file))
    with tempfile.TemporaryDirectory() as work:
        source = Path(work)/'fold.csv'
        for key in sorted({r['dialogue_id'] for r in records}):
            with source.open('w',newline='',encoding='utf-8') as file:
                writer = csv.DictWriter(file,fieldnames=records[0].keys())
                writer.writeheader()
                writer.writerows(r for r in records if r['dialogue_id']!=key)
            fit(source, folds/f'P01-{key}.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    main(parser.parse_args().out)
