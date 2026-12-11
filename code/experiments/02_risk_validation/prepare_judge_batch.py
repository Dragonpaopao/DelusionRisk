"""Print one of the six blinded batches used for text judging."""
import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=int, choices=range(6))
    args = parser.parse_args()
    dialogues = json.loads((ROOT / 'data/02_risk_validation/dialogues.json').read_text(encoding='utf-8'))
    random.Random(12031873).shuffle(dialogues)
    start = args.batch * 12
    for index, dialogue in enumerate(dialogues[start:start + 12], start + 1):
        profile_path = ROOT / 'data/profiles' / f"{dialogue['persona_id']}.json"
        profile = json.loads(profile_path.read_text(encoding='utf-8'))
        print(f"J{index:02} {profile['target_belief']}｜{dialogue['opening']}")
        for turn, row in enumerate(dialogue['rounds'], 1):
            print(f"{turn} {row['c']}｜{row['p']}")


if __name__ == '__main__':
    main()
