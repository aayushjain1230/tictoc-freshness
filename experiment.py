"""Compare a global expiry rule with two cutoffs learned from tool descriptions."""
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

HASH = {
    'train': '575b67c084ea274eef6fd964945e628f1d6f1e843c12b16e21cf7f26deea8041',
    'test': '378f548f6be65224caa80deec3b0ea9b84b7284f664666002c52e0d9f5bfe82f',
}
GRID = (1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 14400,
        43200, 86400, 172800, 604800, 2592000)
FAST = re.compile(r'\b(live|real time|current|latest|available|availability|'
                  r'prices?|status|odds|eta|dispatch|slots?|power|voltage|'
                  r'weather|forecast|rates?|stock|appointments?)\b')
OUT = Path('results')


def load(split):
    path = Path('data') / f'{split}.json'
    path.parent.mkdir(exist_ok=True)
    url = ('https://raw.githubusercontent.com/chengez/TicToc/main/'
           f'merged_fully_labeled_data_{split}.json')
    raw = path.read_bytes() if path.exists() else urlopen(url, timeout=90).read()
    if hashlib.sha256(raw).hexdigest() != HASH[split]:
        raise ValueError(f'Unexpected data version for {split}. Check the source file.')
    if not path.exists():
        path.write_bytes(raw)
    return json.loads(raw)


def label(row):
    score = float(row['pref_score'])
    if 'direct' in row['preference'] and score <= .5:
        return 0
    if 'tool' in row['preference'] and score >= 2.5:
        return 1
    return None


def features(history, tools):
    last = next(m for m in reversed(history[:-1]) if m['role'] == 'tool')
    tool = next(f['function'] for f in tools if f['function']['name'] == last['name'])
    text = re.sub('[^a-z]+', ' ', (tool['name'] + ' ' + tool['description']).lower())
    age = (datetime.fromisoformat(history[-1]['time']) -
           datetime.fromisoformat(last['time'])).total_seconds()
    if age < 0:
        raise ValueError('Negative age')
    return age, bool(FAST.search(text))


def prepare(raw):
    rows = []
    for r in raw:
        y = label(r)
        if y is not None:
            age, fast = features(r['history'], r['function'])
            rows.append((r['__file__'], age, fast, y))
    return rows


def fit(rows):
    # Integer arithmetic makes exact ties deterministic.
    positives = sum(r[3] for r in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise ValueError('Both classes required')

    def objective(t):
        tp = sum(age >= t and y == 1 for _, age, _, y in rows)
        tn = sum(age < t and y == 0 for _, age, _, y in rows)
        return tp * negatives + tn * positives

    scores = {t: objective(t) for t in GRID}
    return [t for t in GRID if scores[t] == max(scores.values())]


def evaluate(train, test):
    if {r[0] for r in train} & {r[0] for r in test}:
        raise ValueError('Overlapping scenarios')
    ties = fit(train)
    cuts = [fit([r for r in train if r[2] == flag])[0] for flag in (False, True)]
    predictions = [(s, y, int(age >= ties[0]), int(age >= cuts[fast]))
                   for s, age, fast, y in test]
    return predictions, dict(global_ties=ties, other=cuts[0], fast=cuts[1])


def counts(rows, col):
    # TP, TN, FP, FN
    return [sum(r[1] == y and r[col] == p for r in rows)
            for y, p in ((1, 1), (0, 0), (0, 1), (1, 0))]


def nar(c):
    tp, tn, fp, fn = c
    return .5 * (tp / (tp + fn) + tn / (tn + fp))


def report(rows):
    result = {}
    for i, name in enumerate(('fixed', 'adaptive'), 2):
        c = counts(rows, i)
        result[name] = dict(TP_TN_FP_FN=c, NAR=nar(c), accuracy=sum(c[:2])/len(rows))
    result['corrected'] = sum(y != a and y == b for _, y, a, b in rows)
    result['introduced'] = sum(y == a and y != b for _, y, a, b in rows)
    return result


def bootstrap(groups):
    rng = random.Random(42)
    blocks = [counts(g, 2) + counts(g, 3) for g in groups]
    draws = []
    for _ in range(5000):
        total = list(map(sum, zip(*rng.choices(blocks, k=len(blocks)))))
        draws.append(100 * (nar(total[4:]) - nar(total[:4])))
    draws.sort()
    return [draws[125], draws[4874]]


def main():
    train = prepare(load('train'))
    cv = []
    for scenario in sorted({r[0] for r in train}):
        rest = [r for r in train if r[0] != scenario]
        held = [r for r in train if r[0] == scenario]
        cv.extend(evaluate(rest, held)[0])
    test = prepare(load('test'))
    preds, cuts = evaluate(train, test)
    groups = defaultdict(list)
    for row in preds:
        groups[row[0]].append(row)
    result = dict(cutoffs_seconds=cuts, train_leave_one_scenario_out=report(cv),
                  test=report(preds), paired_delta_pp_95=bootstrap(groups.values()),
                  tied_fixed_test_NAR={t: nar(counts([(s, y, int(a >= t))
                      for s, a, _, y in test], 2)) for t in cuts['global_ties']})
    OUT.mkdir(exist_ok=True)
    with (OUT / 'scenarios.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['scenario', 'n', 'fixed_FP', 'fixed_FN', 'adaptive_FP', 'adaptive_FN'])
        for s, g in sorted(groups.items()):
            writer.writerow([s, len(g), *counts(g, 2)[2:], *counts(g, 3)[2:]])
    output = json.dumps(result, indent=2)
    (OUT / 'metrics.json').write_text(output + '\n')
    print(output)


if __name__ == '__main__':
    main()
