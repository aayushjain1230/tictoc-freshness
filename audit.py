"""Post-hoc check of age coverage before and after label filtering."""
import json
from experiment import HASH, OUT, features, label, load


def coverage(ages):
    return dict(n=len(ages), below_600_max=max(a for a in ages if a < 600),
                at_least_600_min=min(a for a in ages if a >= 600),
                between_600_inclusive_and_3600_exclusive=sum(600 <= a < 3600 for a in ages))


def main():
    results = {}
    for split in HASH:
        raw = load(split)
        ages = [features(r['history'], r['function'])[0] for r in raw]
        retained = [a for a, r in zip(ages, raw) if label(r) is not None]
        results[split] = dict(raw=coverage(ages), retained=coverage(retained))
    OUT.mkdir(exist_ok=True)
    (OUT / 'coverage.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
