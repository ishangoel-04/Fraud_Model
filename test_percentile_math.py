"""Sanity check for percentile_confusion math."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))

import numpy as np
from train_eval import percentile_confusion

y = np.zeros(100, dtype=int); y[:10] = 1
rng = np.random.default_rng(0); rng.shuffle(y)
# Perfect ranker: high scores on fraud
score = np.where(y == 1, 0.9, 0.1) + rng.normal(0, 0.01, 100)

print(f"Ground truth: 10 fraud out of 100 loans")
for p in (1, 5, 10, 20):
    r = percentile_confusion(y, score, p)
    print(f"top={p:3d}% k={r['n_predicted_pos']:3d}  TP={r['TP']:2d} FP={r['FP']:2d} "
          f"FN={r['FN']:2d} TN={r['TN']:2d}  "
          f"prec={r['precision']:.3f}  rec={r['recall']:.3f}  FPR={r['FPR']:.3f}")

r10 = percentile_confusion(y, score, 10)
assert r10['TP'] + r10['FP'] == r10['n_predicted_pos'], "TP+FP should equal predicted pos"
assert r10['TP'] + r10['FN'] == 10, "TP+FN should equal total true pos"
assert r10['TP'] + r10['FP'] + r10['TN'] + r10['FN'] == 100, "confusion should sum to n"
print("\nInvariants OK.")

# Random ranker should NOT get 100% precision at top 1%
score_bad = rng.normal(0, 1, 100)
r1 = percentile_confusion(y, score_bad, 1)
print(f"\nRandom ranker top 1%: prec={r1['precision']:.3f}  (should be near 0.10 = base rate)")
