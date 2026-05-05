"""
fuzzy_match.py - Cluster near-duplicate strings.

Strategy:
  1. Normalise each raw value (lowercase, strip punctuation and extra whitespace).
  2. Greedy union-find: for each unique normalised value, find an existing
     cluster whose representative has similarity >= threshold; else start a
     new cluster with this value as its representative.
  3. Representative = the most-frequent raw form in the cluster (human-readable).

We use difflib.SequenceMatcher (stdlib) — no external dependency. For <1k unique
values per column this is fast enough. If rapidfuzz is installed, we use it.
"""
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

try:
    from rapidfuzz.fuzz import ratio as _rf_ratio
    def _sim(a, b):
        return _rf_ratio(a, b) / 100.0
except ImportError:
    def _sim(a, b):
        return SequenceMatcher(None, a, b).ratio()


def normalise(s):
    if s is None:
        return ''
    s = str(s)
    # strip accents
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode('ascii')
    s = s.lower().strip()
    s = re.sub(r'[^a-z0-9]+', ' ', s)  # collapse non-alnum to single space
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def build_fuzzy_map(series, threshold=0.95):
    """
    Given a pandas Series of strings, return a dict raw_value -> canonical_value.
    Clusters strings whose normalised forms have similarity >= threshold.

    The canonical form is chosen as the most frequent raw form within the cluster
    (ties broken by first-seen). This preserves readability.
    """
    raw_counts = Counter(str(v) if v is not None else '' for v in series.dropna())
    # Work on unique normalised values, keep back-pointer to raw forms.
    norm_to_raws = {}
    for raw, cnt in raw_counts.items():
        norm_to_raws.setdefault(normalise(raw), []).append((raw, cnt))

    # Greedy cluster representatives: iterate normalised values from most
    # common to least common. This stabilises the choice of representative.
    norms_sorted = sorted(
        norm_to_raws.keys(),
        key=lambda n: -sum(c for _, c in norm_to_raws[n]),
    )

    # Each cluster is a list of member normalised-forms. reps[i] is the seed.
    reps = []                 # list[str] -- representative normalised form per cluster
    cluster_of_norm = {}      # normalised -> cluster index

    for n in norms_sorted:
        if n == '':
            cluster_of_norm[n] = -1  # handled separately
            continue
        best_i, best_s = None, 0.0
        # Compare against each existing rep; pick best above threshold.
        for i, rep in enumerate(reps):
            s = _sim(n, rep)
            if s >= threshold and s > best_s:
                best_s, best_i = s, i
        if best_i is None:
            cluster_of_norm[n] = len(reps)
            reps.append(n)
        else:
            cluster_of_norm[n] = best_i

    # Canonical form per cluster = most frequent raw string among members.
    cluster_canon = {}
    for n, ci in cluster_of_norm.items():
        if ci == -1:
            continue
        for raw, cnt in norm_to_raws[n]:
            cluster_canon.setdefault(ci, Counter())[raw] += cnt

    canon_of_cluster = {ci: c.most_common(1)[0][0] for ci, c in cluster_canon.items()}

    # Build raw -> canonical map
    raw_to_canon = {}
    for n, ci in cluster_of_norm.items():
        if ci == -1:
            for raw, _ in norm_to_raws.get(n, []):
                raw_to_canon[raw] = raw  # leave empties alone
            continue
        for raw, _ in norm_to_raws[n]:
            raw_to_canon[raw] = canon_of_cluster[ci]

    return raw_to_canon


def apply_fuzzy_maps(df, cols, threshold=0.95):
    """
    Fit fuzzy maps on df[cols] and return (new_df, maps_by_col, stats_by_col).
    Cleaned values overwrite the original columns.
    """
    df = df.copy()
    maps = {}
    stats = {}
    for col in cols:
        if col not in df.columns:
            continue
        raw_uniq = df[col].dropna().astype(str).nunique()
        m = build_fuzzy_map(df[col], threshold=threshold)
        df[col] = df[col].map(lambda v: m.get(str(v) if v is not None else '', v))
        canon_uniq = df[col].dropna().astype(str).nunique()
        maps[col] = m
        stats[col] = {
            'raw_unique': raw_uniq,
            'canonical_unique': canon_uniq,
            'reduction_pct': round(100 * (1 - canon_uniq / max(raw_uniq, 1)), 2),
        }
    return df, maps, stats
