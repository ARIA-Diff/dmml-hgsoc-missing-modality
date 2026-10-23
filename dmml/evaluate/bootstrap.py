"""Bootstrap confidence intervals and paired comparisons.

TCGA-OV: whole tissue source sites are resampled (cluster bootstrap). MSK and PTRC: patients are resampled.
The same resamples are used for every method so that differences can be tested in a paired fashion.
"""
import numpy as np


def cluster_indices(groups, n_boot, seed):
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in uniq}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        out.append(np.concatenate([members[g] for g in pick]))
    return out


def patient_indices(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, n) for _ in range(n_boot)]


def boot_values(metric, idxs):
    return np.array([metric(ix) for ix in idxs], dtype=float)


def ci(values, alpha=0.05):
    v = values[np.isfinite(values)]
    return float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))


def point_and_ci(metric, n, idxs, alpha=0.05):
    est = metric(np.arange(n))
    lo, hi = ci(boot_values(metric, idxs), alpha)
    return est, lo, hi


def paired_difference(metric_a, metric_b, n, idxs, alpha=0.05):
    """Difference a - b with percentile CI and a two-sided bootstrap p value on the shared resamples."""
    d = boot_values(metric_a, idxs) - boot_values(metric_b, idxs)
    d = d[np.isfinite(d)]
    est = metric_a(np.arange(n)) - metric_b(np.arange(n))
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    lo, hi = ci(d, alpha)
    return float(est), lo, hi, float(min(p, 1.0))
