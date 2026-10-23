"""Discrimination, calibration, and test statistics (Methods: Statistical analysis)."""
import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve


def harrell_c(time, event, risk):
    """Harrell's C-index; a higher risk score should mean earlier death."""
    from lifelines.utils import concordance_index
    ok = np.isfinite(risk) & np.isfinite(time)
    if ok.sum() < 3 or np.asarray(event)[ok].sum() == 0:
        return np.nan
    return float(concordance_index(np.asarray(time)[ok], -np.asarray(risk)[ok], np.asarray(event)[ok]))


def uno_c(time_tr, event_tr, time, event, risk, tau=None):
    from sksurv.metrics import concordance_index_ipcw
    y_tr = _surv_array(time_tr, event_tr)
    y = _surv_array(time, event)
    return float(concordance_index_ipcw(y_tr, y, np.asarray(risk), tau=tau)[0])


def _surv_array(time, event):
    return np.array(list(zip(np.asarray(event).astype(bool), np.asarray(time, dtype=float))),
                    dtype=[("event", bool), ("time", float)])


def td_auc(time_tr, event_tr, time, event, risk, months):
    """Cumulative/dynamic time-dependent AUC at the given horizons (months)."""
    from sksurv.metrics import cumulative_dynamic_auc
    y_tr, y = _surv_array(time_tr, event_tr), _surv_array(time, event)
    hi = np.max(time[event > 0]) if (event > 0).any() else np.max(time)
    ts = [t for t in months if t < hi]
    auc, mean = cumulative_dynamic_auc(y_tr, y, np.asarray(risk), np.asarray(ts))
    return dict(zip(ts, auc.tolist())), float(mean)


def auc(y, score):
    y = np.asarray(y)
    ok = np.isfinite(score)
    if len(np.unique(y[ok])) < 2:
        return np.nan
    return float(roc_auc_score(y[ok], np.asarray(score)[ok]))


def _delong_structural(y, s):
    pos, neg = s[y == 1], s[y == 0]
    m, n = len(pos), len(neg)
    def psi(a, b):
        return (a[:, None] > b[None, :]) + 0.5 * (a[:, None] == b[None, :])
    P = psi(pos, neg)
    v10 = P.mean(1)       # per positive
    v01 = P.mean(0)       # per negative
    return P.mean(), v10, v01, m, n


def delong_test(y, s1, s2):
    """DeLong's test for two correlated AUCs on the same patients. Returns (auc1, auc2, p)."""
    y = np.asarray(y).astype(int)
    s1, s2 = np.asarray(s1, float), np.asarray(s2, float)
    a1, v10_1, v01_1, m, n = _delong_structural(y, s1)
    a2, v10_2, v01_2, _, _ = _delong_structural(y, s2)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    S = s10 / m + s01 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return a1, a2, np.nan
    z = (a1 - a2) / np.sqrt(var)
    return float(a1), float(a2), float(2 * stats.norm.sf(abs(z)))


def youden_threshold(y, score):
    fpr, tpr, thr = roc_curve(y, score)
    return float(thr[np.argmax(tpr - fpr)])


def sens_spec(y, score, thr):
    y = np.asarray(y).astype(int)
    pred = np.asarray(score) >= thr
    tp, fn = (pred & (y == 1)).sum(), (~pred & (y == 1)).sum()
    tn, fp = (~pred & (y == 0)).sum(), (pred & (y == 0)).sum()
    return float(tp / max(tp + fn, 1)), float(tn / max(tn + fp, 1))


def calibration_slope_intercept(y, logit):
    """Logistic regression of the outcome on the logit of the recalibrated probability: slope and intercept."""
    import statsmodels.api as sm
    X = sm.add_constant(np.asarray(logit, float).reshape(-1, 1))
    fit = sm.Logit(np.asarray(y).astype(int), X).fit(disp=0)
    return float(fit.params[1]), float(fit.params[0])
