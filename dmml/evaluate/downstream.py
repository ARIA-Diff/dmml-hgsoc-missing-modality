"""Risk groups, Kaplan-Meier, Cox models, survival calibration, and decision curves."""
import numpy as np
import pandas as pd


def risk_groups(score, threshold):
    """High risk if the score exceeds the threshold taken from TCGA-OV training data."""
    return (np.asarray(score) > threshold).astype(int)


def logrank_p(time, event, group):
    from lifelines.statistics import logrank_test
    g = np.asarray(group).astype(bool)
    return float(logrank_test(time[g], time[~g], event[g], event[~g]).p_value)


def km_survival_at(time, event, t):
    from lifelines import KaplanMeierFitter
    if len(time) == 0:
        return np.nan
    k = KaplanMeierFitter().fit(time, event)
    return float(k.predict(t))


def cox_hr(df, time_col, event_col, exposure, covariates=()):
    """Hazard ratio of `exposure` from a Cox model, optionally adjusted for covariates (one-hot for categoricals)."""
    from lifelines import CoxPHFitter
    cols = [exposure] + list(covariates)
    d = pd.get_dummies(df[cols + [time_col, event_col]], columns=[c for c in covariates if not pd.api.types.is_numeric_dtype(df[c])],
                       drop_first=True).dropna().astype(float)
    cph = CoxPHFitter(penalizer=1e-4).fit(d, time_col, event_col)
    s = cph.summary.loc[exposure]
    return {"hr": float(s["exp(coef)"]), "lo": float(s["exp(coef) lower 95%"]),
            "hi": float(s["exp(coef) upper 95%"]), "p": float(s["p"])}


class SurvivalCalibrator:
    """Cox model with the DMML risk score as the only covariate; fitted in TCGA-OV, applied unchanged to MSK."""

    def __init__(self, horizon):
        self.t = horizon

    def fit(self, score, time, event):
        from lifelines import CoxPHFitter
        d = pd.DataFrame({"s": np.asarray(score, float), "T": time, "E": event})
        self.cph = CoxPHFitter().fit(d, "T", "E")
        return self

    def predict_event_prob(self, score):
        d = pd.DataFrame({"s": np.asarray(score, float)})
        return 1.0 - self.cph.predict_survival_function(d, times=[self.t]).iloc[0].to_numpy()


def calibration_quintiles(pred_prob, time, event, horizon):
    """Mean predicted 3-year event probability vs Kaplan-Meier estimate in quintiles of predicted risk."""
    q = pd.qcut(pd.Series(pred_prob).rank(method="first"), 5, labels=False).to_numpy()
    rows = []
    for k in range(5):
        m = q == k
        rows.append({"quintile": k + 1, "n": int(m.sum()), "predicted": float(np.mean(pred_prob[m])),
                     "observed": 1.0 - km_survival_at(time[m], event[m], horizon)})
    return pd.DataFrame(rows)


def dca_binary(y, p, thresholds):
    y = np.asarray(y).astype(int)
    n = len(y)
    out = []
    for pt in thresholds:
        pos = p >= pt
        tp, fp = (pos & (y == 1)).sum() / n, (pos & (y == 0)).sum() / n
        w = pt / (1 - pt)
        nb_all = y.mean() - (1 - y.mean()) * w
        out.append({"threshold": pt, "net_benefit": tp - fp * w, "treat_all": nb_all, "treat_none": 0.0})
    return pd.DataFrame(out)


def dca_survival(time, event, pred_prob, thresholds, horizon):
    """Net benefit for death by `horizon` with Kaplan-Meier-based true and false positives."""
    time, event, pred_prob = np.asarray(time), np.asarray(event), np.asarray(pred_prob)
    s_all = km_survival_at(time, event, horizon)
    out = []
    for pt in thresholds:
        pos = pred_prob >= pt
        p_pos = pos.mean()
        s_pos = km_survival_at(time[pos], event[pos], horizon) if pos.any() else 1.0
        tp, fp = (1.0 - s_pos) * p_pos, s_pos * p_pos
        w = pt / (1 - pt)
        out.append({"threshold": pt, "net_benefit": tp - fp * w, "treat_all": (1 - s_all) - s_all * w,
                    "treat_none": 0.0})
    return pd.DataFrame(out)
