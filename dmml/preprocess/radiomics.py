"""Radiomics CT branch used in the ablation: PyRadiomics features of the abdomino-pelvic region and an XGBoost Cox
model; the risk score is projected to one token in DMML (ct_branch = radiomics)."""
import numpy as np
import pandas as pd

from ..data.splits import inner_folds


def extract_features(image_path, mask_path):
    from radiomics import featureextractor
    ex = featureextractor.RadiomicsFeatureExtractor()
    ex.settings["binWidth"] = 25
    res = ex.execute(image_path, mask_path)
    return {k: float(v) for k, v in res.items() if not k.startswith("diagnostics")}


def _fit(X, time, event, seed):
    import xgboost as xgb
    y = np.where(event > 0, time, -time)                      # survival:cox uses negative times for censoring
    d = xgb.DMatrix(X, label=y)
    params = {"objective": "survival:cox", "eta": 0.05, "max_depth": 2, "subsample": 0.8,
              "colsample_bytree": 0.5, "seed": seed}
    return xgb.train(params, d, num_boost_round=200)


def _predict(booster, X):
    import xgboost as xgb
    return booster.predict(xgb.DMatrix(X), output_margin=True)


def radiomics_scalar(feats, train_df, test_df, n_inner, seed=0):
    """Risk score per patient: out-of-fold for training patients (site-grouped inner folds, so the CT token seen in
    training is not fitted on the same patient), and from the model fitted on all training patients for test patients.

    feats: DataFrame indexed by patient_id. Returns a Series indexed by patient_id."""
    tr = train_df[train_df["os_valid"] & train_df["patient_id"].isin(feats.index)].reset_index(drop=True)
    X = feats.loc[tr["patient_id"]].to_numpy(dtype=float)
    mu, sd = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-8
    z = lambda a: np.nan_to_num((a - mu) / sd)
    oof = pd.Series(np.nan, index=tr["patient_id"])
    for a, b in inner_folds(tr, n_inner):
        bst = _fit(z(X[a]), tr.loc[a, "os_months"].to_numpy(), tr.loc[a, "os_event"].to_numpy(), seed)
        oof.iloc[b] = _predict(bst, z(X[b]))
    full = _fit(z(X), tr["os_months"].to_numpy(), tr["os_event"].to_numpy(), seed)
    te = test_df[test_df["patient_id"].isin(feats.index)]
    pred = pd.Series(_predict(full, z(feats.loc[te["patient_id"]].to_numpy(dtype=float))), index=te["patient_id"])
    return pd.concat([oof, pred[~pred.index.isin(oof.index)]])
