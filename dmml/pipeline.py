"""One train/test step shared by cross-validation, the external test, and the ablations."""
import os

import pandas as pd

from .evaluate.settings import predict_settings
from .methods import make_method
from .tune import tune
from .utils import ensure_dir, get_logger, load_json, save_json

log = get_logger()


def select_hp(name, cfg, train_df, device, hp_path, do_tune=True, radiomics=None):
    """Hyperparameters chosen by inner three-fold cross-validation (cached on disk)."""
    if os.path.exists(hp_path):
        return load_json(hp_path)
    hp = tune(name, cfg, train_df, device, radiomics) if do_tune else {}
    save_json(hp, hp_path)
    return hp


def fit_and_predict(name, cfg, train_df, test_df, bank, device, hp, with_combos=True, with_masks=True,
                    radiomics=None, train_risk=True):
    """Fit on train_df (five seeds) and predict test_df under all settings. Returns (long predictions, train risk)."""
    method = make_method(name, cfg, hp, device, radiomics).fit(train_df)
    pred = predict_settings(name, method, test_df, cfg, bank, with_combos, with_masks, attn=(name == "dmml"))
    tr = None
    if train_risk:
        p = method.predict(train_df)
        tr = pd.DataFrame({"patient_id": train_df["patient_id"].to_numpy(), "risk": p["risk"]})
    return pred, tr, method


def save_pred(df, path):
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False)
