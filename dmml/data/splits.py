"""Site-grouped cross-validation. All slides, CT, and labels of a site are in the same fold."""
import numpy as np
from sklearn.model_selection import GroupKFold


def site_folds(df, n_folds, groups_col="site"):
    """Return a list of (train_idx, test_idx) over positional indices of df (GroupKFold balances fold sizes)."""
    groups = df[groups_col].to_numpy()
    gkf = GroupKFold(n_splits=n_folds)
    return list(gkf.split(np.zeros(len(df)), groups=groups))


def assign_fold_column(df, n_folds):
    fold = np.full(len(df), -1, dtype=int)
    for k, (_, te) in enumerate(site_folds(df, n_folds)):
        fold[te] = k
    out = df.copy()
    out["fold"] = fold
    return out


def inner_folds(train_df, n_folds):
    """Site-grouped inner folds over the training sites of one outer fold."""
    return site_folds(train_df.reset_index(drop=True), n_folds)
