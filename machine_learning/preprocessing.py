import pickle
import os, json, pickle, numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

def get_keys_labels(data):
    keys = np.array(list(data.keys()))
    y = np.array([int(np.sum(v['sepsis_gold']) > 0) for v in data.values()], dtype=int)
    return keys, y

def subset_dict(data, keys_subset):
    return {k: data[k] for k in keys_subset}

def write_pickle(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=4)

def make_cv5_splits(
    data,
    dataset_name="umm-new",
    seed=17,
    val_strategy="nested",   # "nested" (recommended) or "single_fold_val" or "random_val"
    val_frac=0.2,             # only used when val_strategy == "random_val"
    fold_num=5
):
    """
    Creates data/dataset-<name>/preprocessed_cv5/fold_{i}/... with:
      - test.pickle (outer test fold)
      - train_full.pickle (all 4 non-test folds, used for final fit before testing)
      - inner validation options:
          * nested 4-folds: inner_fold_{j}/train.pickle & valid.pickle (for tuning)
          * single_fold_val: valid.pickle & train_3fold.pickle (train on 3, validate on 1)
          * random_val: valid.pickle & train_4fold_minus_val.pickle (stratified carve-out from all 4)
    """
    base = f"data/dataset-{dataset_name}/preprocessed_cv5"
    keys, y = get_keys_labels(data)
    n = len(keys)
    n_pos = int(y.sum())
    if n_pos < 5:
        raise ValueError(f"Not enough positive cases ({n_pos}) for 5 folds. Use k <= {n_pos} or upsample/merge folds.")

    outer = StratifiedKFold(n_splits=fold_num, shuffle=True, random_state=seed)
    fold_assign = {}  # key -> outer_fold id
    outer_test_indices = []

    # Build outer folds (store only test indices per fold)
    for fold_id, (_, test_idx) in enumerate(outer.split(np.zeros(n), y)):
        outer_test_indices.append(test_idx)
        for i in test_idx:
            fold_assign[str(keys[i])] = fold_id

    # Persist the outer fold assignment for reproducibility
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, "outer_fold_assignments.json"), "w") as f:
        json.dump(fold_assign, f, indent=2)

    # Create files per outer fold
    for fold_id, test_idx in enumerate(outer_test_indices):
        test_keys = keys[test_idx]
        trainval_mask = np.ones(n, dtype=bool)
        trainval_mask[test_idx] = False
        trainval_keys = keys[trainval_mask]
        trainval_y = y[trainval_mask]

        fold_dir = os.path.join(base, f"fold_{fold_id}")
        os.makedirs(fold_dir, exist_ok=True)

        # Outer test set
        write_pickle(os.path.join(fold_dir, "test.pickle"), subset_dict(data, test_keys))

        # All 4 folds combined (used to retrain AFTER tuning)
        write_pickle(os.path.join(fold_dir, "train_full.pickle"), subset_dict(data, trainval_keys))

        if val_strategy == "nested":
            # Inner 4-fold CV over trainval (train 3 / val 1), used for tuning/early stopping
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold_id)
            for j, (inner_train_idx, inner_val_idx) in enumerate(inner.split(np.zeros(len(trainval_keys)), trainval_y)):
                inner_dir = os.path.join(fold_dir, f"inner_fold_{j}")
                os.makedirs(inner_dir, exist_ok=True)
                tr_keys = trainval_keys[inner_train_idx]
                va_keys = trainval_keys[inner_val_idx]
                write_pickle(os.path.join(inner_dir, "train.pickle"), subset_dict(data, tr_keys))
                write_pickle(os.path.join(inner_dir, "valid.pickle"), subset_dict(data, va_keys))

        elif val_strategy == "single_fold_val":
            # Pick ONE of the remaining 4 folds as validation, train on the other 3
            inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed + fold_id)
            _, (tr_idx, va_idx) = next(enumerate(inner.split(np.zeros(len(trainval_keys)), trainval_y)))  # take the first split
            tr_keys = trainval_keys[tr_idx]
            va_keys = trainval_keys[va_idx]
            write_pickle(os.path.join(fold_dir, "train_3fold.pickle"), subset_dict(data, tr_keys))
            write_pickle(os.path.join(fold_dir, "valid.pickle"), subset_dict(data, va_keys))

        elif val_strategy == "random_val":
            # Stratified carve-out (e.g., 20%) from the 4 folds combined
            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed + fold_id)
            (tr_idx, va_idx), = sss.split(np.zeros(len(trainval_keys)), trainval_y)
            tr_keys = trainval_keys[tr_idx]
            va_keys = trainval_keys[va_idx]
            write_pickle(os.path.join(fold_dir, "train_4fold_minus_val.pickle"), subset_dict(data, tr_keys))
            write_pickle(os.path.join(fold_dir, "valid.pickle"), subset_dict(data, va_keys))
        else:
            raise ValueError("val_strategy must be one of {'nested','single_fold_val','random_val'}")


def make_train_val_test_split(
    data,
    dataset_name="umm",
    seed=17,
    train_frac=0.7,
    val_frac=0.1,
    test_frac=0.2,
):

    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6
    base = f"data/dataset-{dataset_name}/preprocessed_cv5"
    os.makedirs(base, exist_ok=True)
    keys, y = get_keys_labels(data)

    # 1. split test
    sss_test = StratifiedShuffleSplit(
        n_splits=1,
        test_size=test_frac,
        random_state=seed,
    )

    trainval_idx, test_idx = next(sss_test.split(np.zeros(len(keys)), y))
    trainval_keys = keys[trainval_idx]
    test_keys = keys[test_idx]
    trainval_y = y[trainval_idx]

    # 2. split val from trainval
    val_ratio_in_trainval = val_frac / (train_frac + val_frac)
    sss_val = StratifiedShuffleSplit(
        n_splits=1,
        test_size=val_ratio_in_trainval,
        random_state=seed + 1,
    )

    train_idx_rel, val_idx_rel = next(
        sss_val.split(np.zeros(len(trainval_keys)), trainval_y)
    )

    train_keys = trainval_keys[train_idx_rel]
    val_keys = trainval_keys[val_idx_rel]

    write_pickle(os.path.join(base, "train_3fold.pickle"), subset_dict(data, train_keys))
    write_pickle(os.path.join(base, "valid.pickle"), subset_dict(data, val_keys))
    write_pickle(os.path.join(base, "test.pickle"), subset_dict(data, test_keys))

    split_info = {
        "seed": seed,
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "n_total": len(keys),
        "n_train": len(train_keys),
        "n_valid": len(val_keys),
        "n_test": len(test_keys),
        "pos_train": int(sum(get_keys_labels(subset_dict(data, train_keys))[1])),
        "pos_valid": int(sum(get_keys_labels(subset_dict(data, val_keys))[1])),
        "pos_test": int(sum(get_keys_labels(subset_dict(data, test_keys))[1])),
        "train_keys": [str(k) for k in train_keys],
        "valid_keys": [str(k) for k in val_keys],
        "test_keys": [str(k) for k in test_keys],
    }

    with open(os.path.join(base, "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)
    print(json.dumps(split_info, indent=2))
    return train_keys, val_keys, test_keys
