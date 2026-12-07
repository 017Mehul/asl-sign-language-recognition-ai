"""Create train/validation/test splits that never share a signer."""
import numpy as np
from sklearn.model_selection import GroupShuffleSplit

def signer_disjoint_split(labels, signers, *, test_size=0.2, seed=42):
    """Return sample indices; raise instead of silently falling back to a leaky split."""
    labels, signers = np.asarray(labels), np.asarray(signers)
    if labels.ndim != 1 or signers.shape != labels.shape or not 0 < test_size < 0.8:
        raise ValueError("Invalid grouped split labels, signer IDs, or test size.")
    if len(set(signers)) < 3:
        raise ValueError("Need at least three distinct signers for train, validation and test.")
    expected = set(labels)
    outer = GroupShuffleSplit(n_splits=32, test_size=test_size, random_state=seed)
    for train_val, test in outer.split(labels, groups=signers):
        if set(labels[test]) != expected or len(set(signers[train_val])) < 2:
            continue
        inner = GroupShuffleSplit(n_splits=16, test_size=0.2, random_state=seed)
        for local_train, local_val in inner.split(labels[train_val], groups=signers[train_val]):
            train, val = train_val[local_train], train_val[local_val]
            if set(labels[train]) == expected and set(labels[val]) == expected:
                return train, val, test
    raise ValueError("No signer-disjoint split with every selected class in all three partitions. "
                     "Collect more independent signers per class or adjust the test size.")
