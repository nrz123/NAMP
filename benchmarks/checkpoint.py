"""跨数值库回放时逐项核对旧存档。只允许 C 的浮点权重有舍入差异。"""

import gzip
import json

import numpy as np

from namp.training import _digest


def compare_final(actual_path, archived_path, actual_hash, archived_hash):
    with gzip.open(actual_path) as stream:
        actual = json.load(stream)
    with gzip.open(archived_path) as stream:
        archived = json.load(stream)
    if _digest(actual) != actual_hash or _digest(archived) != archived_hash:
        raise AssertionError("final checkpoint does not match its own recorded digest")
    weights = actual.pop("weights")
    expected = archived.pop("weights")
    if actual != archived or weights.keys() != expected.keys():
        raise AssertionError(f"{archived_path} differs outside C weights")
    maximum = 0.0
    for name, value in weights.items():
        np.testing.assert_allclose(
            value, expected[name], rtol=0, atol=1e-12, equal_nan=False, err_msg=name
        )
        maximum = max(maximum, float(np.max(np.abs(np.subtract(value, expected[name])))))
    return maximum
