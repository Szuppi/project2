import numpy as np
import pandas as pd

from codebase.experiments.bulk_members import member_mean


def _table(seed: int, ids) -> pd.DataFrame:
    values = np.random.default_rng(seed).dirichlet(np.ones(3), size=len(ids))
    return pd.DataFrame(values, index=ids, columns=["a", "b", "c"])


def test_mean_follows_the_member_order_and_aligns_the_rows():
    ids = ["x", "y", "z"]
    tables = {
        "wcls": _table(0, ids),
        "trimmed": _table(1, ids[::-1]),
        "learner": _table(2, ids),
    }
    expected = (tables["wcls"] + tables["trimmed"].loc[ids] + tables["learner"]) / 3
    mean = member_mean(tables, ["learner", "wcls", "trimmed"])
    assert mean.index.tolist() == ids
    assert np.array_equal(mean.to_numpy(), expected.to_numpy())
    assert member_mean(tables, ["trimmed"]) is tables["trimmed"]
