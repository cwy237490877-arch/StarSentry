import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from starsentry import features, model, spark as sp  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    s = sp.session(app="test-model", cores=2, memory="2g", shuffle=4)
    yield s
    s.stop()


def toy(n=600, seed=0):
    """Random features; the label depends on two of them only."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.random((n, len(features.ALL))), columns=features.ALL)
    df["n_stars"] = rng.integers(50, 5000, n).astype(float)
    df["repo_name"] = [f"o/r{i}" for i in range(n)]
    df["y"] = ((df.p_lockstep > 0.6) | (df.p_low_activity > 0.8)).astype("int64")
    return df


def test_models_learn_the_planted_rule(spark):
    df = toy()
    train, test = df.iloc[:400], df.iloc[400:]
    s_test = model.frame(spark, test)
    tree = model.gbt(features.ALL, max_iter=20, max_depth=3).fit(model.frame(spark, train, label="y"))
    got = model.scores(tree, s_test).merge(test[["repo_name", "y"]], on="repo_name")
    assert len(got) == len(test) and got.score.between(0, 1).all()
    assert roc_auc_score(got.y, got.score) > 0.97
    assert set(list(model.importances(tree, features.ALL))[:2]) == {"p_lockstep", "p_low_activity"}

    lin = model.logistic(features.ALL).fit(model.frame(spark, model.linear_view(train), label="y"))
    got = model.scores(lin, model.frame(spark, model.linear_view(test)), "p").merge(test[["repo_name", "y"]], on="repo_name")
    assert roc_auc_score(got.y, got.p) > 0.85


def test_linear_view_only_touches_the_heavy_tailed_columns():
    df = toy(20)
    out = model.linear_view(df)
    assert np.allclose(out.n_stars, np.log1p(df.n_stars))
    assert out.p_lockstep.equals(df.p_lockstep)
    assert df.n_stars.min() >= 50  # the input frame is left alone
