"""Supervised repo scoring with Spark MLlib.

A gradient-boosted tree model (and a logistic regression for comparison) on the repo features of
`starsentry.features`. The label column is 0/1 and called `label`; where it comes from (StarScout's
campaign flag or the takedown check) is the caller's choice.

The feature table has tens of thousands of rows for one month, so MLlib is not needed for speed
here. It is used so that the same code trains on more months without a rewrite.
"""
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from . import features
from .spark import from_pandas


def frame(spark, pdf, label=None):
    """pandas -> Spark: repo_name, every feature, and the label if there is one."""
    keep = ["repo_name"] + features.ALL + ([label] if label else [])
    out = pdf[keep].rename(columns={label: "label"}) if label else pdf[keep]
    return from_pandas(spark, out).repartition(4).cache()


def linear_view(pdf):
    """The same table with log(1 + x) on the heavy-tailed columns, for the linear model."""
    out = pdf.copy()
    out[features.LOG] = np.log1p(out[features.LOG].clip(lower=0))
    return out


def gbt(cols, max_iter=100, max_depth=4, step=0.1, seed=7):
    return Pipeline(stages=[
        VectorAssembler(inputCols=list(cols), outputCol="x"),
        GBTClassifier(featuresCol="x", labelCol="label", maxIter=max_iter, maxDepth=max_depth,
                      stepSize=step, subsamplingRate=0.8, maxBins=64, seed=seed)])


def logistic(cols, reg=0.01):
    return Pipeline(stages=[
        VectorAssembler(inputCols=list(cols), outputCol="raw"),
        StandardScaler(inputCol="raw", outputCol="x", withMean=True, withStd=True),
        LogisticRegression(featuresCol="x", labelCol="label", regParam=reg, maxIter=200)])


def scores(fitted, sdf, name="score"):
    """P(label = 1) per repo, as pandas."""
    out = fitted.transform(sdf).select("repo_name", vector_to_array(F.col("probability"))[1].alias(name))
    return out.toPandas()


def importances(fitted, cols):
    """Feature importances of a fitted tree pipeline, largest first."""
    imp = fitted.stages[-1].featureImportances.toArray()
    return dict(sorted(((c, round(float(v), 4)) for c, v in zip(cols, imp)), key=lambda kv: -kv[1]))
