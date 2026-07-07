"""
Melatih 2 model PySpark MLlib untuk memprediksi viewer_count_t60:

  1. Linear Regression  -> memakai seluruh fitur (game, language, tags, growth rate/ratio)
  2. Isotonic Regression -> memakai satu fitur paling informatif (growth_rate_per_min),
                            menangkap hubungan monoton growth awal -> viewer count akhir

Kedua model dievaluasi dengan RMSE, MAE, R2 pada test set, lalu disimpan.
Prediksi >= VIEWER_THRESHOLD pada viewer_count_t60 diinterpretasikan sebagai
"will_pass_threshold = True".

Jalankan dengan:
    spark-submit training/train_model.py
"""

import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression, IsotonicRegression
from pyspark.ml.evaluation import RegressionEvaluator

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    TRAINING_DATASET_PATH, LR_MODEL_PATH, ISO_MODEL_PATH,
    INDEXERS_MODEL_PATH, VIEWER_THRESHOLD,
)


def build_preprocessing_pipeline():
    game_indexer = StringIndexer(inputCol="game_name", outputCol="game_idx", handleInvalid="keep")
    lang_indexer = StringIndexer(inputCol="language", outputCol="lang_idx", handleInvalid="keep")
    encoder = OneHotEncoder(
        inputCols=["game_idx", "lang_idx"],
        outputCols=["game_ohe", "lang_ohe"],
    )
    assembler = VectorAssembler(
        inputCols=[
            "game_ohe", "lang_ohe",
            "num_tags", "has_popular_tag",
            "viewer_count_t0", "viewer_count_t10",
            "growth_rate_per_min", "growth_ratio",
        ],
        outputCol="features",
        handleInvalid="skip",
    )
    return Pipeline(stages=[game_indexer, lang_indexer, encoder, assembler])


def evaluate(predictions, label_col, prediction_col, model_name):
    metrics = {}
    for metric in ["rmse", "mae", "r2"]:
        evaluator = RegressionEvaluator(
            labelCol=label_col, predictionCol=prediction_col, metricName=metric
        )
        metrics[metric] = evaluator.evaluate(predictions)
    print(f"[train] {model_name} -> RMSE={metrics['rmse']:.2f}  "
          f"MAE={metrics['mae']:.2f}  R2={metrics['r2']:.4f}")
    return metrics


def main():
    spark = SparkSession.builder.appName("TwitchModelTraining").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    df = spark.read.parquet(TRAINING_DATASET_PATH)
    df = df.withColumn("viewer_count_t60", F.col("viewer_count_t60").cast("double"))
    df = df.withColumn("growth_rate_per_min", F.col("growth_rate_per_min").cast("double"))

    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    train_df.cache()
    print(f"[train] train={train_df.count()}  test={test_df.count()}")

    # ---------- 1) Linear Regression (full features) ----------
    preprocess = build_preprocessing_pipeline()
    preprocess_model = preprocess.fit(train_df)

    train_prepared = preprocess_model.transform(train_df)
    test_prepared = preprocess_model.transform(test_df)

    lr = LinearRegression(featuresCol="features", labelCol="viewer_count_t60", maxIter=50, regParam=0.1)
    lr_model = lr.fit(train_prepared)

    lr_predictions = lr_model.transform(test_prepared)
    evaluate(lr_predictions, "viewer_count_t60", "prediction", "Linear Regression")

    # ---------- 2) Isotonic Regression (single feature: growth_rate_per_min) ----------
    iso = IsotonicRegression(
        featuresCol="growth_rate_per_min", labelCol="viewer_count_t60", isotonic=True
    )
    iso_model = iso.fit(train_df)

    iso_predictions = iso_model.transform(test_df)
    evaluate(iso_predictions, "viewer_count_t60", "prediction", "Isotonic Regression")

    # ---------- contoh keputusan threshold dari Linear Regression ----------
    lr_predictions = lr_predictions.withColumn(
        "will_pass_threshold", F.col("prediction") >= F.lit(float(VIEWER_THRESHOLD))
    )
    print(f"[train] contoh prediksi vs threshold ({VIEWER_THRESHOLD} viewers):")
    lr_predictions.select(
        "stream_id", "viewer_count_t60", "prediction", "will_pass_threshold"
    ).show(10, truncate=False)

    # ---------- simpan model ----------
    os.makedirs(os.path.dirname(LR_MODEL_PATH), exist_ok=True)
    preprocess_model.write().overwrite().save(INDEXERS_MODEL_PATH)
    lr_model.write().overwrite().save(LR_MODEL_PATH)
    iso_model.write().overwrite().save(ISO_MODEL_PATH)
    print(f"[train] model disimpan di {LR_MODEL_PATH} dan {ISO_MODEL_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()
