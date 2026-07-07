"""
ETL + training PySpark ASLI (Spark MLlib, bukan scikit-learn), dijalankan
berkala oleh GitHub Actions (.github/workflows/train_spark.yml) yang sudah
menyediakan Java lewat actions/setup-java.

Sumber data: data/streams_log.csv (ditulis oleh streamlit_deploy/scraper_gha.py,
scraper single-shot yang GitHub-Actions-friendly -- scraper JSONL versi asli
di folder scraper/ tetap dipertahankan untuk dijalankan di server sendiri
kalau kamu punya proses long-running).

Kenapa training tetap dipisah dari app Streamlit (bukan dilatih live di app)?
Karena training butuh scan seluruh histori (bisa ribuan baris) -- itu SEMESTINYA
job batch terjadwal, bukan sesuatu yang dijalankan ulang tiap ada user buka
app. App Streamlit (spark_deploy/app_spark.py) hanya MEMUAT model yang sudah
jadi dan menjalankan Spark untuk SCORING (1 baris per prediksi) -- ini yang
membuat PySpark tetap "asli" dipakai di production, tapi bebannya kecil.
"""

import os
import sys
import json
import datetime as dt

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType, DoubleType, TimestampType
)
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression, IsotonicRegression
from pyspark.ml.evaluation import RegressionEvaluator

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config_spark import (  # noqa: E402
    LOG_CSV_PATH, MODEL_DIR, PREPROCESS_MODEL_PATH, LR_MODEL_PATH, ISO_MODEL_PATH,
    METADATA_PATH, T0_MINUTE, T_EARLY_MINUTE, T_TARGET_MINUTE,
    TIME_TOLERANCE_MINUTES, POPULAR_TAGS, MIN_ROWS_TO_RETRAIN, TOP_N_GAMES,
    SPARK_LOCAL_CONF,
)

CSV_SCHEMA = StructType([
    StructField("stream_id", StringType()),
    StructField("user_login", StringType()),
    StructField("game_name", StringType()),
    StructField("tags", StringType()),       # semicolon-separated string di CSV
    StructField("language", StringType()),
    StructField("viewer_count", LongType()),
    StructField("started_at", TimestampType()),
    StructField("captured_at", TimestampType()),
])


def make_spark():
    builder = SparkSession.builder.appName("TwitchSparkTrainFromCSV")
    for k, v in SPARK_LOCAL_CONF.items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


def closest_snapshot_per_stream(df, target_minute: int, value_col_name: str):
    candidates = df.withColumn(
        "distance", F.abs(F.col("elapsed_minutes") - F.lit(target_minute))
    ).where(F.col("distance") <= TIME_TOLERANCE_MINUTES)
    w = Window.partitionBy("stream_id").orderBy(F.col("distance").asc())
    ranked = candidates.withColumn("rn", F.row_number().over(w)).where(F.col("rn") == 1)
    return ranked.select("stream_id", F.col("viewer_count").alias(value_col_name))


def build_dataset(spark):
    raw = (
        spark.read.schema(CSV_SCHEMA).option("header", True).csv(LOG_CSV_PATH)
        .dropna(subset=["stream_id", "started_at", "captured_at"])
    )
    raw = raw.withColumn(
        "elapsed_minutes",
        (F.col("captured_at").cast("long") - F.col("started_at").cast("long")) / 60.0,
    )
    raw = raw.withColumn(
        "tags_arr", F.when(F.col("tags").isNull() | (F.col("tags") == ""), F.array())
        .otherwise(F.split(F.col("tags"), ";")),
    )

    w_first = Window.partitionBy("stream_id").orderBy(F.col("elapsed_minutes").asc())
    metadata = (
        raw.withColumn("rn", F.row_number().over(w_first)).where(F.col("rn") == 1)
        .select("stream_id", "game_name", "language", F.col("tags_arr").alias("tags"))
    )

    t0 = closest_snapshot_per_stream(raw, T0_MINUTE, "viewer_count_t0")
    t_early = closest_snapshot_per_stream(raw, T_EARLY_MINUTE, "viewer_count_t10")
    t_target = closest_snapshot_per_stream(raw, T_TARGET_MINUTE, "viewer_count_t60")

    dataset = (
        metadata.join(t0, "stream_id", "inner")
        .join(t_early, "stream_id", "inner")
        .join(t_target, "stream_id", "inner")
    )

    popular_tags_arr = F.array([F.lit(t) for t in POPULAR_TAGS])
    dataset = (
        dataset
        .withColumn("num_tags", F.size(F.col("tags")))
        .withColumn(
            "has_popular_tag",
            F.when(F.size(F.array_intersect(F.col("tags"), popular_tags_arr)) > 0, 1).otherwise(0),
        )
        .withColumn(
            "growth_rate_per_min",
            (F.col("viewer_count_t10") - F.col("viewer_count_t0")) / F.lit(float(T_EARLY_MINUTE - T0_MINUTE)),
        )
        .withColumn("growth_ratio", F.col("viewer_count_t10") / (F.col("viewer_count_t0") + F.lit(1.0)))
        .withColumn("viewer_count_t60", F.col("viewer_count_t60").cast("double"))
        .withColumn("growth_rate_per_min", F.col("growth_rate_per_min").cast("double"))
        .select(
            "stream_id", "game_name", "language", "num_tags", "has_popular_tag",
            "viewer_count_t0", "viewer_count_t10", "growth_rate_per_min", "growth_ratio",
            "viewer_count_t60",
        )
    )
    return dataset


def build_preprocessing_pipeline():
    game_indexer = StringIndexer(inputCol="game_name", outputCol="game_idx", handleInvalid="keep")
    lang_indexer = StringIndexer(inputCol="language", outputCol="lang_idx", handleInvalid="keep")
    encoder = OneHotEncoder(inputCols=["game_idx", "lang_idx"], outputCols=["game_ohe", "lang_ohe"])
    assembler = VectorAssembler(
        inputCols=[
            "game_ohe", "lang_ohe", "num_tags", "has_popular_tag",
            "viewer_count_t0", "viewer_count_t10", "growth_rate_per_min", "growth_ratio",
        ],
        outputCol="features",
        handleInvalid="skip",
    )
    return Pipeline(stages=[game_indexer, lang_indexer, encoder, assembler])


def evaluate(predictions, label_col, prediction_col):
    return {
        m: RegressionEvaluator(labelCol=label_col, predictionCol=prediction_col, metricName=m).evaluate(predictions)
        for m in ["rmse", "mae", "r2"]
    }


def main():
    if not os.path.exists(LOG_CSV_PATH):
        print(f"[train_spark] belum ada {LOG_CSV_PATH}, skip training.")
        return

    spark = make_spark()
    dataset = build_dataset(spark)
    count = dataset.count()
    print(f"[train_spark] jumlah stream dengan data lengkap: {count}")

    if count < MIN_ROWS_TO_RETRAIN:
        print(f"[train_spark] data kurang dari {MIN_ROWS_TO_RETRAIN} baris, skip training "
              f"kali ini. Model lama (kalau ada) tetap dipakai.")
        spark.stop()
        return

    train_df, test_df = dataset.randomSplit([0.8, 0.2], seed=42)
    train_df.cache()

    preprocess = build_preprocessing_pipeline()
    preprocess_model = preprocess.fit(train_df)
    train_prepared = preprocess_model.transform(train_df)
    test_prepared = preprocess_model.transform(test_df)

    lr = LinearRegression(featuresCol="features", labelCol="viewer_count_t60", maxIter=50, regParam=0.1)
    lr_model = lr.fit(train_prepared)
    lr_metrics = evaluate(lr_model.transform(test_prepared), "viewer_count_t60", "prediction")
    print(f"[train_spark] Linear Regression -> {lr_metrics}")

    iso = IsotonicRegression(featuresCol="growth_rate_per_min", labelCol="viewer_count_t60", isotonic=True)
    iso_model = iso.fit(train_df)
    iso_metrics = evaluate(iso_model.transform(test_df), "viewer_count_t60", "prediction")
    print(f"[train_spark] Isotonic Regression -> {iso_metrics}")

    os.makedirs(MODEL_DIR, exist_ok=True)
    preprocess_model.write().overwrite().save(PREPROCESS_MODEL_PATH)
    lr_model.write().overwrite().save(LR_MODEL_PATH)
    iso_model.write().overwrite().save(ISO_MODEL_PATH)

    top_games = [r["game_name"] for r in dataset.groupBy("game_name").count()
                 .orderBy(F.desc("count")).limit(TOP_N_GAMES).collect()]
    metadata = {
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "num_training_rows": count,
        "top_games": top_games,
        "lr_metrics": lr_metrics,
        "iso_metrics": iso_metrics,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[train_spark] model Spark MLlib disimpan di {MODEL_DIR}")
    spark.stop()


if __name__ == "__main__":
    main()
