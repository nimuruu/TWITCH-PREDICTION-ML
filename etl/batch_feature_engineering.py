"""
Batch job (PySpark) untuk mengubah snapshot mentah hasil scraping
(data/raw/*.jsonl) menjadi dataset training siap pakai.

Untuk setiap stream_id, dicari snapshot yang paling dekat dengan:
  - menit ke-0   (T0_MINUTE)      -> viewer_count_t0
  - menit ke-10  (T_EARLY_MINUTE) -> viewer_count_t10
  - menit ke-60  (T_TARGET_MINUTE)-> viewer_count_t60 (LABEL)

Stream yang belum punya data sampai menit ke-60 (masih terlalu baru saat
job ini dijalankan) otomatis ter-drop lewat inner join.

Jalankan dengan:
    spark-submit etl/batch_feature_engineering.py
"""

import os
import sys

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType, ArrayType, TimestampType
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    RAW_DATA_DIR, TRAINING_DATASET_PATH,
    T0_MINUTE, T_EARLY_MINUTE, T_TARGET_MINUTE,
    TIME_TOLERANCE_MINUTES, POPULAR_TAGS,
)

RAW_SCHEMA = StructType([
    StructField("stream_id", StringType()),
    StructField("user_login", StringType()),
    StructField("game_id", StringType()),
    StructField("game_name", StringType()),
    StructField("title", StringType()),
    StructField("tags", ArrayType(StringType())),
    StructField("language", StringType()),
    StructField("viewer_count", LongType()),
    StructField("started_at", TimestampType()),
    StructField("captured_at", TimestampType()),
])


def closest_snapshot_per_stream(df, target_minute: int, value_col_name: str):
    """Untuk tiap stream_id, ambil 1 baris dengan elapsed_minutes paling dekat
    ke target_minute (dalam toleransi TIME_TOLERANCE_MINUTES)."""
    candidates = df.withColumn(
        "distance", F.abs(F.col("elapsed_minutes") - F.lit(target_minute))
    ).where(F.col("distance") <= TIME_TOLERANCE_MINUTES)

    w = Window.partitionBy("stream_id").orderBy(F.col("distance").asc())
    ranked = candidates.withColumn("rn", F.row_number().over(w)).where(F.col("rn") == 1)

    return ranked.select(
        "stream_id",
        F.col("viewer_count").alias(value_col_name),
    )


def build_dataset(spark):
    raw = (
        spark.read.schema(RAW_SCHEMA)
        .json(os.path.join(RAW_DATA_DIR, "*.jsonl"))
        .dropna(subset=["stream_id", "started_at", "captured_at"])
    )

    raw = raw.withColumn(
        "elapsed_minutes",
        (F.col("captured_at").cast("long") - F.col("started_at").cast("long")) / 60.0,
    )

    # metadata statis per stream (game, tags, language) -> ambil dari snapshot pertama
    w_first = Window.partitionBy("stream_id").orderBy(F.col("elapsed_minutes").asc())
    metadata = (
        raw.withColumn("rn", F.row_number().over(w_first))
        .where(F.col("rn") == 1)
        .select("stream_id", "game_name", "language", "tags")
    )

    t0 = closest_snapshot_per_stream(raw, T0_MINUTE, "viewer_count_t0")
    t_early = closest_snapshot_per_stream(raw, T_EARLY_MINUTE, "viewer_count_t10")
    t_target = closest_snapshot_per_stream(raw, T_TARGET_MINUTE, "viewer_count_t60")

    dataset = (
        metadata
        .join(t0, "stream_id", "inner")
        .join(t_early, "stream_id", "inner")
        .join(t_target, "stream_id", "inner")
    )

    popular_tags_arr = F.array([F.lit(t) for t in POPULAR_TAGS])

    dataset = (
        dataset
        .withColumn("num_tags", F.size(F.coalesce(F.col("tags"), F.array())))
        .withColumn(
            "has_popular_tag",
            F.when(
                F.size(F.array_intersect(F.coalesce(F.col("tags"), F.array()), popular_tags_arr)) > 0,
                F.lit(1),
            ).otherwise(F.lit(0)),
        )
        .withColumn(
            "growth_rate_per_min",
            (F.col("viewer_count_t10") - F.col("viewer_count_t0"))
            / F.lit(float(T_EARLY_MINUTE - T0_MINUTE)),
        )
        .withColumn(
            "growth_ratio",
            F.col("viewer_count_t10") / (F.col("viewer_count_t0") + F.lit(1.0)),
        )
        .select(
            "stream_id", "game_name", "language",
            "num_tags", "has_popular_tag",
            "viewer_count_t0", "viewer_count_t10",
            "growth_rate_per_min", "growth_ratio",
            "viewer_count_t60",
        )
    )

    return dataset


def main():
    spark = (
        SparkSession.builder
        .appName("TwitchBatchFeatureEngineering")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    dataset = build_dataset(spark)

    count = dataset.count()
    print(f"[etl] jumlah stream dengan data lengkap (t0, t10, t60): {count}")
    dataset.show(10, truncate=False)

    dataset.write.mode("overwrite").parquet(TRAINING_DATASET_PATH)
    print(f"[etl] dataset training disimpan di {TRAINING_DATASET_PATH}")

    spark.stop()


if __name__ == "__main__":
    main()
