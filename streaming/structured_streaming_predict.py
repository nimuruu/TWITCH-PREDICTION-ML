"""
Spark Structured Streaming job.

1. Membaca file JSONL BARU yang terus muncul di data/raw/ (file source =
   streaming, bukan batch: setiap file baru otomatis diproses sebagai
   micro-batch baru begitu scraper/generator menuliskannya).
2. Untuk tiap stream_id, menyimpan STATE lintas micro-batch (viewer_count di
   menit ke-0 dan menit ke-10, metadata game/tags/language) memakai
   applyInPandasWithState — ini yang membuatnya betulan stateful streaming,
   bukan cuma windowing biasa.
3. Begitu sebuah stream mencapai menit ke-10 (T_EARLY_MINUTE) dan belum
   pernah diprediksi, baris fitur untuk stream itu di-emit ke stream
   berikutnya.
4. foreachBatch menerapkan model Linear Regression yang sudah dilatih
   (training/train_model.py) ke tiap micro-batch fitur baru itu, menghasilkan
   prediksi viewer_count_t60 + keputusan will_pass_threshold, lalu mencetaknya
   (bisa diganti sink lain: Kafka/console/Delta/DB).

Jalankan dengan:
    spark-submit streaming/structured_streaming_predict.py
"""

import os
import sys
from typing import Iterator

import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType, StructField, StringType, LongType, DoubleType,
    ArrayType, TimestampType, BooleanType,
)
from pyspark.sql.streaming.state import GroupState, GroupStateTimeout
from pyspark.ml import PipelineModel
from pyspark.ml.regression import LinearRegressionModel

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (  # noqa: E402
    RAW_DATA_DIR, CHECKPOINT_DIR, INDEXERS_MODEL_PATH, LR_MODEL_PATH,
    T0_MINUTE, T_EARLY_MINUTE, VIEWER_THRESHOLD, POPULAR_TAGS,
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

FEATURE_SCHEMA = StructType([
    StructField("stream_id", StringType()),
    StructField("game_name", StringType()),
    StructField("language", StringType()),
    StructField("num_tags", LongType()),
    StructField("has_popular_tag", LongType()),
    StructField("viewer_count_t0", LongType()),
    StructField("viewer_count_t10", LongType()),
    StructField("growth_rate_per_min", DoubleType()),
    StructField("growth_ratio", DoubleType()),
])

STATE_SCHEMA = StructType([
    StructField("stream_id", StringType()),
    StructField("game_name", StringType()),
    StructField("language", StringType()),
    StructField("tags", ArrayType(StringType())),
    StructField("t0_viewer_count", LongType()),
    StructField("t0_elapsed", DoubleType()),
    StructField("t10_viewer_count", LongType()),
    StructField("emitted", BooleanType()),
])


def update_stream_state(
    key: tuple, pdfs: Iterator[pd.DataFrame], state: GroupState
) -> Iterator[pd.DataFrame]:
    """Dipanggil sekali per stream_id per micro-batch. Menyimpan snapshot
    menit ke-0 & menit ke-10, mengeluarkan 1 baris fitur begitu keduanya
    tersedia dan belum pernah di-emit."""
    (stream_id,) = key

    if state.exists:
        (g_name, lang, tags, t0_vc, t0_elapsed, t10_vc, emitted) = state.get
    else:
        g_name, lang, tags = None, None, []
        t0_vc, t0_elapsed, t10_vc = None, None, None
        emitted = False

    for pdf in pdfs:
        pdf = pdf.sort_values("elapsed_minutes")
        for _, row in pdf.iterrows():
            if g_name is None:
                g_name, lang, tags = row["game_name"], row["language"], list(row["tags"] or [])

            elapsed = row["elapsed_minutes"]
            if t0_vc is None and elapsed >= T0_MINUTE:
                t0_vc, t0_elapsed = int(row["viewer_count"]), float(elapsed)
            if t10_vc is None and elapsed >= T_EARLY_MINUTE:
                t10_vc = int(row["viewer_count"])

    state.update((g_name, lang, tags, t0_vc, t0_elapsed, t10_vc, emitted))
    state.setTimeoutDuration("2 hours")  # bersihkan state stream yang sudah selesai/offline

    ready = (not emitted) and (t0_vc is not None) and (t10_vc is not None)
    if not ready:
        yield pd.DataFrame(columns=[f.name for f in FEATURE_SCHEMA.fields])
        return

    state.update((g_name, lang, tags, t0_vc, t0_elapsed, t10_vc, True))

    num_tags = len(tags or [])
    has_popular = int(len(set(tags or []) & POPULAR_TAGS) > 0)
    growth_rate = (t10_vc - t0_vc) / float(T_EARLY_MINUTE - T0_MINUTE)
    growth_ratio = t10_vc / (t0_vc + 1.0)

    out = pd.DataFrame([{
        "stream_id": stream_id,
        "game_name": g_name,
        "language": lang,
        "num_tags": num_tags,
        "has_popular_tag": has_popular,
        "viewer_count_t0": t0_vc,
        "viewer_count_t10": t10_vc,
        "growth_rate_per_min": growth_rate,
        "growth_ratio": growth_ratio,
    }])
    yield out


def score_batch(preprocess_model, lr_model):
    """Menghasilkan fungsi foreachBatch yang menerapkan model ke tiap micro-batch fitur."""

    def _fn(batch_df, batch_id):
        if batch_df.rdd.isEmpty():
            return
        prepared = preprocess_model.transform(batch_df)
        predictions = lr_model.transform(prepared)
        result = predictions.withColumn(
            "will_pass_threshold", F.col("prediction") >= F.lit(float(VIEWER_THRESHOLD))
        ).select(
            "stream_id", "game_name", "viewer_count_t0", "viewer_count_t10",
            "growth_rate_per_min", F.col("prediction").alias("predicted_viewer_count_t60"),
            "will_pass_threshold",
        )
        print(f"--- micro-batch {batch_id}: {result.count()} stream baru mencapai menit ke-10 ---")
        result.show(20, truncate=False)

    return _fn


def main():
    spark = SparkSession.builder.appName("TwitchStreamingPredict").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    preprocess_model = PipelineModel.load(INDEXERS_MODEL_PATH)
    lr_model = LinearRegressionModel.load(LR_MODEL_PATH)

    raw_stream = (
        spark.readStream
        .schema(RAW_SCHEMA)
        .option("maxFilesPerTrigger", 1)   # proses 1 file (1 poll) per micro-batch
        .json(os.path.join(RAW_DATA_DIR, "*.jsonl"))
    )

    raw_stream = (
        raw_stream
        .withColumn(
            "elapsed_minutes",
            (F.col("captured_at").cast("long") - F.col("started_at").cast("long")) / 60.0,
        )
        .withWatermark("captured_at", "30 minutes")
    )

    feature_stream = raw_stream.groupBy("stream_id").applyInPandasWithState(
        update_stream_state,
        outputStructType=FEATURE_SCHEMA,
        stateStructType=STATE_SCHEMA,
        outputMode="append",
        timeoutConf=GroupStateTimeout.ProcessingTimeTimeout,
    )

    query = (
        feature_stream.writeStream
        .foreachBatch(score_batch(preprocess_model, lr_model))
        .option("checkpointLocation", CHECKPOINT_DIR)
        .outputMode("append")
        .trigger(processingTime="30 seconds")
        .start()
    )

    print("[streaming] job berjalan, menunggu file baru di data/raw/ ... (Ctrl+C untuk berhenti)")
    query.awaitTermination()


if __name__ == "__main__":
    main()
