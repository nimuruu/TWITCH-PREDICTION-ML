"""Konfigurasi bersama untuk seluruh job (scraper, batch ETL, training, streaming)."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")          # tempat scraper menulis JSONL baru
TRAINING_DATASET_PATH = os.path.join(BASE_DIR, "data", "training_dataset.parquet")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "data", "checkpoints", "streaming_predict")

MODEL_DIR = os.path.join(BASE_DIR, "models")
LR_MODEL_PATH = os.path.join(MODEL_DIR, "lr_model")
ISO_MODEL_PATH = os.path.join(MODEL_DIR, "iso_model")
INDEXERS_MODEL_PATH = os.path.join(MODEL_DIR, "preprocess_pipeline")

# Definisi window observasi (menit sejak stream mulai)
T0_MINUTE = 0
T_EARLY_MINUTE = 10     # fitur growth rate dihitung dari t0 -> t_early
T_TARGET_MINUTE = 60    # label: viewer_count pada menit ini

# Threshold untuk keputusan "viral / akan menembus X viewers"
VIEWER_THRESHOLD = 1000

# Tag-tag yang secara historis berkorelasi dengan lonjakan penonton
POPULAR_TAGS = {"esport", "speedrun", "firstplaythrough", "competitive", "tournament", "giveaway"}

# Toleransi pencocokan waktu snapshot (poll tidak selalu presisi di menit ke-0/10/60)
TIME_TOLERANCE_MINUTES = 3
