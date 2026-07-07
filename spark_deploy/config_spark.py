"""Config untuk versi yang tetap memakai PySpark asli (bukan sklearn),
baik untuk training/ETL (GitHub Actions) maupun scoring (di dalam app
Streamlit). Data historis tetap 1 file CSV (dari streamlit_deploy/scraper_gha.py)
supaya scraping tetap ringan & GitHub-Actions-friendly; yang beda cuma
training & inference-nya kini benar-benar pakai Spark MLlib."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)

LOG_CSV_PATH = os.path.join(REPO_ROOT, "data", "streams_log.csv")

MODEL_DIR = os.path.join(REPO_ROOT, "models_spark")
PREPROCESS_MODEL_PATH = os.path.join(MODEL_DIR, "preprocess_pipeline")
LR_MODEL_PATH = os.path.join(MODEL_DIR, "lr_model")
ISO_MODEL_PATH = os.path.join(MODEL_DIR, "iso_model")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")

T0_MINUTE = 0
T_EARLY_MINUTE = 10
T_TARGET_MINUTE = 60
TIME_TOLERANCE_MINUTES = 3

VIEWER_THRESHOLD = 1000
POPULAR_TAGS = {"esport", "speedrun", "firstplaythrough", "competitive", "tournament", "giveaway"}

MIN_ROWS_TO_RETRAIN = 30
TOP_N_GAMES = 30

# Konfigurasi Spark yang SENGAJA diminimalkan supaya muat di free-tier hosting
# (Streamlit Community Cloud / Hugging Face Spaces free CPU: RAM terbatas)
SPARK_LOCAL_CONF = {
    "spark.master": "local[1]",
    "spark.driver.memory": "512m",
    "spark.sql.shuffle.partitions": "2",
    "spark.ui.enabled": "false",  # tidak perlu Spark UI di lingkungan hosting
}
