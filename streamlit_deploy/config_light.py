"""Config untuk versi ringan (pandas + scikit-learn, TANPA PySpark) yang dipakai
untuk deployment di Streamlit Community Cloud + GitHub Actions."""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(BASE_DIR)

# Data historis disimpan sebagai 1 file CSV yang di-append terus oleh GitHub Actions
# dan di-commit balik ke repo -> ini yang membuat datanya PERSISTEN walau Streamlit
# Cloud filesystem-nya ephemeral (reset tiap redeploy/sleep).
LOG_CSV_PATH = os.path.join(REPO_ROOT, "data", "streams_log.csv")

MODEL_DIR = os.path.join(REPO_ROOT, "models_light")
LR_MODEL_PATH = os.path.join(MODEL_DIR, "lr_model.joblib")
ISO_MODEL_PATH = os.path.join(MODEL_DIR, "iso_model.joblib")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")

T0_MINUTE = 0
T_EARLY_MINUTE = 10
T_TARGET_MINUTE = 60
TIME_TOLERANCE_MINUTES = 3

VIEWER_THRESHOLD = 1000
POPULAR_TAGS = {"esport", "speedrun", "firstplaythrough", "competitive", "tournament", "giveaway"}

# Berapa lama data historis disimpan (mencegah streams_log.csv membengkak tanpa batas
# dan repo jadi berat / commit jadi lambat)
LOG_RETENTION_DAYS = 14

# Hanya game-game ini yang dapat kolom one-hot sendiri; sisanya digabung jadi "other"
# (mencegah jumlah kolom meledak kalau ada ribuan game unik)
TOP_N_GAMES = 30
