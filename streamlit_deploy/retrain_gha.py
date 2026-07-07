"""
Retraining ringan (pandas + scikit-learn, TANPA PySpark/JVM) -- dijalankan
berkala (mis. tiap hari) lewat GitHub Actions terpisah dari job scraping.

Kenapa scikit-learn di sini, bukan Spark? Karena model ini yang dipakai
LANGSUNG oleh Streamlit app untuk live inference, dan Streamlit Cloud tidak
cocok untuk menjalankan JVM/Spark (lihat penjelasan di README). Untuk
eksperimen/skala besar tetap pakai pipeline PySpark di folder utama project;
di sini logikanya sengaja disederhanakan supaya konsisten & ringan dideploy.

PENTING (mengatasi masalah "code rusak tiap hari"):
  - Kalau data belum cukup, SCRIPT BERHENTI TANPA MENIMPA model lama
    (model lama tetap dipakai Streamlit app sampai data cukup).
  - Semua exception ditangkap & dilaporkan jelas ke log GitHub Actions,
    tidak membiarkan file model korup/setengah tertulis.
"""

import os
import sys
import json
import datetime as dt

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config_light import (  # noqa: E402
    LOG_CSV_PATH, LR_MODEL_PATH, ISO_MODEL_PATH, METADATA_PATH,
    MODEL_DIR, TOP_N_GAMES,
)
from features import load_log, build_training_dataset, group_rare_games  # noqa: E402

MIN_ROWS_TO_RETRAIN = 30  # di bawah ini, hasil training tidak reliable -> skip


def build_pipeline() -> Pipeline:
    categorical = ["game_name", "language"]
    numeric = [
        "num_tags", "has_popular_tag",
        "viewer_count_t0", "viewer_count_t10",
        "growth_rate_per_min", "growth_ratio",
    ]
    preprocess = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numeric),
    ])
    return Pipeline([("preprocess", preprocess), ("model", LinearRegression())])


def main():
    if not os.path.exists(LOG_CSV_PATH):
        print(f"[retrain] belum ada {LOG_CSV_PATH}, skip retraining (belum ada data scraping).")
        return

    try:
        raw = load_log(LOG_CSV_PATH)
        dataset = build_training_dataset(raw)
    except Exception as e:  # data korup/format berubah -> jangan sampai crash & jangan timpa model lama
        print(f"[retrain] ERROR saat membangun dataset: {e}", file=sys.stderr)
        sys.exit(1)

    if len(dataset) < MIN_ROWS_TO_RETRAIN:
        print(f"[retrain] hanya {len(dataset)} baris training (< {MIN_ROWS_TO_RETRAIN}), "
              f"skip retraining kali ini. Model lama tetap dipakai.")
        return

    top_games = dataset["game_name"].value_counts().nlargest(TOP_N_GAMES).index.tolist()
    dataset = group_rare_games(dataset, top_games)

    train_df, test_df = train_test_split(dataset, test_size=0.2, random_state=42)

    # ---- Linear Regression (fitur lengkap) ----
    lr_pipeline = build_pipeline()
    lr_pipeline.fit(train_df.drop(columns=["stream_id", "viewer_count_t60"]), train_df["viewer_count_t60"])
    lr_pred = lr_pipeline.predict(test_df.drop(columns=["stream_id", "viewer_count_t60"]))

    lr_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(test_df["viewer_count_t60"], lr_pred))),
        "mae": float(mean_absolute_error(test_df["viewer_count_t60"], lr_pred)),
        "r2": float(r2_score(test_df["viewer_count_t60"], lr_pred)),
    }
    print(f"[retrain] Linear Regression -> {lr_metrics}")

    # ---- Isotonic Regression (growth_rate_per_min -> viewer_count_t60) ----
    iso_model = IsotonicRegression(out_of_bounds="clip")
    iso_model.fit(train_df["growth_rate_per_min"], train_df["viewer_count_t60"])
    iso_pred = iso_model.predict(test_df["growth_rate_per_min"])
    iso_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(test_df["viewer_count_t60"], iso_pred))),
        "mae": float(mean_absolute_error(test_df["viewer_count_t60"], iso_pred)),
        "r2": float(r2_score(test_df["viewer_count_t60"], iso_pred)),
    }
    print(f"[retrain] Isotonic Regression -> {iso_metrics}")

    # ---- simpan (tulis ke file sementara dulu, baru rename -> menghindari model corrupt
    #      kalau proses mati di tengah jalan saat menulis) ----
    os.makedirs(MODEL_DIR, exist_ok=True)

    tmp_lr = LR_MODEL_PATH + ".tmp"
    tmp_iso = ISO_MODEL_PATH + ".tmp"
    joblib.dump(lr_pipeline, tmp_lr)
    joblib.dump(iso_model, tmp_iso)
    os.replace(tmp_lr, LR_MODEL_PATH)
    os.replace(tmp_iso, ISO_MODEL_PATH)

    metadata = {
        "trained_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "num_training_rows": len(dataset),
        "top_games": top_games,
        "lr_metrics": lr_metrics,
        "iso_metrics": iso_metrics,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[retrain] model tersimpan di {MODEL_DIR}")


if __name__ == "__main__":
    main()
