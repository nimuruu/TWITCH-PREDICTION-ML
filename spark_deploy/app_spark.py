"""
Streamlit app -- versi yang BENAR-BENAR menjalankan PySpark (Spark MLlib)
untuk scoring, bukan scikit-learn. Dipakai kalau requirement project kamu
mengharuskan PySpark ada di aplikasi yang dideploy, bukan cuma di pipeline
offline.

PERINGATAN JUJUR sebelum kamu pakai ini di production:
  - Streamlit Community Cloud free tier ~1GB RAM. Spark (JVM) + Python driver
    bisa mepet/kehabisan memori, apalagi kalau banyak user buka app
    bersamaan (tiap "session" berat bisa berbagi 1 Spark session karena
    di-cache, tapi tetap ada resiko).
  - Cold start pertama kali app dibuka akan LAMBAT (Spark session butuh
    inisialisasi JVM, biasanya 10-30 detik) sebelum prediksi pertama keluar.
  - Kalau app tetap OOM/crash di Streamlit Cloud, pindahkan hosting ke
    Hugging Face Spaces (free tier CPU basic dikasih ~16GB RAM, jauh lebih
    lega untuk Spark) -- kodenya tetap sama, tinggal ganti platform deploy.

Jalankan lokal: streamlit run spark_deploy/app_spark.py
"""

import os
import sys
import json

import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "streamlit_deploy"))

from config_spark import (  # noqa: E402
    LOG_CSV_PATH, PREPROCESS_MODEL_PATH, LR_MODEL_PATH, ISO_MODEL_PATH,
    METADATA_PATH, VIEWER_THRESHOLD, SPARK_LOCAL_CONF,
)
from features import load_log, build_features_for_stream  # noqa: E402  (reuse pandas helper, ringan, tidak butuh Spark)

st.set_page_config(page_title="Twitch Predictor (PySpark)", page_icon="🎮", layout="wide")


@st.cache_resource(show_spinner="Menyiapkan Spark session (cuma sekali, agak lama di awal)...")
def get_spark_session():
    from pyspark.sql import SparkSession
    builder = SparkSession.builder.appName("TwitchStreamlitScoring")
    for k, v in SPARK_LOCAL_CONF.items():
        builder = builder.config(k, v)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark


@st.cache_resource(show_spinner=False)
def load_spark_models(_spark):
    """Underscore prefix di `_spark` -> Streamlit tidak mencoba hash SparkSession
    (objek Java tidak bisa di-hash biasa)."""
    from pyspark.ml import PipelineModel
    from pyspark.ml.regression import LinearRegressionModel, IsotonicRegressionModel

    if not os.path.exists(LR_MODEL_PATH):
        return None, None, None, None
    try:
        preprocess_model = PipelineModel.load(PREPROCESS_MODEL_PATH)
        lr_model = LinearRegressionModel.load(LR_MODEL_PATH)
        iso_model = IsotonicRegressionModel.load(ISO_MODEL_PATH) if os.path.exists(ISO_MODEL_PATH) else None
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)
        return preprocess_model, lr_model, iso_model, metadata
    except Exception as e:
        st.warning(f"Gagal memuat model Spark ({e}). Prediksi dimatikan sementara.")
        return None, None, None, None


@st.cache_data(ttl=300, show_spinner=False)
def load_historical_log():
    if not os.path.exists(LOG_CSV_PATH):
        return pd.DataFrame()
    try:
        return load_log(LOG_CSV_PATH)
    except Exception as e:
        st.warning(f"Gagal membaca data historis ({e}).")
        return pd.DataFrame()


# ------------------------------------------------------------------
st.title("🎮 Twitch Stream Popularity Predictor — PySpark")
st.caption(
    "Scoring dijalankan lewat Spark MLlib (PipelineModel + LinearRegressionModel) "
    "yang dilatih oleh `spark_deploy/etl_train_spark.py` lewat GitHub Actions."
)

try:
    spark = get_spark_session()
    spark_ready = True
except Exception as e:
    spark_ready = False
    st.error(
        f"Spark session gagal dibuat ({e}). Biasanya karena Java belum ter-install "
        "di environment hosting -- pastikan `packages.txt` berisi `default-jdk` "
        "sudah ke-deploy dengan benar."
    )

history = load_historical_log()

if spark_ready:
    preprocess_model, lr_model, iso_model, metadata = load_spark_models(spark)
else:
    preprocess_model = lr_model = iso_model = metadata = None

if lr_model is None and spark_ready:
    st.info(
        "Belum ada model Spark tersimpan di `models_spark/`. Jalankan "
        "`.github/workflows/train_spark.yml` manual dulu (tab Actions) setelah "
        "data scraping (`data/streams_log.csv`) terkumpul cukup."
    )
elif lr_model is not None:
    st.success(
        f"Model terakhir dilatih: {metadata['trained_at']} · "
        f"{metadata['num_training_rows']} baris · "
        f"R² (Linear Regression) = {metadata['lr_metrics']['r2']:.3f}"
    )

st.divider()

if history.empty:
    st.warning("Belum ada data historis di `data/streams_log.csv`.")
    stream_options = []
else:
    stream_options = history["stream_id"].unique().tolist()

selected = st.selectbox("Pilih stream_id untuk diprediksi:", stream_options) if stream_options else None

if selected and lr_model is not None:
    stream_hist = history[history["stream_id"] == selected]
    features = build_features_for_stream(stream_hist)

    if features is None:
        st.info("Belum cukup histori (butuh data sampai menit ke-10) untuk stream ini.")
    else:
        # Bangun 1-baris Spark DataFrame dari fitur yang sudah dihitung (pandas -> Spark,
        # cuma 1 baris jadi murah -- yang berat/di-cache adalah Spark session-nya, bukan ini)
        row_dict = {k: v for k, v in features.items() if k != "stream_id"}
        spark_df = spark.createDataFrame([row_dict])

        try:
            prepared = preprocess_model.transform(spark_df)
            pred_lr = lr_model.transform(prepared).select("prediction").collect()[0]["prediction"]
            pred_iso = None
            if iso_model is not None:
                pred_iso = iso_model.transform(spark_df).select("prediction").collect()[0]["prediction"]
        except Exception as e:
            st.error(f"Prediksi gagal ({e}). Kemungkinan skema data berubah, perlu retrain.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Viewers @menit ke-10", int(features["viewer_count_t10"]))
            c2.metric("Prediksi @60 menit (Linear Reg.)", f"{pred_lr:,.0f}")
            if pred_iso is not None:
                c3.metric("Prediksi @60 menit (Isotonic)", f"{pred_iso:,.0f}")

            if pred_lr >= VIEWER_THRESHOLD:
                st.success(f"✅ Diprediksi menembus {VIEWER_THRESHOLD:,} viewers dalam 1 jam.")
            else:
                st.info(f"Diprediksi belum menembus {VIEWER_THRESHOLD:,} viewers dalam 1 jam.")

st.divider()
st.caption(
    "Kalau app ini lambat/crash di Streamlit Community Cloud karena keterbatasan "
    "RAM, pindahkan deployment ke Hugging Face Spaces (template Streamlit, CPU "
    "basic free tier) -- kode ini tidak perlu diubah sama sekali."
)
