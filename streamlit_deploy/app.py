"""
Streamlit app -- Live Twitch Stream Popularity Predictor.

Didesain KHUSUS supaya aman dideploy di Streamlit Community Cloud:
  - TIDAK memakai PySpark/JVM sama sekali (model dilatih scikit-learn oleh
    retrain_gha.py, disimpan sebagai .joblib biasa).
  - TIDAK menjalankan proses background sendiri. Data historis
    (data/streams_log.csv) & model (models_light/) dibaca langsung dari repo,
    di-refresh oleh GitHub Actions terjadwal, bukan oleh app ini.
  - Setiap panggilan API luar (Twitch) dibungkus try/except + fallback ke data
    ter-cache terakhir, supaya satu error dari luar tidak menjatuhkan seluruh
    app (inilah yang biasanya bikin app "kurs dollar"-mu rusak tiap hari).

Jalankan lokal: streamlit run streamlit_deploy/app.py
"""

import os
import sys
import json
import datetime as dt

import joblib
import pandas as pd
import requests
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config_light import (  # noqa: E402
    LOG_CSV_PATH, LR_MODEL_PATH, ISO_MODEL_PATH, METADATA_PATH, VIEWER_THRESHOLD,
)
from features import load_log, build_features_for_stream, group_rare_games  # noqa: E402

st.set_page_config(page_title="Twitch Stream Popularity Predictor", page_icon="🎮", layout="wide")


# ------------------------------------------------------------------
# Loading yang aman: tiap fungsi punya fallback, tidak pernah raise ke UI
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model_bundle():
    if not (os.path.exists(LR_MODEL_PATH) and os.path.exists(METADATA_PATH)):
        return None, None, None
    try:
        lr_model = joblib.load(LR_MODEL_PATH)
        iso_model = joblib.load(ISO_MODEL_PATH) if os.path.exists(ISO_MODEL_PATH) else None
        with open(METADATA_PATH, encoding="utf-8") as f:
            metadata = json.load(f)
        return lr_model, iso_model, metadata
    except Exception as e:
        st.warning(f"Gagal memuat model tersimpan ({e}). Prediksi dimatikan sementara.")
        return None, None, None


@st.cache_data(ttl=300, show_spinner=False)  # cache 5 menit -> hemat baca file & tetap fresh
def load_historical_log():
    if not os.path.exists(LOG_CSV_PATH):
        return pd.DataFrame()
    try:
        return load_log(LOG_CSV_PATH)
    except Exception as e:
        st.warning(f"Gagal membaca data historis ({e}). Menampilkan data kosong.")
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)  # 60s cache -> tidak spam Twitch API tiap rerun
def fetch_live_streams(client_id: str, client_secret: str):
    """Ambil snapshot live streams dari Twitch API SEKARANG.
    Kalau gagal (rate limit, API down, kredensial salah, dll), kembalikan
    None dan biarkan pemanggil pakai fallback -- app tidak boleh crash
    hanya karena API eksternal lagi bermasalah."""
    try:
        token_resp = requests.post(
            "https://id.twitch.tv/oauth2/token",
            params={"client_id": client_id, "client_secret": client_secret, "grant_type": "client_credentials"},
            timeout=10,
        )
        token_resp.raise_for_status()
        token = token_resp.json()["access_token"]

        resp = requests.get(
            "https://api.twitch.tv/helix/streams",
            headers={"Authorization": f"Bearer {token}", "Client-Id": client_id},
            params={"first": 50},
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json().get("data", [])
    except requests.RequestException:
        return None


# ------------------------------------------------------------------
# UI
# ------------------------------------------------------------------
st.title("🎮 Live Twitch Stream Popularity Predictor")
st.caption(
    "Memprediksi apakah sebuah stream akan menembus "
    f"**{VIEWER_THRESHOLD:,} viewers** dalam 1 jam, berdasarkan game, tags, "
    "dan kecepatan pertumbuhan penonton di 10 menit pertama."
)

lr_model, iso_model, metadata = load_model_bundle()
history = load_historical_log()

if lr_model is None:
    st.info(
        "Belum ada model terlatih di repo (`models_light/`). Jalankan "
        "`retrain_gha.py` dulu (atau tunggu GitHub Action retrain terjadwal "
        "berjalan) setelah data scraping terkumpul cukup."
    )
else:
    st.success(
        f"Model terakhir dilatih: {metadata['trained_at']} · "
        f"{metadata['num_training_rows']} baris training · "
        f"R² Linear Regression = {metadata['lr_metrics']['r2']:.3f}"
    )

st.divider()

# ---------------- Trending games dari data historis ----------------
col_left, col_right = st.columns([3, 2])

with col_left:
    st.subheader("📈 Trending sekarang (dari data historis)")
    if history.empty:
        st.warning("Belum ada data historis. Pastikan GitHub Action scraping sudah berjalan.")
    else:
        recent_cutoff = history["captured_at"].max() - pd.Timedelta(hours=6)
        recent = history[history["captured_at"] >= recent_cutoff]
        trending = (
            recent.groupby("game_name")["viewer_count"].mean()
            .sort_values(ascending=False).head(10)
        )
        st.bar_chart(trending)
        st.caption(f"Rata-rata viewer per game, 6 jam terakhir data (per {history['captured_at'].max()}).")

with col_right:
    st.subheader("🔴 Live sekarang")
    client_id = st.secrets.get("TWITCH_CLIENT_ID", os.environ.get("TWITCH_CLIENT_ID", ""))
    client_secret = st.secrets.get("TWITCH_CLIENT_SECRET", os.environ.get("TWITCH_CLIENT_SECRET", ""))

    live_streams = None
    if client_id and client_secret:
        live_streams = fetch_live_streams(client_id, client_secret)

    if live_streams is None:
        st.warning(
            "Tidak bisa mengambil daftar live stream sekarang (API Twitch "
            "bermasalah atau kredensial belum diisi di Secrets). Menampilkan "
            "daftar stream dari data historis sebagai gantinya."
        )
        fallback_ids = history["stream_id"].unique()[:20] if not history.empty else []
        options = list(fallback_ids)
    else:
        options = [f"{s['user_login']} — {s.get('game_name', 'unknown')} ({s['viewer_count']} viewers)"
                    for s in live_streams]
        id_lookup = {opt: s["id"] for opt, s in zip(options, live_streams)}

    selected = st.selectbox("Pilih stream untuk diprediksi:", options) if options else None

st.divider()

# ---------------- Prediksi untuk stream terpilih ----------------
if selected and lr_model is not None:
    stream_id = id_lookup[selected] if live_streams is not None else selected

    stream_history = history[history["stream_id"] == stream_id] if not history.empty else pd.DataFrame()
    features = build_features_for_stream(stream_history) if not stream_history.empty else None

    if features is None:
        st.info(
            "Belum cukup histori untuk stream ini (butuh snapshot sampai "
            "menit ke-10 sejak mulai live). Coba lagi beberapa menit lagi "
            "setelah GitHub Action scraping berikutnya jalan."
        )
    else:
        top_games = metadata.get("top_games", [])
        feat_df = pd.DataFrame([features])
        feat_df = group_rare_games(feat_df, top_games)

        try:
            pred_lr = float(lr_model.predict(feat_df.drop(columns=["stream_id"]))[0])
            pred_iso = float(iso_model.predict([features["growth_rate_per_min"]])[0]) if iso_model else None
        except Exception as e:
            st.error(f"Gagal menjalankan prediksi ({e}). Model mungkin perlu dilatih ulang.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Viewers sekarang (≈menit ke-10)", int(features["viewer_count_t10"]))
            c2.metric("Prediksi viewers @60 menit (Linear Reg.)", f"{pred_lr:,.0f}")
            if pred_iso is not None:
                c3.metric("Prediksi viewers @60 menit (Isotonic)", f"{pred_iso:,.0f}")

            will_pass = pred_lr >= VIEWER_THRESHOLD
            if will_pass:
                st.success(f"✅ Diprediksi akan menembus {VIEWER_THRESHOLD:,} viewers dalam 1 jam!")
            else:
                st.info(f"Diprediksi BELUM akan menembus {VIEWER_THRESHOLD:,} viewers dalam 1 jam.")

st.divider()
st.caption(
    "Data & model bersumber dari GitHub Actions terjadwal (lihat "
    "`.github/workflows/`), bukan diproses langsung oleh app ini -- "
    "supaya app tetap ringan dan stabil di Streamlit Community Cloud."
)
