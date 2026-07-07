# Twitch Stream Popularity Predictor (PySpark)

Prediksi apakah sebuah live stream Twitch akan menembus angka viewer tertentu
dalam 60 menit ke depan, berdasarkan game/kategori, tags, dan kecepatan
pertumbuhan penonton di 10 menit pertama siaran.

Sumber data: **hasil scraping sendiri** dari Twitch Helix API (`GET /streams`),
di-poll setiap ~60 detik → file JSONL baru terus muncul di `data/raw/`.
Struktur folder yang terus bertambah ini dipakai langsung sebagai *streaming
source* oleh Spark Structured Streaming (file source), jadi case-nya betulan
**streaming**, bukan cuma batch yang dibungkus.

## Arsitektur

```
Twitch Helix API
      │  poll setiap 60s
      ▼
scraper/twitch_scraper.py  ──► data/raw/streams_*.jsonl   (append-only, terus bertambah)
                                        │
                    ┌───────────────────┼─────────────────────┐
                    ▼                                         ▼
        etl/batch_feature_engineering.py           streaming/structured_streaming_predict.py
        (Spark BATCH — dipakai untuk               (Spark STRUCTURED STREAMING —
         menyiapkan data training historis)          scoring stream baru secara real-time)
                    │
                    ▼
        training/train_model.py
        (Linear Regression & Isotonic Regression, Spark MLlib)
                    │
                    ▼
             models/lr_model, models/iso_model
                    │
                    └────────────► dipakai oleh streaming/structured_streaming_predict.py
```

Alurnya:
1. **Scraping (streaming ingestion):** `twitch_scraper.py` polling API Twitch
   tiap 1 menit, menuliskan snapshot semua stream yang lagi live (viewer count,
   game, tags, language, started_at) sebagai baris JSON baru.
2. **Batch feature engineering (historis, untuk training):** setelah cukup
   banyak data terkumpul (idealnya beberapa hari), `batch_feature_engineering.py`
   membangun tabel training: fitur dari 10 menit pertama tiap stream + label
   viewer_count pada menit ke-60.
3. **Training:** `train_model.py` melatih Linear Regression dan Isotonic
   Regression (Spark MLlib), evaluasi RMSE/MAE/R², simpan model terbaik.
4. **Real-time scoring (Structured Streaming):** `structured_streaming_predict.py`
   membaca file baru yang terus muncul di `data/raw/` sebagai streaming
   DataFrame, mengagregasi per stream dengan stateful watermark, lalu
   menerapkan model untuk memprediksi viewer count di menit ke-60 dan
   menandai `will_pass_threshold`.

## Kenapa Linear/Isotonic Regression?
- **Linear Regression**: baseline, gampang diinterpretasi (koefisien per
  fitur, misal growth_rate_per_min).
- **Isotonic Regression**: menangkap hubungan monoton antara growth rate awal
  dan viewer count akhir (makin cepat naik di awal, makin tinggi hasil akhir),
  tanpa perlu asumsi linear yang kaku.

Target akhirnya dikonversi jadi keputusan biner "akan menembus threshold X
viewers dalam 1 jam?" dengan cara membandingkan hasil prediksi regresi
terhadap threshold — tanpa perlu classifier terpisah.

## Setup

```bash
pip install pyspark==3.5.1 requests python-dotenv --break-system-packages
```

Buat aplikasi Twitch developer di https://dev.twitch.tv/console/apps untuk
dapat `CLIENT_ID` dan `CLIENT_SECRET`, lalu isi file `.env`:

```
TWITCH_CLIENT_ID=xxxx
TWITCH_CLIENT_SECRET=xxxx
```

## Menjalankan

1. **Mulai scraping** (biarkan jalan lama, idealnya berhari-hari, biar dataset
   historis cukup untuk training dan sekaligus jadi sumber streaming live):
   ```bash
   python scraper/twitch_scraper.py
   ```
   Tidak ada API key / mau coba dulu tanpa scraping asli? Pakai data sintetis:
   ```bash
   python data_gen/generate_synthetic_data.py
   ```
   (menghasilkan pola data yang realistis: stream dengan growth rate tinggi
   di awal cenderung berakhir dengan viewer count tinggi, plus noise dan
   beberapa game/kategori populer.)

2. **Bangun dataset training dari data historis:**
   ```bash
   spark-submit etl/batch_feature_engineering.py
   ```
   Output: `data/training_dataset.parquet`

3. **Latih model:**
   ```bash
   spark-submit training/train_model.py
   ```
   Output: `models/lr_model/`, `models/iso_model/`, metrik dicetak di console.

4. **Jalankan scoring real-time (Structured Streaming):**
   ```bash
   spark-submit streaming/structured_streaming_predict.py
   ```
   Selama `scraper/twitch_scraper.py` (atau generator) masih menulis file baru
   ke `data/raw/`, job ini akan terus memproses micro-batch baru dan mencetak
   prediksi ke console (bisa diarahkan ke sink lain: Kafka, Delta, database).

## Fitur yang dipakai

| Fitur | Deskripsi |
|---|---|
| `game_name` (encoded) | kategori/game yang dimainkan |
| `language` (encoded) | bahasa siaran |
| `num_tags` | jumlah tag pada stream |
| `has_popular_tag` | apakah punya tag dari daftar tag populer (ESport, Speedrun, dll) |
| `viewer_count_t0` | viewer count di awal window pengamatan (menit ke-0) |
| `viewer_count_t10` | viewer count di menit ke-10 |
| `growth_rate_per_min` | (viewer_count_t10 - viewer_count_t0) / 10 |
| `growth_ratio` | viewer_count_t10 / (viewer_count_t0 + 1) |

Label: `viewer_count_t60` (regresi) → dibandingkan dengan `THRESHOLD` untuk
menghasilkan `will_pass_threshold`.

## Deploy ke Streamlit (versi ringan, tanpa PySpark)

Pipeline PySpark di atas **tidak cocok** dijalankan langsung di Streamlit
Community Cloud: filesystem-nya ephemeral (reset tiap redeploy/sleep), tidak
ada proses background jangka panjang, dan Spark/JVM terlalu berat untuk
RAM 1GB free tier. Karena itu ada folder `streamlit_deploy/` — versi paralel
yang memakai pandas + scikit-learn biasa (tanpa JVM), dengan data & model
disimpan **di repo GitHub** (bukan disk lokal Streamlit) supaya tidak hilang
tiap redeploy.

```
.github/workflows/scrape.yml     ─ cron tiap 15 menit: scraping -> commit data/streams_log.csv
.github/workflows/retrain.yml    ─ cron harian: retrain -> commit models_light/
streamlit_deploy/
  ├── config_light.py            ─ path & parameter (sama konsepnya dgn config.py)
  ├── features.py                ─ feature engineering pandas (dipakai training & inference, SAMA persis)
  ├── scraper_gha.py             ─ scraper single-shot untuk GitHub Actions (bukan loop tak berhenti)
  ├── retrain_gha.py             ─ retrain scikit-learn (Linear + Isotonic Regression)
  ├── app.py                     ─ Streamlit app
  └── requirements.txt
```

### Langkah setup

1. Push project ini ke repo GitHub.
2. Di **Settings → Secrets and variables → Actions**, tambahkan
   `TWITCH_CLIENT_ID` dan `TWITCH_CLIENT_SECRET`.
3. Di **Settings → Actions → General**, pastikan "Read and write permissions"
   aktif untuk `GITHUB_TOKEN` (dibutuhkan supaya workflow bisa `git push`).
4. Trigger `scrape.yml` manual sekali (tab Actions → Run workflow) untuk
   mengisi `data/streams_log.csv` awal, tunggu beberapa jam biar ada beberapa
   stream yang datanya sampai menit ke-60, lalu trigger `retrain.yml` manual
   sekali untuk menghasilkan `models_light/`.
5. Deploy ke share.streamlit.io: pilih repo ini, main file `streamlit_deploy/app.py`.
6. Di pengaturan app Streamlit → **Secrets**, isi juga:
   ```toml
   TWITCH_CLIENT_ID = "xxxx"
   TWITCH_CLIENT_SECRET = "xxxx"
   ```

### Apa yang membuat versi ini tidak gampang "rusak" (dibanding project kurs dollar kamu)

| Masalah umum | Cara diatasi di sini |
|---|---|
| Data hilang tiap redeploy | Data & model disimpan **di repo Git** (`data/streams_log.csv`, `models_light/`), bukan di disk Streamlit |
| Satu error API bikin seluruh app crash | Semua panggilan API luar dibungkus `try/except`, fallback ke data historis kalau gagal |
| Fetch berlebihan / kena rate limit | `st.cache_data(ttl=...)` — live streams di-cache 60 detik, data historis 5 menit |
| Retrain otomatis menghasilkan model rusak saat data kurang | `retrain_gha.py` **skip** retraining kalau baris training kurang dari batas minimum, model lama tetap dipakai |
| File model korup kalau proses mati saat menulis | Model ditulis ke file `.tmp` dulu, baru di-rename (atomic) |
| 2 scraping run bertabrakan saat commit | `concurrency` group di workflow + `git pull --rebase` sebelum push |
| Log data membengkak tanpa batas | `LOG_RETENTION_DAYS` — baris lebih tua dari 14 hari otomatis dibuang tiap scrape |
| Training & inference diam-diam beda logika (bug klasik) | `features.py` satu-satunya sumber logika, dipakai baik oleh `retrain_gha.py` maupun `app.py` |

Prinsip yang sama ini bisa langsung kamu pakai untuk project kurs dollar:
pisahkan "ambil data" (scheduled job terpisah, commit ke repo/DB) dari
"tampilkan data" (Streamlit app yang cuma baca, dengan cache + fallback),
supaya app-nya sendiri tidak pernah menyentuh API luar tanpa jaring pengaman.

## Kalau requirement mengharuskan PySpark ada di app yang dideploy

Kalau kamu **wajib** pakai PySpark (misal syarat tugas kuliah/rubrik
penilaian), bukan cuma di pipeline offline, ada folder `spark_deploy/` —
Spark MLlib asli (bukan scikit-learn), didesain supaya tetap bisa dideploy:

```
packages.txt                            ─ (di root repo) suruh Streamlit Cloud install Java
.github/workflows/train_spark.yml       ─ setup Java + PySpark, ETL & training pakai Spark MLlib
spark_deploy/
  ├── config_spark.py                   ─ path model + SPARK_LOCAL_CONF (resource diminimalkan)
  ├── etl_train_spark.py                ─ ETL & training PySpark asli, baca data/streams_log.csv
  ├── app_spark.py                      ─ Streamlit app, menjalankan Spark session live untuk scoring
  └── requirements.txt                  ─ termasuk pyspark
```

Cara kerjanya: `data/streams_log.csv` tetap diisi oleh `scraper_gha.py`
(single-shot, ringan, cocok untuk GitHub Actions). Yang beda dari versi
sklearn: **training** (`etl_train_spark.py`) dan **scoring di dalam app**
(`app_spark.py`) benar-benar menjalankan Spark (`SparkSession`, `PipelineModel`,
`LinearRegressionModel`, `IsotonicRegressionModel`) — jadi PySpark betulan
dipakai di produksi, bukan cuma untuk latihan/skripsi lalu diganti sklearn
diam-diam.

Setup tambahan dibanding versi sklearn:
1. `packages.txt` harus ada di **root repo** (bukan di dalam `spark_deploy/`) —
   ini instruksi khusus Streamlit Community Cloud untuk apt-install paket
   sistem, di sini dipakai untuk install Java.
2. Deploy app dengan main file `spark_deploy/app_spark.py` (bukan
   `streamlit_deploy/app.py`).
3. Trigger `.github/workflows/train_spark.yml` manual sekali setelah data
   cukup, untuk menghasilkan `models_spark/`.

### Trade-off jujur

Spark session di dalam app di-cache (`st.cache_resource`) supaya cuma dibuat
sekali, tapi tetap ada risiko nyata:

| Risiko | Penjelasan |
|---|---|
| Cold start lambat | Inisialisasi JVM + Spark session bisa makan 10–30 detik di request pertama |
| RAM mepet | Streamlit Community Cloud free tier ±1GB; JVM + driver Python bisa dekat batas, apalagi kalau traffic ramai |
| Kalau tetap OOM/crash | Pindah hosting ke **Hugging Face Spaces** (template Streamlit, CPU basic free tier dapat ±16GB RAM) — kode tidak perlu diubah, tinggal ganti platform |

Kalau requirement kampus/rubrik cuma minta "project menggunakan PySpark"
(bukan spesifik "PySpark harus jalan di app yang dideploy"), pakai versi
`streamlit_deploy/` (sklearn) lebih aman untuk demo publik — PySpark tetap
jadi mesin utama ETL, feature engineering, dan training (`etl/`, `training/`,
`streaming/` di root project), sementara app cuma serving read-only. Kedua
versi ada di project ini, tinggal pilih sesuai kebutuhan.

## Catatan tentang skala data
Kaggle tidak dipakai di sini — semua data berasal dari scraping API resmi
Twitch (biasa dilakukan riset & hobi project, sesuai Developer Agreement
Twitch, rate limit dihormati lewat delay antar-poll). Jika mau kombinasi,
dataset historis Kaggle (mis. "Twitch Streams Dataset") bisa dipakai untuk
mem-bootstrap fase training sebelum data scraping sendiri cukup banyak —
tinggal disesuaikan skema kolomnya di `etl/batch_feature_engineering.py`.
