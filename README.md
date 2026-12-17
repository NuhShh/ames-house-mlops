# Ames House Price — End-to-End MLOps with Docker, MLflow, FastAPI, Prometheus & Grafana

Sistem MLOps end-to-end untuk prediksi harga jual rumah (**Ames Housing / Kaggle House Prices — Advanced Regression Techniques**). Proyek ini mengubah eksperimen model tabular menjadi layanan produksi yang dapat direproduksi dengan satu perintah, menolak model di bawah standar mutu (*quality gate*), mengelola versi dan *rollback* instan via **MLflow Model Registry**, melayani prediksi via **FastAPI** di dalam **Docker Compose**, serta memantau performa & *data drift* secara real-time melalui **structured JSON logging**, **Prometheus**, **Grafana**, dan **PSI + KS/Chi-Square drift report**.

---

## 1. Tujuan Model, Dataset, Metrik & Keputusan Quality Gate

### Dataset
- **Nama & Sumber**: *Ames Housing Dataset* (Dean De Cock, 2011) — identik dengan dataset kompetisi Kaggle **House Prices: Advanced Regression Techniques** (1.460 rumah, 80 fitur + target `SalePrice`), diunduh otomatis dan deterministik via OpenML (`house_prices`, version `1`) oleh [`scripts/prepare_data.py`](scripts/prepare_data.py) tanpa memerlukan kredensial Kaggle.
- **Lisensi**: Public Domain / CC0.
- **Privasi Data (Bebas PII)**: Dataset hanya berisi atribut fisik properti dan kawasan lingkungan (`neighborhood`). Tidak ada kolom identitas pribadi (nama, email, nomor HP, NIK, maupun alamat jalan lengkap) di dataset maupun log aplikasi.
- **Fitur yang digunakan (9 fitur, 7 numerik + 2 kategorikal)**:
  `overall_qual`, `gr_liv_area`, `total_bsmt_sf`, `garage_cars`, `full_bath`, `year_built`, `lot_area`, `neighborhood` (25 kawasan valid), `bldg_type` (5 tipe bangunan valid). Target: `sale_price` (USD).
- **Model & Anti Training-Serving Skew**: Seluruh prapemrosesan (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")`) dan estimator (`RandomForestRegressor`) dibungkus dalam **satu `sklearn.Pipeline`** dan disimpan sebagai satu artefak model (format aman `skops`) di MLflow Registry.

### Metrik & Alasan Batas Quality Gate (`max_mae: $25,000`)
- **Metrik utama**: **MAE (Mean Absolute Error)** dalam USD — paling mudah diinterpretasikan langsung oleh tim bisnis properti (rata-rata selisih estimasi harga dalam dolar), didampingi **RMSE**, **R²**, dan **MAPE (%)**.
- **Justifikasi batas `$25,000`** (`config.yaml`):
  - Baseline naif (`DummyRegressor(strategy="mean")`) menghasilkan **MAE `$57,249`** (R² `-0.003`, MAPE `34.5%`).
  - Model pohon dangkal yang sengaja *underfit* (`--max-depth 2`) menghasilkan **MAE `$30,113`** (R² `0.674`).
  - Batas **`max_mae = $25,000`** (~15% dari median harga rumah Ames `$163,000`) mewajibkan model menurunkan error lebih dari **55%** dibanding baseline naif.
  - Model yang melewati batas ini melempar `QualityGateError` (`raise`, bukan sekadar `print`), sehingga status run tercatat **`FAILED`** di MLflow dan **tidak pernah didaftarkan** ke Model Registry.

---

## 2. Arsitektur Sistem & Daftar Port

```mermaid
flowchart LR
  D["scripts/prepare_data.py<br/><small>Ames Housing (OpenML)</small>"] --> T["src/train.py<br/><small>validasi + Pipeline + Quality Gate</small>"]
  T -->|params, metrics, tags + register| M["MLflow Server<br/><small>Tracking + Model Registry :5001</small>"]
  O["scripts/promote.py & rollback.py"] -->|pindah alias @champion + POST /admin/reload| M
  O -->|X-Admin-Token| A
  M -->|load models:/ames-house-price@champion| A["FastAPI Service<br/><small>serving + /metrics + JSON logs :8000</small>"]
  C["scripts/traffic.py / Client"] -->|POST /predict| A
  P["Prometheus<br/><small>scrape 5s + alerts.yml :9090</small>"] -->|pull GET /metrics| A
  G["Grafana<br/><small>provisioned dashboard :3000</small>"] -->|PromQL query| P
  A -->|stdout 1-line JSON| L["docker compose logs api"]
  L --> R["scripts/drift_report.py<br/><small>PSI + KS/Chi²</small>"]
  R -->|exit 1 -> trigger| S["scripts/scheduled_retrain.py<br/><small>cron / Task Scheduler</small>"]
```

### Daftar Port

| Service | Alamat Lokal | Fungsi | Override via `.env` |
|---|---|---|---|
| **FastAPI (API)** | `http://127.0.0.1:8000/docs` | Endpoint `/health`, `/predict`, `/metrics`, `/admin/reload` | `API_PORT` |
| **MLflow UI** | `http://127.0.0.1:5001` | Experiment Tracking & Model Registry | `MLFLOW_PORT` |
| **Prometheus** | `http://127.0.0.1:9090/alerts` | Scraping `/metrics` tiap 5s & evaluasi alert | `PROMETHEUS_PORT` |
| **Grafana** | `http://127.0.0.1:3000/d/ames-house` | Dashboard monitoring ter-provision (read-only tanpa login; `admin`/`admin` untuk edit) | `GRAFANA_PORT`, `GRAFANA_ADMIN_PASSWORD` |

> **Catatan**: Semua port di-bind ke `127.0.0.1` demi keamanan jaringan lokal. Jika aplikasi lain di laptop memakai port `3000` (mis. Next.js di IPv6 `[::1]:3000`), buka Grafana langsung lewat `http://127.0.0.1:3000/d/ames-house` atau ubah `GRAFANA_PORT` di `.env`.

---

## 3. Struktur Repository

```text
ames-house-mlops/
├── README.md                  # Dokumentasi lengkap, keputusan desain, dan bukti screenshot
├── requirements.txt           # Dependency terkunci (==), satu file untuk training & serving
├── config.yaml                # Pusat konfigurasi path, split, hyperparameter, quality gate, MLflow URI
├── .env.example               # Template variabel lingkungan (.env asli tidak di-commit)
├── .gitignore                 # Mengecualikan .venv, .env, data/*.csv, logs/*, mlruns/
├── .dockerignore              # Menjaga Docker image tetap ramping dan bersih dari data/rahasia
├── Dockerfile                 # Multi-stage python:3.11-slim (tanpa file model di dalam image)
├── docker-compose.yml         # 4 service inti (mlflow, api, prometheus, grafana) + profil trainer
├── src/
│   ├── config.py              # Loader config.yaml + override environment variable
│   ├── data.py                # Load CSV, 5 cek validasi domain/skema, split deterministik, SHA-256 hash
│   ├── evaluate.py            # Metrik regresi (MAE, RMSE, R², MAPE) + QualityGateError
│   ├── registry.py            # Helper alias MLflow Registry & hot-reload API (support X-Admin-Token)
│   └── train.py               # Orkestrasi pipeline end-to-end (python -m src.train)
├── app/
│   ├── schemas.py             # Validasi input/output Pydantic v2 (9 fitur Ames Housing)
│   ├── model_loader.py        # Muat model @champion dari MLflow Registry + ModelStore thread-safe
│   ├── logging_config.py      # Structured JSON logging (1 baris JSON per request, tanpa PII)
│   ├── metrics.py             # Counter, Histogram, Gauge Prometheus
│   └── main.py                # FastAPI endpoints (/health, /predict, /metrics, /admin/reload)
├── scripts/
│   ├── prepare_data.py        # Unduh Ames Housing (OpenML) -> train.csv, live_normal.csv, live_drift.csv
│   ├── promote.py             # Bandingkan MAE @challenger vs @champion -> pindah alias + reload API
│   ├── rollback.py            # Rollback instan @champion -> @previous + reload API
│   ├── smoke_test.py          # Uji kesehatan /health, /predict (200 & 422), /metrics, dan auth token
│   ├── traffic.py             # Generator trafik produksi normal & drift (+ proporsi request 422)
│   ├── drift_report.py        # Laporan PSI + KS/Chi-Square (CSV maupun JSONL log API) + cek MAE
│   └── scheduled_retrain.py   # Bonus: orkestrasi retraining otomatis berbasis pemicu drift (cron-ready)
├── monitoring/
│   ├── prometheus/
│   │   ├── prometheus.yml     # Konfigurasi scrape 5s ke api:8000/metrics
│   │   └── alerts.yml         # Bonus: HighErrorRate5xx, SlowPredictLatencyP95, DriftGrLivArea
│   └── grafana/
│       ├── provisioning/      # Auto-provisioning datasource Prometheus & folder dashboard
│       └── dashboards/
│           └── ames-house.json # Dashboard Grafana 9 panel (version-controlled di Git)
└── docs/screenshots/          # Bukti screenshot UI & monitoring
```

---

## 4. Cara Menjalankan dari Nol

### Prasyarat
- **Docker Desktop** (Engine berjalan) + `docker compose`
- **Python 3.11** (64-bit) & **Git**

### Langkah 1 — Clone & Siapkan Virtual Environment

**Windows PowerShell:**
```powershell
git clone https://github.com/NuhShh/ames-house-mlops.git ames-house-mlops
cd ames-house-mlops
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/NuhShh/ames-house-mlops.git ames-house-mlops
cd ames-house-mlops
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

*(Opsional)* Salin `.env.example` ke `.env` jika ingin mengaktifkan proteksi `ADMIN_TOKEN` atau mengubah port:
```powershell
Copy-Item .env.example .env   # Windows PowerShell
# cp .env.example .env        # macOS / Linux
```

### Langkah 2 — Siapkan Dataset & Nyalakan Stack Docker

```bash
python scripts/prepare_data.py
docker compose up -d --build
docker compose ps
```
Pastikan keempat container (`mlflow`, `api`, `prometheus`, `grafana`) berstatus **Up**. Sebelum model pertama dilatih, `GET http://127.0.0.1:8000/health` akan merespons `status: "degraded"` (perilaku disengaja agar service tidak crash).

### Langkah 3 — Latih Model (Lolos & Ditolak Quality Gate)

```bash
# 1. Baseline (lolos gate -> terdaftar v1 @champion & @challenger)
python -m src.train

# 2. Model dangkal (ditolak quality gate -> run FAILED, tidak terdaftar)
python -m src.train --max-depth 2

# 3. Reload API & jalankan smoke test pada v1
curl -X POST http://127.0.0.1:8000/admin/reload
python scripts/smoke_test.py --expect-version 1
```

### Langkah 4 — Latih Versi 2, Promote & Rollback

```bash
# 4. Latih kandidat v2 yang lebih akurat
python -m src.train --n-estimators 300 --max-features 0.5

# 5. Promosikan v2 -> @champion (v1 otomatis jadi @previous, API reload otomatis)
python scripts/promote.py
python scripts/smoke_test.py --expect-version 2

# 6. Simulasi trafik normal pada v2 (termasuk 5% input rusak -> 422)
python scripts/traffic.py --scenario live --n 200 --rate 25 --invalid 0.05

# 7. Rollback instan ke v1 tanpa rebuild Docker image
python scripts/rollback.py --reason "latihan rollback pasca-deploy"
python scripts/smoke_test.py --expect-version 1
```

### Langkah 5 — Simulasi Drift, Monitoring Grafana & Laporan Drift

```bash
# 8. Kirim trafik normal lalu trafik drift ke v1
python scripts/traffic.py --scenario live  --n 100 --rate 20 --invalid 0.05
python scripts/traffic.py --scenario drift --n 360 --rate 6

# 9. Lihat contoh log JSON terstruktur dari container API
docker compose logs api --no-log-prefix --tail 3

# 10. Jalankan laporan drift (normal vs drift, plus langsung dari log API)
python scripts/drift_report.py --current data/live_normal.csv
python scripts/drift_report.py --current data/live_drift.csv

docker compose logs api --no-log-prefix > logs/api.jsonl
python scripts/drift_report.py --current logs/api.jsonl --no-model
```

> **Alternatif tanpa Python lokal**: Seluruh perintah `python ...` dapat dijalankan di dalam container memakai profil `tools`:
> `docker compose run --rm trainer python -m src.train`

---

## 5. Bukti Verifikasi & Screenshot

### 5.1 Training Pipeline: Lolos vs Ditolak Quality Gate + MLflow Experiments
- `python -m src.train`: **`MAE $20,274 | RMSE $31,974 | R2 0.852 | MAPE 11.9%`** → `[GATE LOLOS]` → terdaftar `ames-house-price v1` (`@champion`, `@challenger`), exit code `0`.
- `python -m src.train --max-depth 2`: **`MAE $30,113 | RMSE $47,424 | R2 0.674 | MAPE 18.0%`** → `[GATE GAGAL] MAE $30,113 melebihi batas $25,000` → status MLflow **`FAILED`**, tidak masuk registry, exit code `1`.
- `python -m src.train --n-estimators 300 --max-features 0.5`: **`MAE $19,234 | RMSE $30,128 | R2 0.868 | MAPE 11.3%`** → `[GATE LOLOS]` → terdaftar `ames-house-price v2` (`@challenger`), exit code `0`.

![MLflow Experiments — Run FINISHED & FAILED](docs/screenshots/mlflow-experiments.png)

### 5.2 MLflow Model Registry (≥ 2 Versi & Alias `@champion`, `@challenger`, `@previous`)
Registry mencatat kedua versi model beserta alias aktif dan tag audit (`promoted_at`, `promotion_reason`, `rolled_back_at`, `rollback_reason`):

![MLflow Model Registry](docs/screenshots/mlflow-registry.png)

### 5.3 Promote, Rollback & Smoke Test
```text
# Promote v1 -> v2
Champion  v1: MAE $20,274
Kandidat  v2: MAE $19,234
[OK] @champion: v1 -> v2

Registry 'ames-house-price':
  v1   MAE $20,274    @previous
  v2   MAE $19,234    @challenger @champion
[OK] API sekarang melayani v2  (cek: http://localhost:8000/health)

# GET /health setelah promote
{"status":"ok","model_name":"ames-house-price","model_alias":"champion","model_version":"2","run_id":"ad3ed838bb3c460d9fb3ea7669370894","detail":null}

# Rollback v2 -> v1
[OK] ROLLBACK @champion: v2 -> v1

Registry 'ames-house-price':
  v1   MAE $20,274    @champion
  v2   MAE $19,234    @challenger @previous
[OK] API sekarang melayani v1  (cek: http://localhost:8000/health)

# Smoke test setelah rollback
[OK] GET /health -> 200
[OK] Model @champion sudah dimuat (version=1, status=ok, detail=None)
[OK] Melayani versi v1
[OK] POST /predict valid -> 200 & harga wajar -> 200 {"sale_price_usd":200195,"model_version":"1","request_id":"30fe6e43a64e","latency_ms":38.79}
[OK] POST /predict neighborhood tidak dikenal -> 422 -> 422
[OK] GET /metrics berisi predictions_total & input_gr_liv_area_sqft
SMOKE TEST LULUS
```

### 5.4 Contoh Structured JSON Log (`docker compose logs api --no-log-prefix --tail 3`)
```json
{"ts": "2026-12-17T09:50:59.696+00:00", "level": "INFO", "logger": "api", "event": "model_reloaded", "old_version": "2", "new_version": "1"}
{"ts": "2026-12-17T09:51:06.301+00:00", "level": "INFO", "logger": "api", "event": "prediction", "request_id": "30fe6e43a64e", "model_version": "1", "features": {"overall_qual": 7, "gr_liv_area": 1710, "total_bsmt_sf": 856, "garage_cars": 2, "full_bath": 2, "year_built": 2003, "lot_area": 8450, "neighborhood": "CollgCr", "bldg_type": "1Fam"}, "prediction": 200195, "latency_ms": 38.79}
{"ts": "2026-12-17T09:51:08.377+00:00", "level": "WARNING", "logger": "api", "event": "request_failed", "endpoint": "/predict", "status": 422}
```

### 5.5 Dashboard Grafana (Ter-provision dari `monitoring/grafana/dashboards/ames-house.json`)
Menampilkan 9 panel aktif: **Model Aktif (`v1`)**, **Total Prediksi**, **Error Rate 5xx (`0.0%`)**, **Latency p95 (`49.0 ms`)**, **Request Rate per status HTTP (`200` vs `422`)**, **Latency p50 vs p95**, **Distribusi Harga Prediksi (USD)**, **Drift Watch `gr_liv_area`** (melewati ambang merah `1.850 sqft` dibanding rata-rata training `1.506,9 sqft`), dan **Prediksi per Versi Model** (transisi trafik `v2` → `v1`).

![Grafana Dashboard — Stat Cards, Request Rate, Latency](docs/screenshots/grafana-overview.png)

![Grafana Dashboard — Distribusi Prediksi, Drift Watch, dan Transisi Versi Model](docs/screenshots/grafana-drift-versions.png)

### 5.6 Bonus: Prometheus Alerts (`monitoring/prometheus/alerts.yml`)
Saat trafik drift dikirim, rata-rata `gr_liv_area` naik ke `~2.329 sqft` (> `1.850 sqft` selama ≥ 30 detik), sehingga aturan **`DriftGrLivArea`** berubah ke status **`FIRING`**:

![Prometheus Alerts — DriftGrLivArea Firing](docs/screenshots/prometheus-alerts.png)

### 5.7 Laporan Data Drift (`scripts/drift_report.py`): Normal vs Drift

**Cara pembuatan data drift ([`scripts/prepare_data.py`](scripts/prepare_data.py)):**
Dataset Ames Housing (1.460 rumah) dibagi deterministik (`seed=47`) menjadi 80% `train.csv` (1.168 rumah) dan 20% `live_normal.csv` (292 rumah holdout asli dari distribusi yang sama). Untuk mensimulasikan pergeseran pasar properti baru (`live_drift.csv`, 300 rumah), 78% sampel diambil dari kawasan perumahan modern/premium (`NridgHt`, `NoRidge`, `Somerst`, `CollgCr`, `StoneBr`, `Timber`), luas ruang tinggal (`gr_liv_area`) diperbesar 22–48%, tahun bangun digeser lebih baru (+8 s.d. +20 tahun, maks 2010), kualitas naik +0/1, serta ditambahkan inflasi harga pasar **+18%** untuk mensimulasikan *concept drift*.

**Hasil pada data normal (`data/live_normal.csv`, exit code `0`):**
```text
fitur              rata-rata ref -> sekarang        p-value     PSI  status
----------------------------------------------------------------------------
overall_qual       6.1 -> 6.1 (+0%)                       1   0.006  AMAN
gr_liv_area        1506.9 -> 1549.8 (+3%)              0.27   0.051  AMAN
total_bsmt_sf      1051.8 -> 1079.9 (+3%)              0.82   0.024  AMAN
garage_cars        1.8 -> 1.8 (-0%)                       1   0.000  AMAN
full_bath          1.6 -> 1.6 (+2%)                       1   0.033  AMAN
year_built         1971.4 -> 1970.6 (-0%)              0.65   0.023  AMAN
lot_area           10188.0 -> 11832.3 (+16%)           0.21   0.028  AMAN
neighborhood       (kategori: neighborhood)            0.89   0.071  AMAN
bldg_type          (kategori: bldg_type)              0.093   0.030  AMAN
----------------------------------------------------------------------------
Ringkasan: 0 fitur DRIFT, 0 WASPADA
MAE champion v1: test set $20,274 -> data ini $22,218 (1.10x)
```

**Hasil pada data drift (`data/live_drift.csv`, exit code `1`):**
```text
fitur              rata-rata ref -> sekarang        p-value     PSI  status
----------------------------------------------------------------------------
overall_qual       6.1 -> 7.7 (+25%)                3.6e-40   1.108  DRIFT
gr_liv_area        1506.9 -> 2280.5 (+51%)          4.6e-57   1.909  DRIFT
total_bsmt_sf      1051.8 -> 1554.1 (+48%)          2.4e-31   1.014  DRIFT
garage_cars        1.8 -> 2.2 (+26%)                6.3e-10   0.436  DRIFT
full_bath          1.6 -> 1.8 (+16%)                1.4e-07   0.176  WASPADA
year_built         1971.4 -> 1999.3 (+1%)          1.3e-104   3.131  DRIFT
lot_area           10188.0 -> 13616.4 (+34%)          3e-19   0.505  DRIFT
neighborhood       (kategori: neighborhood)         1.5e-41   1.272  DRIFT
bldg_type          (kategori: bldg_type)               0.02   0.052  WASPADA
----------------------------------------------------------------------------
Ringkasan: 7 fitur DRIFT, 2 WASPADA
MAE champion v1: test set $20,274 -> data ini $58,863 (2.90x)
```

**Interpretasi**:
- Pada `live_normal.csv`, seluruh 9 fitur memiliki `PSI < 0.10` dan `p-value > 0.05` (`0 DRIFT`, exit code `0`). MAE model v1 di data holdout nyata tetap konsisten (`$22,218`, `1.10x` test set).
- Pada `live_drift.csv`, 7 fitur melampaui ambang `PSI >= 0.25` (terkuat pada `year_built` `3.131`, `gr_liv_area` `1.909`, dan `neighborhood` `1.272`) dengan `p-value < 1e-9` (`exit code 1`). Dampak bisnisnya langsung terlihat: MAE champion v1 melonjak **2.90x** menjadi **`$58,863`** (bahkan lebih buruk dari Dummy baseline!). Ini membuktikan perlunya pemantauan fitur input (Lapisan 2) sebelum ground truth harga transaksi terlambat tiba berbulan-bulan kemudian.

---

## 6. Fitur Bonus yang Diimplementasikan

1. **Alert Prometheus yang bermakna (`monitoring/prometheus/alerts.yml`)**: `HighErrorRate5xx` (`severity: page`), `SlowPredictLatencyP95` (`severity: page`), dan `DriftGrLivArea` (`severity: ticket` — terbukti firing saat trafik drift).
2. **Proteksi Token Endpoint Admin (`ADMIN_TOKEN`)**: Jika variabel lingkungan `ADMIN_TOKEN` diisi (di `.env`), endpoint `POST /admin/reload` memverifikasi header `X-Admin-Token` secara *constant-time* (`hmac.compare_digest`) dan mengembalikan HTTP `401 Unauthorized` jika tidak cocok. `scripts/promote.py` dan `scripts/rollback.py` otomatis meneruskan token dari `ADMIN_TOKEN`.
3. **Retraining Terjadwal Berbasis Pemicu (`scripts/scheduled_retrain.py`)**: Menjalankan `drift_report.py` terlebih dahulu; jika tidak ada drift (`exit 0`), retraining dilewati agar hemat biaya komputasi. Jika drift terdeteksi (`exit 1`) atau `--force`, script memanggil pipeline `python -m src.train` yang sama persis lalu mengevaluasi promosi via `scripts/promote.py`.
   - Contoh cron (Linux/macOS, setiap Senin pukul 02.00):
     ```cron
     0 2 * * 1 cd /path/to/ames-house-mlops && .venv/bin/python scripts/scheduled_retrain.py --current data/live_drift.csv >> logs/retrain.log 2>&1
     ```

---

## 7. Apa yang Akan Saya Lakukan Jika Ini Produksi Sungguhan

Jika sistem ini dijalankan di lingkungan produksi sungguhan, saya akan memindahkan backend store MLflow dari SQLite lokal ke **PostgreSQL terkelola** dengan **S3/GCS artifact store** serta menambahkan autentikasi SSO/RBAC dan jaringan privat agar MLflow serta `/admin/reload` tidak pernah terekspos ke publik. Di sisi observabilitas, Prometheus akan dihubungkan ke **Alertmanager** (notifikasi *paging* PagerDuty untuk `5xx`/latency tinggi dan tiket Slack/Jira untuk drift) disertai **Loki/ELK** untuk agregasi log JSON terpusat dan penyimpanan jangka panjang. Untuk siklus data dan model, saya akan memasang **DVC** untuk *data versioning*, menjadwalkan pipeline retraining berbasis pemicu drift maupun kedatangan label transaksi baru menggunakan **Prefect/Airflow**, mengotomatiskan unit test + build + smoke test lewat **GitHub Actions CI/CD**, serta beralih dari *blue-green reload* penuh ke **canary deployment** (5% → 25% → 100% trafik) agar risiko regresi model di produksi selalu terukur dan terkendali.
