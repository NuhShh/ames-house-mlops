"""app/metrics.py — definisi metrik Prometheus (Counter, Histogram, Gauge)."""
from prometheus_client import Counter, Gauge, Histogram

# COUNTER: laju request & error rate
REQUESTS = Counter(
    "api_requests_total",
    "Jumlah total request HTTP",
    ["endpoint", "status"],
)
PREDICTIONS = Counter(
    "predictions_total",
    "Jumlah total prediksi sukses per versi model",
    ["model_version"],
)

# HISTOGRAM: persentil latency (p50/p95) dan distribusi fitur/prediksi
LATENCY = Histogram(
    "api_request_latency_seconds",
    "Latency request HTTP dalam detik",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICTED_PRICE = Histogram(
    "predicted_price_usd",
    "Sebaran prediksi harga jual rumah (USD)",
    buckets=(75_000, 120_000, 160_000, 200_000, 250_000, 320_000, 420_000, 600_000),
)
FEATURE_GR_LIV_AREA = Histogram(
    "input_gr_liv_area_sqft",
    "Sebaran fitur gr_liv_area di request live (pemantauan drift)",
    buckets=(800, 1100, 1400, 1700, 2000, 2400, 2900, 3500, 4500),
)

# GAUGE: versi model aktif yang sedang melayani trafik
MODEL_INFO = Gauge(
    "model_version_info",
    "Versi model dari MLflow Registry yang sedang melayani (nilai = 1)",
    ["version"],
)

# Inisialisasi seri /predict sejak awal agar panel error rate menampilkan 0%, bukan "No data"
for _status in ("200", "422", "500", "503"):
    REQUESTS.labels(endpoint="/predict", status=_status)
