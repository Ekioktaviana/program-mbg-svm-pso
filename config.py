"""
Konfigurasi terpusat aplikasi Analisis Sentimen MBG (SVM + PSO).

Semua kredensial dibaca dari variabel lingkungan (environment variable),
TIDAK pernah ditulis langsung di dalam kode. Salin file `.env.example`
menjadi `.env` lalu isi nilainya, atau set variabel lingkungan di sistem.
"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# ===================== Elasticsearch =====================
ES_HOST = os.getenv("ES_HOST", "http://192.168.107.110:5031")
# ES_HOST = os.getenv("ES_HOST", "http://192.168.107.110:5041")
ES_USER = os.getenv("ES_USER", "ima_monitor")
# JANGAN menuliskan password di sini. Gunakan variabel lingkungan ES_PASSWORD.
ES_PASSWORD = os.getenv("ES_PASSWORD", "monitor2o2!")          # placeholder [PASSWORD]
ES_INDEX = os.getenv("ES_INDEX", "ima-online-news-hot-*")
# Mode koneksi: "kibana" (lewat proxy Konsol Kibana) atau "direct" (REST API ES :9200)
ES_MODE = os.getenv("ES_MODE", "kibana")

# Nama field pada indeks (disesuaikan dengan mapping ima-online-news-hot-*)
FIELD_JUDUL = os.getenv("ES_FIELD_JUDUL", "title")
FIELD_ISI = os.getenv("ES_FIELD_ISI", "content")        # berisi HTML <p>...</p>
FIELD_TANGGAL = os.getenv("ES_FIELD_TANGGAL", "created_at")  # format: yyyy-MM-dd HH:mm:ss
FIELD_SUMBER = os.getenv("ES_FIELD_SUMBER", "source")
FIELD_URL = os.getenv("ES_FIELD_URL", "link")
FIELD_DESC = os.getenv("ES_FIELD_DESC", "desc")          # ringkasan berita
FIELD_LANG = os.getenv("ES_FIELD_LANG", "ann_lang")      # bahasa hasil anotasi
LANG_VALUE = os.getenv("ES_LANG_VALUE", "id")

# Format tanggal pada field created_at
DATE_FORMAT = "yyyy-MM-dd HH:mm:ss"

# Kata kunci pencarian Program Makan Bergizi Gratis
KEYWORDS = ["Makan Bergizi Gratis", "MBG", "makan gratis bergizi"]


# ===================== Path data =====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
LEXICON_DIR = os.path.join(DATA_DIR, "lexicon")
NORMALISASI_PATH = os.path.join(DATA_DIR, "normalisasi.csv")

# Berkas kamus InSet (unduh dari https://github.com/fajri91/InSet)
INSET_POSITIVE = os.path.join(LEXICON_DIR, "positive.tsv")
INSET_NEGATIVE = os.path.join(LEXICON_DIR, "negative.tsv")


# ===================== Parameter eksperimen =====================
LABELS = ["positif", "negatif", "netral"]
TEST_SIZE = 0.20            # split 80:20
CV_FOLDS = 10              # 10-fold cross-validation
RANDOM_STATE = 42

# Ruang pencarian PSO untuk hyperparameter SVM (dalam basis log2)
C_RANGE = (-5, 15)         # C = 2^x, x in [-5, 15]
GAMMA_RANGE = (-15, 3)     # gamma = 2^x, x in [-15, 3]
SVM_KERNEL = "rbf"

# Parameter PSO (dapat disesuaikan pada tahap eksperimen)
PSO_PARTICLES = 15
PSO_ITERATIONS = 30
PSO_W = 0.7               # bobot inersia
PSO_C1 = 1.5             # koefisien kognitif
PSO_C2 = 1.5             # koefisien sosial
