"""
Modul persistensi berbasis SQLite (satu file: data/skripsi.db).

Tujuan: menyimpan hasil tiap tahap (crawl -> preprocessing -> pelabelan ->
pemodelan) agar tidak hilang saat aplikasi di-restart. Skema mengikuti
rancangan basis data relasional pada Bab III.

Tabel:
  - berita   : data mentah + teks_bersih + skor_sentimen + label
  - model    : metadata model terlatih (jenis, C, gamma, kernel, path .joblib)
  - evaluasi : metrik hasil evaluasi tiap model (accuracy, precision, recall, f1)
"""
from __future__ import annotations
import os, sqlite3, hashlib, json, datetime
import pandas as pd
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

DB_PATH = os.path.join(config.DATA_DIR, "skripsi.db")


def _conn():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with _conn() as con:
        con.executescript(
            """
            CREATE TABLE IF NOT EXISTS berita (
                id TEXT PRIMARY KEY,
                judul TEXT, isi TEXT, sumber TEXT, tanggal TEXT, url TEXT,
                teks_bersih TEXT, skor_sentimen REAL, label TEXT, updated_at TEXT
            );
            CREATE TABLE IF NOT EXISTS model (
                id_model INTEGER PRIMARY KEY AUTOINCREMENT,
                jenis TEXT, parameter_C REAL, parameter_gamma REAL, kernel TEXT,
                path_model TEXT, dibuat TEXT
            );
            CREATE TABLE IF NOT EXISTS evaluasi (
                id_eval INTEGER PRIMARY KEY AUTOINCREMENT,
                id_model INTEGER, accuracy REAL, "precision" REAL, recall REAL,
                f1 REAL, confusion TEXT, dibuat TEXT,
                FOREIGN KEY (id_model) REFERENCES model(id_model)
            );
            """
        )


def rid(url, judul="", tanggal="") -> str:
    """ID stabil sebuah berita: dari URL bila ada, jika tidak dari judul+tanggal."""
    key = (str(url) or "").strip() or f"{judul}|{tanggal}"
    return hashlib.md5(key.encode("utf-8")).hexdigest()


def _id_of(row):
    if "id" in row and pd.notna(row["id"]) and str(row["id"]).strip():
        return str(row["id"])
    return rid(row.get("url", ""), row.get("judul", ""), row.get("tanggal", ""))


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---------------------------- BERITA ----------------------------
def simpan_berita(df: pd.DataFrame) -> int:
    """Upsert data mentah. Tidak menimpa teks_bersih/label yang sudah ada."""
    if df is None or df.empty:
        return 0
    now = _now()
    n = 0
    with _conn() as con:
        for _, r in df.iterrows():
            i = _id_of(r)
            con.execute(
                """INSERT INTO berita (id, judul, isi, sumber, tanggal, url, updated_at)
                   VALUES (?,?,?,?,?,?,?)
                   ON CONFLICT(id) DO UPDATE SET
                     judul=excluded.judul, isi=excluded.isi, sumber=excluded.sumber,
                     tanggal=excluded.tanggal, url=excluded.url, updated_at=excluded.updated_at""",
                (i, r.get("judul", ""), r.get("isi", ""), r.get("sumber", ""),
                 r.get("tanggal", ""), r.get("url", ""), now),
            )
            n += 1
    return n


def muat_berita() -> pd.DataFrame:
    with _conn() as con:
        return pd.read_sql_query("SELECT * FROM berita", con)


def jumlah_berita() -> int:
    with _conn() as con:
        return con.execute("SELECT COUNT(*) FROM berita").fetchone()[0]


def kosongkan_berita():
    with _conn() as con:
        con.execute("DELETE FROM berita")


def simpan_preprocessing(df: pd.DataFrame):
    with _conn() as con:
        for _, r in df.iterrows():
            con.execute("UPDATE berita SET teks_bersih=? WHERE id=?",
                        (r.get("teks_bersih", ""), _id_of(r)))


def simpan_label(df: pd.DataFrame):
    with _conn() as con:
        for _, r in df.iterrows():
            skor = r.get("skor_sentimen")
            try:
                skor = float(skor)
            except (TypeError, ValueError):
                skor = None
            con.execute("UPDATE berita SET skor_sentimen=?, label=? WHERE id=?",
                        (skor, r.get("label"), _id_of(r)))


# ---------------------------- MODEL & EVALUASI ----------------------------
def simpan_model(jenis, C=None, gamma=None, kernel="rbf", path_model="") -> int:
    with _conn() as con:
        cur = con.execute(
            """INSERT INTO model (jenis, parameter_C, parameter_gamma, kernel, path_model, dibuat)
               VALUES (?,?,?,?,?,?)""",
            (jenis, C, gamma, kernel, path_model, _now()))
        return cur.lastrowid


def simpan_evaluasi(id_model, metrik: dict, confusion=None):
    with _conn() as con:
        con.execute(
            """INSERT INTO evaluasi (id_model, accuracy, "precision", recall, f1, confusion, dibuat)
               VALUES (?,?,?,?,?,?,?)""",
            (id_model, metrik.get("accuracy"), metrik.get("precision"),
             metrik.get("recall"), metrik.get("f1"),
             json.dumps(confusion.tolist() if hasattr(confusion, "tolist") else confusion),
             _now()))


def riwayat_evaluasi() -> pd.DataFrame:
    with _conn() as con:
        return pd.read_sql_query(
            """SELECT m.id_model, m.jenis, m.parameter_C, m.parameter_gamma, m.kernel,
                      e.accuracy, e."precision", e.recall, e.f1, e.dibuat
               FROM evaluasi e JOIN model m ON m.id_model = e.id_model
               ORDER BY e.id_eval DESC""", con)
