"""
Modul praproses teks Bahasa Indonesia untuk analisis sentimen.

Tahapan: cleaning -> case folding -> tokenizing -> normalisasi ->
stopword removal -> stemming (Sastrawi).
"""
from __future__ import annotations
import re, os, sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Inisialisasi Sastrawi sekali saja (singleton) agar efisien
_stemmer = None
_stopword = None


def _init_sastrawi():
    global _stemmer, _stopword
    if _stemmer is None:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        _stemmer = StemmerFactory().create_stemmer()
        _stopword = StopWordRemoverFactory().create_stop_word_remover()


def muat_kamus_normalisasi(path=None):
    """Memuat kamus normalisasi kata tidak baku -> baku dari CSV (kolom: tidak_baku,baku)."""
    path = path or config.NORMALISASI_PATH
    if path and os.path.exists(path):
        df = pd.read_csv(path)
        return dict(zip(df.iloc[:, 0].astype(str), df.iloc[:, 1].astype(str)))
    return {}


def cleaning(teks: str) -> str:
    """Menghapus URL, mention, hashtag, angka, tanda baca, dan spasi berlebih."""
    teks = str(teks)
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)      # URL
    teks = re.sub(r"@\w+|#\w+", " ", teks)               # mention/hashtag
    teks = re.sub(r"<[^>]+>", " ", teks)                  # tag HTML
    teks = re.sub(r"[^a-zA-Z\s]", " ", teks)             # selain huruf
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def case_folding(teks: str) -> str:
    return teks.lower()


def tokenizing(teks: str):
    return teks.split()


def normalisasi(tokens, kamus):
    return [kamus.get(t, t) for t in tokens]


def stopword_removal(teks: str) -> str:
    _init_sastrawi()
    return _stopword.remove(teks)


def stemming(teks: str) -> str:
    _init_sastrawi()
    return _stemmer.stem(teks)


def preprocess_teks(teks: str, kamus_normalisasi=None) -> str:
    """Menjalankan seluruh tahapan praproses pada satu dokumen teks."""
    kamus_normalisasi = kamus_normalisasi or {}
    teks = cleaning(teks)
    teks = case_folding(teks)
    tokens = tokenizing(teks)
    tokens = normalisasi(tokens, kamus_normalisasi)
    teks = " ".join(tokens)
    teks = stopword_removal(teks)      # hapus stopword
    teks = stemming(teks)               # stemming ke kata dasar
    return teks


def preprocess_dataframe(df: pd.DataFrame, kolom_sumber=("judul", "isi"),
                         kolom_hasil="teks_bersih", progress=None) -> pd.DataFrame:
    """
    Menggabungkan judul + isi lalu mempraproses tiap baris.
    `progress` opsional: fungsi callback(persen) untuk progress bar Streamlit.
    """
    kamus = muat_kamus_normalisasi()
    df = df.copy()
    gabung = df[list(kolom_sumber)].fillna("").agg(" ".join, axis=1)
    hasil = []
    n = len(gabung)
    for i, t in enumerate(gabung):
        hasil.append(preprocess_teks(t, kamus))
        if progress and n:
            progress((i + 1) / n)
    df[kolom_hasil] = hasil
    return df
