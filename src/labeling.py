"""
Modul pelabelan sentimen berbasis leksikon (lexicon-based) menggunakan
kamus InSet (Indonesia Sentiment Lexicon).

Unduh kamus dari: https://github.com/fajri91/InSet
Letakkan berkas `positive.tsv` dan `negative.tsv` di folder data/lexicon/.
Format tiap baris: kata<TAB>bobot
"""
from __future__ import annotations
import os, sys
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def muat_lexicon():
    """Memuat kamus positif & negatif InSet menjadi satu dict kata->bobot."""
    bobot = {}
    for path, tanda in [(config.INSET_POSITIVE, 1), (config.INSET_NEGATIVE, -1)]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Berkas lexicon tidak ditemukan: {path}\n"
                "Unduh InSet dari https://github.com/fajri91/InSet lalu letakkan "
                "positive.tsv dan negative.tsv di folder data/lexicon/."
            )
        df = pd.read_csv(path, sep="\t", header=0, names=["word", "weight"])
        for w, b in zip(df["word"].astype(str), pd.to_numeric(df["weight"], errors="coerce").fillna(0)):
            # bila bobot tidak tersedia, pakai tanda default (+1/-1)
            bobot[w] = float(b) if b != 0 else tanda
    return bobot


def skor_teks(teks: str, bobot: dict) -> float:
    """Menjumlahkan bobot sentimen seluruh kata pada teks."""
    return sum(bobot.get(w, 0.0) for w in str(teks).split())


def label_dari_skor(skor: float, ambang: float = 0.0) -> str:
    if skor > ambang:
        return "positif"
    if skor < -ambang:
        return "negatif"
    return "netral"


def beri_label(df: pd.DataFrame, kolom_teks="teks_bersih", kolom_label="label",
               bobot=None, ambang: float = 0.0) -> pd.DataFrame:
    """Memberi label positif/negatif/netral pada tiap baris berdasarkan skor leksikon."""
    bobot = bobot or muat_lexicon()
    df = df.copy()
    skor = df[kolom_teks].apply(lambda t: skor_teks(t, bobot))
    df["skor_sentimen"] = skor
    df[kolom_label] = skor.apply(lambda s: label_dari_skor(s, ambang))
    return df
