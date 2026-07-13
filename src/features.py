"""
Modul ekstraksi fitur teks menggunakan TF-IDF.
"""
from __future__ import annotations
from sklearn.feature_extraction.text import TfidfVectorizer


def buat_vectorizer(max_features=5000, ngram=(1, 1), min_df=2):
    """Membuat objek TF-IDF vectorizer."""
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram,
        min_df=min_df,
        sublinear_tf=True,
    )


def fit_transform(teks_list, vectorizer=None, **kwargs):
    """Melatih vectorizer dan mengubah teks menjadi matriks TF-IDF."""
    vectorizer = vectorizer or buat_vectorizer(**kwargs)
    X = vectorizer.fit_transform(teks_list)
    return X, vectorizer


def transform(teks_list, vectorizer):
    """Mengubah teks baru menjadi matriks TF-IDF menggunakan vectorizer terlatih."""
    return vectorizer.transform(teks_list)
