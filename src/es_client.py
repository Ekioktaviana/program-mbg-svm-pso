"""
Modul crawling data berita dari Elasticsearch (indeks ima-online-news-hot-*).

Catatan keamanan: kredensial (password) HANYA dibaca dari variabel lingkungan
ES_PASSWORD melalui config.py — tidak pernah ditulis di kode/dokumen.

Pemetaan field (sesuai mapping ima-online-news-hot-*):
  title -> judul, content -> isi (HTML), source -> sumber,
  created_at -> tanggal, link -> url.
"""
from __future__ import annotations
import sys, os
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


def buat_koneksi():
    """Membuat koneksi ke Elasticsearch menggunakan kredensial dari environment."""
    from elasticsearch import Elasticsearch
    if not config.ES_PASSWORD:
        raise RuntimeError(
            "ES_PASSWORD belum diset. Set variabel lingkungan ES_PASSWORD "
            "terlebih dahulu (mis. export ES_PASSWORD=... ) atau isi file .env."
        )
    es = Elasticsearch(
        config.ES_HOST,
        basic_auth=(config.ES_USER, config.ES_PASSWORD),
        verify_certs=False,
        request_timeout=60,
    )
    return es


def bangun_query(keywords, tanggal_mulai=None, tanggal_akhir=None, hanya_indonesia=True):
    """Menyusun Query DSL: salah satu kata kunci + filter rentang tanggal & bahasa."""
    should = [{"match_phrase": {config.FIELD_ISI: kw}} for kw in keywords]
    should += [{"match_phrase": {config.FIELD_JUDUL: kw}} for kw in keywords]
    should += [{"match_phrase": {config.FIELD_DESC: kw}} for kw in keywords]

    filt = []
    if hanya_indonesia:
        filt.append({"term": {config.FIELD_LANG: config.LANG_VALUE}})
    if tanggal_mulai or tanggal_akhir:
        rng = {"format": config.DATE_FORMAT}
        if tanggal_mulai:
            rng["gte"] = f"{tanggal_mulai} 00:00:00"
        if tanggal_akhir:
            rng["lte"] = f"{tanggal_akhir} 23:59:59"
        filt.append({"range": {config.FIELD_TANGGAL: rng}})

    return {
        "query": {
            "bool": {
                "should": should,
                "minimum_should_match": 1,
                "filter": filt,
            }
        }
    }


def ambil_field(src: dict) -> dict:
    """Mengekstrak field yang diperlukan dari satu dokumen _source Elasticsearch."""
    return {
        "judul": src.get(config.FIELD_JUDUL, ""),
        "isi": src.get(config.FIELD_ISI, ""),
        "sumber": src.get(config.FIELD_SUMBER, ""),
        "tanggal": src.get(config.FIELD_TANGGAL, ""),
        "url": src.get(config.FIELD_URL, ""),
    }


def crawl(keywords=None, tanggal_mulai=None, tanggal_akhir=None, max_dokumen=5000):
    """
    Mengambil dokumen berita dari Elasticsearch sebagai pandas.DataFrame
    dengan kolom: judul, isi, sumber, tanggal, url.
    """
    from elasticsearch.helpers import scan
    keywords = keywords or config.KEYWORDS
    es = buat_koneksi()
    body = bangun_query(keywords, tanggal_mulai, tanggal_akhir)

    rows = []
    for i, hit in enumerate(scan(es, index=config.ES_INDEX, query=body, size=500)):
        if i >= max_dokumen:
            break
        rows.append(ambil_field(hit.get("_source", {})))
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["judul", "isi"]).reset_index(drop=True)
    return df
