"""
Modul crawling data berita dari Elasticsearch (indeks ima-online-news-hot-*).

Dua mode koneksi (diatur lewat ES_MODE di .env):
  - "kibana" (default): mengirim query melalui proxy Konsol Kibana
       (POST {ES_HOST}/api/console/proxy?path=...&method=POST).
       Cocok bila Anda hanya bisa mengakses Elasticsearch lewat Kibana
       (mis. http://192.168.107.110:5031), persis seperti Dev Tools Console.
  - "direct": terhubung langsung ke REST API Elasticsearch (mis. :9200)
       menggunakan pustaka elasticsearch.

Catatan keamanan: kredensial (password) HANYA dibaca dari variabel lingkungan
ES_PASSWORD melalui config.py.
"""
from __future__ import annotations
import sys, os, json
import urllib.parse
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


# ============================ QUERY ============================
def bangun_query(keywords, tanggal_mulai=None, tanggal_akhir=None, hanya_indonesia=True):
    """Menyusun bagian query DSL: salah satu kata kunci + filter tanggal & bahasa."""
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

    return {"bool": {"should": should, "minimum_should_match": 1, "filter": filt}}


def ambil_field(src: dict) -> dict:
    """Mengekstrak field yang diperlukan dari satu dokumen _source Elasticsearch."""
    return {
        "judul": src.get(config.FIELD_JUDUL, ""),
        "isi": src.get(config.FIELD_ISI, ""),
        "sumber": src.get(config.FIELD_SUMBER, ""),
        "tanggal": src.get(config.FIELD_TANGGAL, ""),
        "url": src.get(config.FIELD_URL, ""),
    }


def _source_fields():
    return [config.FIELD_JUDUL, config.FIELD_ISI, config.FIELD_SUMBER,
            config.FIELD_TANGGAL, config.FIELD_URL]


# ============================ MODE: KIBANA PROXY ============================
def _proxy_search(base, path, body, auth):
    """Mengirim satu request _search melalui proxy Konsol Kibana."""
    import requests
    q = urllib.parse.urlencode({"path": path, "method": "POST"})
    url = f"{base.rstrip('/')}/api/console/proxy?{q}"
    headers = {"kbn-xsrf": "true", "Content-Type": "application/json"}
    r = requests.post(url, headers=headers, auth=auth, data=json.dumps(body),
                      verify=False, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"Kibana proxy HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def _crawl_kibana(keywords, tanggal_mulai, tanggal_akhir, max_dokumen):
    import requests
    from requests.auth import HTTPBasicAuth
    import urllib3
    urllib3.disable_warnings()

    if not config.ES_PASSWORD:
        raise RuntimeError("ES_PASSWORD belum diset. Isi di file .env.")
    auth = HTTPBasicAuth(config.ES_USER, config.ES_PASSWORD)
    base = config.ES_HOST
    page = min(500, max_dokumen)

    body = {
        "size": page,
        "_source": _source_fields(),
        "query": bangun_query(keywords, tanggal_mulai, tanggal_akhir),
        # sort + search_after untuk paginasi tanpa scroll
        "sort": [{config.FIELD_TANGGAL: "asc"}, {"id": "asc"}],
    }

    rows = []
    while len(rows) < max_dokumen:
        resp = _proxy_search(base, f"{config.ES_INDEX}/_search", body, auth)
        hits = resp.get("hits", {}).get("hits", [])
        if not hits:
            break
        for h in hits:
            rows.append(ambil_field(h.get("_source", {})))
            if len(rows) >= max_dokumen:
                break
        if len(hits) < page:
            break
        body["search_after"] = hits[-1].get("sort")

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["judul", "isi"]).reset_index(drop=True)
    return df


# ============================ MODE: DIRECT ES ============================
def buat_koneksi():
    """Koneksi langsung ke REST API Elasticsearch (mode 'direct')."""
    from elasticsearch import Elasticsearch
    if not config.ES_PASSWORD:
        raise RuntimeError("ES_PASSWORD belum diset. Isi di file .env.")
    return Elasticsearch(config.ES_HOST,
                         basic_auth=(config.ES_USER, config.ES_PASSWORD),
                         verify_certs=False, request_timeout=60)


def _crawl_direct(keywords, tanggal_mulai, tanggal_akhir, max_dokumen):
    from elasticsearch.helpers import scan
    es = buat_koneksi()
    body = {"query": bangun_query(keywords, tanggal_mulai, tanggal_akhir)}
    rows = []
    for i, hit in enumerate(scan(es, index=config.ES_INDEX, query=body, size=500)):
        if i >= max_dokumen:
            break
        rows.append(ambil_field(hit.get("_source", {})))
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["judul", "isi"]).reset_index(drop=True)
    return df


# ============================ ENTRY ============================
def crawl(keywords=None, tanggal_mulai=None, tanggal_akhir=None, max_dokumen=5000):
    """Mengambil dokumen berita dari Elasticsearch sebagai pandas.DataFrame."""
    keywords = keywords or config.KEYWORDS
    mode = getattr(config, "ES_MODE", "kibana").lower()
    if mode == "kibana":
        return _crawl_kibana(keywords, tanggal_mulai, tanggal_akhir, max_dokumen)
    return _crawl_direct(keywords, tanggal_mulai, tanggal_akhir, max_dokumen)
