"""
Diagnosa koneksi Elasticsearch.

Skrip ini mencoba beberapa kandidat alamat (base URL) dan melaporkan mana yang
benar-benar merupakan endpoint REST Elasticsearch, sekaligus mengecek apakah
indeks ima-online-news-hot-* dapat diakses.

Jalankan:  python test_koneksi.py
Kredensial dibaca dari .env / environment (ES_USER, ES_PASSWORD).
"""
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config

try:
    import requests
    from requests.auth import HTTPBasicAuth
except ImportError:
    print("Modul 'requests' belum terpasang. Jalankan: pip install requests")
    sys.exit(1)

# Nonaktifkan peringatan SSL self-signed
import urllib3
urllib3.disable_warnings()

USER = config.ES_USER
PWD = config.ES_PASSWORD
INDEX = config.ES_INDEX

# Kandidat alamat yang akan dicoba (host yang sama, beberapa kemungkinan port/path)
host_ip = "192.168.107.110"
KANDIDAT = [
    config.ES_HOST,                       # dari .env (saat ini)
    f"http://{host_ip}:9200",            # port Elasticsearch paling umum
    f"https://{host_ip}:9200",
    f"http://{host_ip}:5031/elasticsearch",  # kemungkinan proxy via Kibana
    f"http://{host_ip}:9201",
    f"http://{host_ip}:5601",            # Kibana default (sekadar cek)
]

auth = HTTPBasicAuth(USER, PWD) if PWD else None
if not PWD:
    print("PERINGATAN: ES_PASSWORD kosong. Isi dulu di file .env.\n")


def cek(base):
    """Cek satu base URL: apakah root-nya Elasticsearch, dan apakah indeks bisa diakses."""
    print(f"\n=== Mencoba: {base} ===")
    # 1) root
    try:
        r = requests.get(base, auth=auth, verify=False, timeout=8)
        print(f"  [root]      HTTP {r.status_code}")
        teks = r.text[:300].replace("\n", " ")
        is_es = ('"cluster_name"' in r.text) or ("You Know, for Search" in r.text) or \
                (r.headers.get("X-elastic-product") == "Elasticsearch")
        if is_es:
            print("  -> Ini ELASTICSEARCH. :)")
        else:
            print(f"  -> Bukan Elasticsearch (cuplikan): {teks[:120]}")
    except Exception as e:
        print(f"  [root]      GAGAL: {type(e).__name__}: {e}")
        return
    # 2) hitung dokumen pada indeks
    try:
        r2 = requests.get(f"{base}/{INDEX}/_count", auth=auth, verify=False, timeout=15)
        print(f"  [_count]    HTTP {r2.status_code}  {r2.text[:150]}")
        if r2.status_code == 200 and '"count"' in r2.text:
            print("  -> INDEKS DAPAT DIAKSES. Gunakan base URL ini sebagai ES_HOST.")
    except Exception as e:
        print(f"  [_count]    GAGAL: {type(e).__name__}: {e}")


if __name__ == "__main__":
    print(f"User: {USER} | Index: {INDEX}")
    for b in KANDIDAT:
        cek(b)
    print("\n\nKesimpulan: pakai base URL yang menunjukkan 'Ini ELASTICSEARCH' DAN "
          "'INDEKS DAPAT DIAKSES'. Lalu set nilai itu di .env pada ES_HOST.")
    print("Jika tidak ada yang berhasil, tanyakan ke admin/IT: alamat + port REST API "
          "Elasticsearch (bukan Kibana), dan apakah butuh HTTPS.")
