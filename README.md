# Analisis Sentimen MBG — SVM + PSO

Aplikasi web (Streamlit) untuk **analisis sentimen Program Makan Bergizi Gratis (MBG)** pada berita daring, menggunakan **Support Vector Machine (SVM)** dengan optimasi **Particle Swarm Optimization (PSO)**.

Alur: **Crawling (Elasticsearch) → Preprocessing (Sastrawi) → Pelabelan (Lexicon InSet) → Ekstraksi Fitur (TF-IDF) → Pemodelan (SVM & SVM+PSO) → Evaluasi**.

## Struktur Proyek

```
program-mbg-svm-pso/
├── app.py                 # Aplikasi Streamlit (multi-halaman)
├── config.py              # Konfigurasi & parameter (baca dari environment)
├── requirements.txt
├── .env.example           # Contoh konfigurasi kredensial
├── data/
│   └── lexicon/           # Letakkan positive.tsv & negative.tsv (InSet) di sini
└── src/
    ├── es_client.py       # Crawling Elasticsearch
    ├── preprocessing.py   # Cleaning, case folding, normalisasi, stopword, stemming
    ├── labeling.py        # Pelabelan berbasis lexicon InSet
    ├── features.py        # Ekstraksi fitur TF-IDF
    ├── pso.py             # Implementasi Particle Swarm Optimization
    ├── modeling.py        # SVM baseline & SVM+PSO (tuning C, gamma)
    └── evaluation.py      # Metrik & confusion matrix
```

## Cara Menjalankan

1. **Buat virtual environment & pasang dependensi**
   ```bash
   python -m venv .venv
   # Windows:  .venv\Scripts\activate
   # Linux/Mac: source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Siapkan kredensial Elasticsearch** (tanpa menulis password di kode)
   - Salin `.env.example` menjadi `.env`, lalu isi `ES_PASSWORD`.
   - Atau set langsung di terminal:
     ```bash
     # Windows PowerShell
     $env:ES_PASSWORD="passwordanda"
     # Linux/Mac
     export ES_PASSWORD="passwordanda"
     ```
   > Crawling Elasticsearch hanya berhasil bila dijalankan **di dalam jaringan kantor** yang dapat mengakses host indeks.

3. **Siapkan kamus InSet** — unduh `positive.tsv` & `negative.tsv` dari
   <https://github.com/fajri91/InSet> dan letakkan di `data/lexicon/`.

4. **Jalankan aplikasi**
   ```bash
   streamlit run app.py
   ```

## Catatan

- **Parameter** (rasio split 80:20, 10-fold CV, ruang pencarian C & gamma, parameter PSO) diatur di `config.py` dan dapat disesuaikan untuk eksperimen.
- **Keamanan:** password tidak pernah ditulis di dalam kode/dokumen; hanya dibaca dari variabel lingkungan `ES_PASSWORD`.
- Angka hasil eksperimen (akurasi, dsb.) bergantung pada data riil Anda.
