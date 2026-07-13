"""
Aplikasi Analisis Sentimen Program Makan Bergizi Gratis (MBG)
Menggunakan Support Vector Machine (SVM) dengan optimasi Particle Swarm Optimization (PSO).

Jalankan dengan:  streamlit run app.py
"""
import os, sys
import numpy as np
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from src import es_client, preprocessing, labeling, features, modeling, evaluation
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Analisis Sentimen MBG — SVM + PSO", layout="wide")

# ---------- state global ----------
ss = st.session_state
ss.setdefault("df", None)            # data mentah
ss.setdefault("df_pre", None)        # data setelah preprocessing
ss.setdefault("df_label", None)      # data setelah pelabelan
ss.setdefault("vectorizer", None)
ss.setdefault("hasil", {})           # hasil evaluasi tiap model


# ===================== SIDEBAR =====================
st.sidebar.title("Analisis Sentimen MBG")
st.sidebar.caption("SVM + Particle Swarm Optimization")
HALAMAN = st.sidebar.radio("Menu", [
    "Dashboard", "Manajemen Data", "Preprocessing", "Pelabelan",
    "Pemodelan", "Evaluasi & Visualisasi", "Prediksi", "Tentang",
])


# ===================== DASHBOARD =====================
if HALAMAN == "Dashboard":
    st.title("Dashboard")
    df = ss.df_label if ss.df_label is not None else ss.df
    if df is None:
        st.info("Belum ada data. Buka menu **Manajemen Data** untuk mengambil data dari Elasticsearch.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Jumlah Berita", len(df))
        if "label" in df.columns:
            c2.metric("Kelas Sentimen", df["label"].nunique())
            c3.metric("Positif", int((df["label"] == "positif").sum()))
            st.subheader("Distribusi Sentimen")
            st.bar_chart(df["label"].value_counts())
        st.subheader("Cuplikan Data")
        st.dataframe(df.head(20), use_container_width=True)


# ===================== MANAJEMEN DATA =====================
elif HALAMAN == "Manajemen Data":
    st.title("Manajemen Data — Crawling Elasticsearch")
    st.caption(f"Indeks: {config.ES_INDEX}  |  Host: {config.ES_HOST}")
    if not config.ES_PASSWORD:
        st.warning("Variabel lingkungan **ES_PASSWORD** belum diset. "
                   "Set dulu sebelum melakukan crawling (lihat README).")

    col1, col2 = st.columns(2)
    tgl_mulai = col1.date_input("Tanggal mulai", value=None)
    tgl_akhir = col2.date_input("Tanggal akhir", value=None)
    kw = st.text_input("Kata kunci (pisahkan dengan koma)", ", ".join(config.KEYWORDS))
    maks = st.number_input("Maksimal dokumen", 100, 100000, 2000, step=100)

    if st.button("Mulai Crawling", type="primary"):
        try:
            with st.spinner("Mengambil data dari Elasticsearch..."):
                df = es_client.crawl(
                    keywords=[k.strip() for k in kw.split(",") if k.strip()],
                    tanggal_mulai=tgl_mulai, tanggal_akhir=tgl_akhir,
                    max_dokumen=int(maks),
                )
            ss.df = df
            ss.df_pre = ss.df_label = None
            st.success(f"Berhasil mengambil {len(df)} dokumen.")
        except Exception as e:
            st.error(f"Gagal crawling: {e}")

    if ss.df is not None:
        st.dataframe(ss.df.head(50), use_container_width=True)
        st.download_button("Unduh CSV", ss.df.to_csv(index=False).encode("utf-8"),
                           "dataset_mbg.csv", "text/csv")


# ===================== PREPROCESSING =====================
elif HALAMAN == "Preprocessing":
    st.title("Preprocessing")
    if ss.df is None:
        st.info("Ambil data terlebih dahulu pada menu Manajemen Data.")
    else:
        st.write("Tahapan: cleaning → case folding → tokenizing → normalisasi → "
                 "stopword removal → stemming (Sastrawi).")
        if st.button("Jalankan Preprocessing", type="primary"):
            bar = st.progress(0.0)
            ss.df_pre = preprocessing.preprocess_dataframe(
                ss.df, progress=lambda p: bar.progress(min(p, 1.0)))
            ss.df_label = None
            st.success("Preprocessing selesai.")
        if ss.df_pre is not None:
            st.dataframe(ss.df_pre[["judul", "teks_bersih"]].head(30),
                         use_container_width=True)


# ===================== PELABELAN =====================
elif HALAMAN == "Pelabelan":
    st.title("Pelabelan Sentimen (Lexicon InSet)")
    if ss.df_pre is None:
        st.info("Jalankan Preprocessing terlebih dahulu.")
    else:
        st.caption("Pelabelan otomatis menggunakan kamus sentimen InSet "
                   "(positif/negatif/netral), dapat disunting manual setelahnya.")
        ambang = st.slider("Ambang netral (|skor| ≤ ambang → netral)", 0.0, 5.0, 0.0, 0.5)
        if st.button("Beri Label Otomatis (InSet)", type="primary"):
            try:
                ss.df_label = labeling.beri_label(ss.df_pre, ambang=ambang)
                st.success("Pelabelan (InSet) selesai.")
            except FileNotFoundError as e:
                st.error(str(e))
        if ss.df_label is not None:
            st.bar_chart(ss.df_label["label"].value_counts())
            st.caption("Anda dapat menyunting label secara manual di tabel berikut:")
            ss.df_label = st.data_editor(
                ss.df_label[["judul", "teks_bersih", "skor_sentimen", "label"]],
                use_container_width=True, num_rows="fixed")


# ===================== PEMODELAN =====================
elif HALAMAN == "Pemodelan":
    st.title("Pemodelan — SVM vs SVM + PSO")
    if ss.df_label is None or "label" not in ss.df_label.columns:
        st.info("Lakukan Pelabelan terlebih dahulu.")
    else:
        df = ss.df_label.dropna(subset=["teks_bersih", "label"])
        df = df[df["teks_bersih"].str.strip() != ""]
        st.write(f"Jumlah data berlabel: **{len(df)}**  |  Split 80:20, "
                 f"{config.CV_FOLDS}-fold CV")

        if st.button("Latih Kedua Model", type="primary"):
            X, vec = features.fit_transform(df["teks_bersih"].astype(str).tolist())
            y = df["label"].astype(str).to_numpy()
            vc = pd.Series(y).value_counts()
            if len(vc) < 2 or vc.min() < 2:
                st.error(f"Data per kelas terlalu sedikit untuk dilatih: {vc.to_dict()}. "
                         "Perbanyak/labeli lebih banyak data lalu ulangi.")
                st.stop()
            ss.vectorizer = vec
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=config.TEST_SIZE,
                random_state=config.RANDOM_STATE, stratify=y)

            # --- SVM baseline ---
            with st.spinner("Melatih SVM baseline..."):
                m1 = modeling.latih_svm_baseline(Xtr, ytr)
                p1 = m1.predict(Xte)
            ss.hasil["SVM"] = {
                "metrik": evaluation.evaluasi(yte, p1),
                "cm": evaluation.matriks_kebingungan(yte, p1, config.LABELS),
                "model": m1,
            }

            # --- SVM + PSO ---
            bar = st.progress(0.0)
            txt = st.empty()
            def cb(it, skor):
                bar.progress(it / config.PSO_ITERATIONS)
                txt.write(f"PSO iterasi {it}/{config.PSO_ITERATIONS} — akurasi CV terbaik: {skor:.4f}")
            folds = max(2, min(config.CV_FOLDS, int(pd.Series(ytr).value_counts().min())))
            with st.spinner("Mengoptimasi SVM dengan PSO..."):
                m2, info = modeling.latih_svm_pso(Xtr, ytr, folds=folds, callback=cb)
                p2 = m2.predict(Xte)
            ss.hasil["SVM+PSO"] = {
                "metrik": evaluation.evaluasi(yte, p2),
                "cm": evaluation.matriks_kebingungan(yte, p2, config.LABELS),
                "model": m2, "info": info,
            }
            st.success(f"Selesai. Parameter terbaik PSO: C={info['C']:.4g}, gamma={info['gamma']:.4g}")

        if ss.hasil:
            st.subheader("Ringkasan Metrik")
            st.dataframe(pd.DataFrame(
                {k: v["metrik"] for k, v in ss.hasil.items()}).T.round(4),
                use_container_width=True)


# ===================== EVALUASI =====================
elif HALAMAN == "Evaluasi & Visualisasi":
    st.title("Evaluasi & Perbandingan Model")
    if not ss.hasil:
        st.info("Latih model terlebih dahulu pada menu Pemodelan.")
    else:
        cols = st.columns(len(ss.hasil))
        for col, (nama, h) in zip(cols, ss.hasil.items()):
            with col:
                st.subheader(nama)
                cm = pd.DataFrame(h["cm"], index=config.LABELS, columns=config.LABELS)
                st.caption("Confusion Matrix")
                st.dataframe(cm, use_container_width=True)
                st.write({k: round(v, 4) for k, v in h["metrik"].items()})

        st.subheader("Perbandingan Kinerja")
        df_m = pd.DataFrame({k: v["metrik"] for k, v in ss.hasil.items()}).T
        st.bar_chart(df_m)
        if "SVM" in ss.hasil and "SVM+PSO" in ss.hasil:
            selisih = ss.hasil["SVM+PSO"]["metrik"]["accuracy"] - ss.hasil["SVM"]["metrik"]["accuracy"]
            st.metric("Selisih Akurasi (SVM+PSO − SVM)", f"{selisih*100:.2f}%")


# ===================== PREDIKSI =====================
elif HALAMAN == "Prediksi":
    st.title("Prediksi Sentimen Teks Baru")
    if not ss.hasil or ss.vectorizer is None:
        st.info("Latih model terlebih dahulu.")
    else:
        nama = st.selectbox("Pilih model", list(ss.hasil.keys()),
                            index=len(ss.hasil) - 1)
        teks = st.text_area("Masukkan teks berita")
        if st.button("Prediksi", type="primary") and teks.strip():
            bersih = preprocessing.preprocess_teks(teks)
            X = features.transform([bersih], ss.vectorizer)
            label = ss.hasil[nama]["model"].predict(X)[0]
            st.success(f"Sentimen: **{label.upper()}**")
            st.caption(f"Teks setelah praproses: {bersih}")


# ===================== TENTANG =====================
elif HALAMAN == "Tentang":
    st.title("Tentang Aplikasi")
    st.markdown(
        """
        Aplikasi ini merupakan implementasi penelitian **Analisis Sentimen Program
        Makan Bergizi Gratis (MBG) pada Online News Menggunakan Support Vector Machine
        (SVM) dengan Optimasi Particle Swarm Optimization (PSO)**.

        **Alur:** Crawling (Elasticsearch) -> Preprocessing (Sastrawi) -> Pelabelan
        (Lexicon InSet) -> Ekstraksi Fitur (TF-IDF) -> Pemodelan (SVM & SVM+PSO) ->
        Evaluasi (Accuracy, Precision, Recall, F1-score, Confusion Matrix).

        Metode pembanding penelitian adalah **SVM tanpa optimasi (baseline)**
        dibandingkan dengan **SVM yang dioptimasi PSO** (penyetelan parameter C dan
        gamma). Kredensial Elasticsearch dibaca dari variabel lingkungan `ES_PASSWORD`
        dan tidak disimpan di dalam kode.
        """
    )
