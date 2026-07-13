"""
Aplikasi Analisis Sentimen Program Makan Bergizi Gratis (MBG)
Support Vector Machine (SVM) dengan optimasi Particle Swarm Optimization (PSO).

Persistensi: seluruh tahap disimpan ke SQLite (data/skripsi.db) sehingga data
TIDAK hilang saat aplikasi di-restart. Jalankan:  streamlit run app.py
"""
import os, sys, glob
import numpy as np
import pandas as pd
import streamlit as st
import joblib

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
from src import es_client, preprocessing, labeling, features, modeling, evaluation, database as db
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Analisis Sentimen MBG — SVM + PSO", layout="wide")
MODELS_DIR = os.path.join(config.BASE_DIR, "models")
db.init_db()

# ---------- state global ----------
ss = st.session_state
ss.setdefault("df", None)
ss.setdefault("df_pre", None)
ss.setdefault("df_label", None)
ss.setdefault("vectorizer", None)
ss.setdefault("hasil", {})

# ---------- auto-load dari database bila session kosong (mis. setelah restart) ----------
if ss.df is None and db.jumlah_berita() > 0:
    d = db.muat_berita()
    ss.df = d[["id", "judul", "isi", "sumber", "tanggal", "url"]].copy()
    if d["teks_bersih"].notna().any():
        ss.df_pre = d[d["teks_bersih"].notna()][
            ["id", "judul", "isi", "sumber", "tanggal", "url", "teks_bersih"]].copy()
    lab = d[d["label"].notna() & (d["label"].astype(str) != "")]
    if not lab.empty:
        ss.df_label = lab[["id", "judul", "teks_bersih", "skor_sentimen", "label"]].copy()


# ===================== SIDEBAR =====================
st.sidebar.title("Analisis Sentimen MBG")
st.sidebar.caption("SVM + Particle Swarm Optimization")
HALAMAN = st.sidebar.radio("Menu", [
    "Dashboard", "Manajemen Data", "Preprocessing", "Pelabelan",
    "Pemodelan", "Evaluasi & Visualisasi", "Prediksi", "Tentang",
])
st.sidebar.caption(f"Database: {db.jumlah_berita()} berita tersimpan")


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
    st.caption(f"Indeks: {config.ES_INDEX}  |  Host: {config.ES_HOST}  |  Mode: {getattr(config,'ES_MODE','kibana')}")
    if not config.ES_PASSWORD:
        st.warning("**ES_PASSWORD** belum diset (lihat file .env).")

    col1, col2 = st.columns(2)
    tgl_mulai = col1.date_input("Tanggal mulai", value=None)
    tgl_akhir = col2.date_input("Tanggal akhir", value=None)
    kw = st.text_input("Kata kunci (pisahkan dengan koma)", ", ".join(config.KEYWORDS))
    maks = st.number_input("Maksimal dokumen", 100, 100000, 2000, step=100)

    b1, b2 = st.columns(2)
    if b1.button("Mulai Crawling", type="primary"):
        try:
            with st.spinner("Mengambil data dari Elasticsearch..."):
                df = es_client.crawl(
                    keywords=[k.strip() for k in kw.split(",") if k.strip()],
                    tanggal_mulai=tgl_mulai, tanggal_akhir=tgl_akhir, max_dokumen=int(maks))
            if not df.empty:
                df["id"] = df.apply(lambda r: db.rid(r["url"], r["judul"], r["tanggal"]), axis=1)
                db.simpan_berita(df)          # simpan permanen (upsert, tidak menimpa label lama)
            ss.df = df
            ss.df_pre = ss.df_label = None
            st.success(f"Berhasil mengambil {len(df)} dokumen dan menyimpannya ke database.")
        except Exception as e:
            st.error(f"Gagal crawling: {e}")

    if b2.button("Muat dari Database"):
        d = db.muat_berita()
        ss.df = d[["id", "judul", "isi", "sumber", "tanggal", "url"]].copy() if not d.empty else None
        ss.df_pre = ss.df_label = None
        st.success(f"Memuat {0 if d.empty else len(d)} berita dari database.")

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
            db.simpan_preprocessing(ss.df_pre)   # simpan teks_bersih ke database
            ss.df_label = None
            st.success("Preprocessing selesai dan tersimpan ke database.")
        if ss.df_pre is not None:
            st.dataframe(ss.df_pre[["judul", "teks_bersih"]].head(30), use_container_width=True)


# ===================== PELABELAN =====================
elif HALAMAN == "Pelabelan":
    st.title("Pelabelan Sentimen (Lexicon InSet)")
    if ss.df_pre is None:
        st.info("Jalankan Preprocessing terlebih dahulu.")
    else:
        st.caption("Pelabelan otomatis dengan kamus InSet (positif/negatif/netral), "
                   "dapat disunting manual lalu disimpan.")
        ambang = st.slider("Ambang netral (|skor| ≤ ambang → netral)", 0.0, 5.0, 0.0, 0.5)
        if st.button("Beri Label Otomatis (InSet)", type="primary"):
            try:
                ss.df_label = labeling.beri_label(ss.df_pre, ambang=ambang)
                db.simpan_label(ss.df_label)     # simpan label ke database
                st.success("Pelabelan (InSet) selesai dan tersimpan ke database.")
            except FileNotFoundError as e:
                st.error(str(e))

        if ss.df_label is not None:
            st.bar_chart(ss.df_label["label"].value_counts())
            st.caption("Sunting kolom **label** bila perlu, lalu klik Simpan.")
            edited = st.data_editor(
                ss.df_label[["judul", "teks_bersih", "skor_sentimen", "label"]],
                disabled=["judul", "teks_bersih", "skor_sentimen"],
                use_container_width=True, num_rows="fixed", key="editor_label")
            if st.button("Simpan Perubahan Label ke Database"):
                ss.df_label = ss.df_label.copy()
                ss.df_label["label"] = edited["label"].values
                db.simpan_label(ss.df_label)
                st.success("Perubahan label tersimpan.")


# ===================== PEMODELAN =====================
elif HALAMAN == "Pemodelan":
    st.title("Pemodelan — SVM vs SVM + PSO")
    if ss.df_label is None or "label" not in ss.df_label.columns:
        st.info("Lakukan Pelabelan terlebih dahulu.")
    else:
        df = ss.df_label.dropna(subset=["teks_bersih", "label"])
        df = df[df["teks_bersih"].astype(str).str.strip() != ""]
        st.write(f"Jumlah data berlabel: **{len(df)}**  |  Split 80:20, "
                 f"{config.CV_FOLDS}-fold CV (menyesuaikan otomatis bila data sedikit)")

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
                X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y)

            # --- SVM baseline ---
            with st.spinner("Melatih SVM baseline..."):
                m1 = modeling.latih_svm_baseline(Xtr, ytr)
                p1 = m1.predict(Xte)
            ss.hasil["SVM"] = {"metrik": evaluation.evaluasi(yte, p1),
                               "cm": evaluation.matriks_kebingungan(yte, p1, config.LABELS),
                               "model": m1, "info": {}}

            # --- SVM + PSO ---
            bar = st.progress(0.0); txt = st.empty()
            def cb(it, skor):
                bar.progress(it / config.PSO_ITERATIONS)
                txt.write(f"PSO iterasi {it}/{config.PSO_ITERATIONS} — akurasi CV terbaik: {skor:.4f}")
            folds = max(2, min(config.CV_FOLDS, int(pd.Series(ytr).value_counts().min())))
            with st.spinner("Mengoptimasi SVM dengan PSO..."):
                m2, info = modeling.latih_svm_pso(Xtr, ytr, folds=folds, callback=cb)
                p2 = m2.predict(Xte)
            ss.hasil["SVM+PSO"] = {"metrik": evaluation.evaluasi(yte, p2),
                                   "cm": evaluation.matriks_kebingungan(yte, p2, config.LABELS),
                                   "model": m2, "info": info}

            # --- simpan model & evaluasi ke disk + database ---
            os.makedirs(MODELS_DIR, exist_ok=True)
            joblib.dump(vec, os.path.join(MODELS_DIR, "vectorizer.joblib"))
            for nama, h in ss.hasil.items():
                path = os.path.join(MODELS_DIR, f"model_{nama.replace('+', '_')}.joblib")
                joblib.dump(h["model"], path)
                inf = h.get("info", {})
                idm = db.simpan_model(nama, inf.get("C"), inf.get("gamma"),
                                      inf.get("kernel", config.SVM_KERNEL), path)
                db.simpan_evaluasi(idm, h["metrik"], h["cm"])
            st.success(f"Selesai. Parameter terbaik PSO: C={info['C']:.4g}, gamma={info['gamma']:.4g}. "
                       "Model & metrik tersimpan.")

        if ss.hasil:
            st.subheader("Ringkasan Metrik")
            st.dataframe(pd.DataFrame({k: v["metrik"] for k, v in ss.hasil.items()}).T.round(4),
                         use_container_width=True)


# ===================== EVALUASI =====================
elif HALAMAN == "Evaluasi & Visualisasi":
    st.title("Evaluasi & Perbandingan Model")
    if not ss.hasil:
        st.info("Latih model terlebih dahulu pada menu Pemodelan.")
        rw = db.riwayat_evaluasi()
        if not rw.empty:
            st.subheader("Riwayat Evaluasi (dari database)")
            st.dataframe(rw, use_container_width=True)
    else:
        cols = st.columns(len(ss.hasil))
        for col, (nama, h) in zip(cols, ss.hasil.items()):
            with col:
                st.subheader(nama)
                cm = pd.DataFrame(h["cm"], index=config.LABELS, columns=config.LABELS)
                st.caption("Confusion Matrix"); st.dataframe(cm, use_container_width=True)
                st.write({k: round(v, 4) for k, v in h["metrik"].items()})
        st.subheader("Perbandingan Kinerja")
        st.bar_chart(pd.DataFrame({k: v["metrik"] for k, v in ss.hasil.items()}).T)
        if "SVM" in ss.hasil and "SVM+PSO" in ss.hasil:
            selisih = ss.hasil["SVM+PSO"]["metrik"]["accuracy"] - ss.hasil["SVM"]["metrik"]["accuracy"]
            st.metric("Selisih Akurasi (SVM+PSO − SVM)", f"{selisih*100:.2f}%")


# ===================== PREDIKSI =====================
elif HALAMAN == "Prediksi":
    st.title("Prediksi Sentimen Teks Baru")
    # muat model dari disk bila session kosong (mis. setelah restart)
    vpath = os.path.join(MODELS_DIR, "vectorizer.joblib")
    if not ss.hasil and os.path.exists(vpath):
        ss.vectorizer = joblib.load(vpath)
        for f in glob.glob(os.path.join(MODELS_DIR, "model_*.joblib")):
            nama = os.path.basename(f)[6:-7].replace("_", "+")
            ss.hasil[nama] = {"model": joblib.load(f)}
    if not ss.hasil or ss.vectorizer is None:
        st.info("Latih model terlebih dahulu.")
    else:
        nama = st.selectbox("Pilih model", list(ss.hasil.keys()), index=len(ss.hasil) - 1)
        teks = st.text_area("Masukkan teks berita")
        if st.button("Prediksi", type="primary") and teks.strip():
            bersih = preprocessing.preprocess_teks(teks)
            X = features.transform([bersih], ss.vectorizer)
            label = ss.hasil[nama]["model"].predict(X)[0]
            st.success(f"Sentimen: **{str(label).upper()}**")
            st.caption(f"Teks setelah praproses: {bersih}")


# ===================== TENTANG =====================
elif HALAMAN == "Tentang":
    st.title("Tentang Aplikasi")
    st.markdown(
        """
        Implementasi penelitian **Analisis Sentimen Program Makan Bergizi Gratis (MBG)
        pada Online News Menggunakan Support Vector Machine (SVM) dengan Optimasi
        Particle Swarm Optimization (PSO)**.

        **Alur:** Crawling (Elasticsearch) -> Preprocessing (Sastrawi) -> Pelabelan
        (Lexicon InSet) -> Ekstraksi Fitur (TF-IDF) -> Pemodelan (SVM & SVM+PSO) ->
        Evaluasi. Metode pembanding: SVM tanpa optimasi vs SVM+PSO (tuning C dan gamma).

        Seluruh tahap disimpan permanen di SQLite (data/skripsi.db) sehingga tidak
        hilang saat aplikasi di-restart. Kredensial ES dibaca dari variabel lingkungan.
        """
    )
