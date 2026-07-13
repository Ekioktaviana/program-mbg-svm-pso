"""Uji cepat pipeline dengan data sintetis (bukan bagian aplikasi)."""
import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import config
# percepat PSO untuk pengujian
config.PSO_PARTICLES, config.PSO_ITERATIONS, config.CV_FOLDS = 5, 4, 3

import pandas as pd
from src import preprocessing, labeling, features, modeling, evaluation
from sklearn.model_selection import train_test_split

# 1) Preprocessing
df = pd.DataFrame({
    "judul": ["Program MBG sangat bagus dan bermanfaat", "Banyak siswa keracunan akibat MBG",
              "MBG dilaksanakan di sekolah hari ini"] * 10,
    "isi": ["membantu gizi anak", "buruk dan mengecewakan", "berjalan biasa saja"] * 10,
})
df_pre = preprocessing.preprocess_dataframe(df)
assert "teks_bersih" in df_pre.columns and df_pre["teks_bersih"].str.len().sum() > 0
print("[OK] preprocessing:", df_pre["teks_bersih"].iloc[0])

# 2) Labeling pakai mini-lexicon sintetis (tanpa file InSet)
bobot = {"bagus": 4, "manfaat": 3, "bantu": 2, "gizi": 1,
         "buruk": -3, "racun": -4, "kecewa": -3}
df_lab = labeling.beri_label(df_pre, bobot=bobot)
print("[OK] labeling distribusi:", dict(df_lab["label"].value_counts()))

# 3) TF-IDF + 4) SVM baseline + 5) SVM+PSO + 6) Evaluasi
X, vec = features.fit_transform(df_lab["teks_bersih"], min_df=1)
y = df_lab["label"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

m1 = modeling.latih_svm_baseline(Xtr, ytr)
met1 = evaluation.evaluasi(yte, m1.predict(Xte))
print("[OK] SVM baseline:", {k: round(v, 3) for k, v in met1.items()})

m2, info = modeling.latih_svm_pso(Xtr, ytr, callback=lambda i, s: None)
met2 = evaluation.evaluasi(yte, m2.predict(Xte))
print("[OK] SVM+PSO:", {k: round(v, 3) for k, v in met2.items()}, "params:",
      {"C": round(info["C"], 3), "gamma": round(info["gamma"], 5)})
print("[OK] confusion matrix:\n", evaluation.matriks_kebingungan(yte, m2.predict(Xte), config.LABELS))
print("\nSEMUA TAHAP PIPELINE BERJALAN.")
