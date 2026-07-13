"""
Modul pemodelan: SVM tanpa optimasi (baseline) dan SVM yang dioptimasi PSO.
"""
from __future__ import annotations
import os, sys
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score, StratifiedKFold

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.pso import PSO


def latih_svm_baseline(X, y, kernel=None, random_state=None):
    """Melatih SVM dengan parameter standar (default scikit-learn)."""
    kernel = kernel or config.SVM_KERNEL
    rs = config.RANDOM_STATE if random_state is None else random_state
    model = SVC(kernel=kernel, random_state=rs)
    model.fit(X, y)
    return model


def _fitness_factory(X, y, kernel, folds, random_state):
    """Membuat fungsi fitness PSO = akurasi rata-rata k-fold untuk (C, gamma)."""
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)

    def fitness(posisi):
        C = float(2.0 ** posisi[0])
        gamma = float(2.0 ** posisi[1])
        model = SVC(C=C, gamma=gamma, kernel=kernel, random_state=random_state)
        skor = cross_val_score(model, X, y, cv=skf, scoring="accuracy", n_jobs=-1)
        return float(np.mean(skor))

    return fitness


def latih_svm_pso(X, y, kernel=None, folds=None, callback=None):
    """
    Mengoptimasi parameter C dan gamma SVM menggunakan PSO, lalu melatih
    model akhir dengan parameter terbaik.

    Mengembalikan: (model, info) dengan info berisi C, gamma, dan akurasi CV terbaik.
    """
    kernel = kernel or config.SVM_KERNEL
    folds = folds or config.CV_FOLDS
    rs = config.RANDOM_STATE

    fitness = _fitness_factory(X, y, kernel, folds, rs)
    batas = [config.C_RANGE, config.GAMMA_RANGE]
    pso = PSO(
        fitness, batas,
        n_partikel=config.PSO_PARTICLES,
        n_iterasi=config.PSO_ITERATIONS,
        w=config.PSO_W, c1=config.PSO_C1, c2=config.PSO_C2,
        random_state=rs, callback=callback,
    )
    posisi_terbaik, skor_terbaik = pso.optimasi()
    C = float(2.0 ** posisi_terbaik[0])
    gamma = float(2.0 ** posisi_terbaik[1])

    model = SVC(C=C, gamma=gamma, kernel=kernel, random_state=rs)
    model.fit(X, y)
    info = {"C": C, "gamma": gamma, "akurasi_cv": skor_terbaik, "kernel": kernel}
    return model, info
