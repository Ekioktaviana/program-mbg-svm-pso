"""
Implementasi Particle Swarm Optimization (PSO) untuk menyetel hyperparameter
SVM (parameter C dan gamma).

Setiap partikel merepresentasikan posisi (x1, x2) pada ruang log2, di mana
C = 2^x1 dan gamma = 2^x2. Nilai fitness = akurasi rata-rata k-fold
cross-validation (semakin tinggi semakin baik).
"""
from __future__ import annotations
import numpy as np


class PSO:
    def __init__(self, fungsi_fitness, batas, n_partikel=15, n_iterasi=30,
                 w=0.7, c1=1.5, c2=1.5, random_state=42, callback=None):
        """
        fungsi_fitness : fungsi(posisi)->skor (semakin besar semakin baik)
        batas          : list pasangan (min, max) untuk tiap dimensi
        callback       : opsional, dipanggil tiap iterasi: callback(iter, gbest_skor)
        """
        self.fitness = fungsi_fitness
        self.batas = np.array(batas, dtype=float)
        self.dim = len(batas)
        self.n = n_partikel
        self.iter = n_iterasi
        self.w, self.c1, self.c2 = w, c1, c2
        self.callback = callback
        self.rng = np.random.default_rng(random_state)

    def optimasi(self):
        lo, hi = self.batas[:, 0], self.batas[:, 1]
        # inisialisasi posisi & kecepatan partikel
        X = self.rng.uniform(lo, hi, size=(self.n, self.dim))
        V = self.rng.uniform(-(hi - lo), (hi - lo), size=(self.n, self.dim)) * 0.1

        pbest = X.copy()
        pbest_skor = np.array([self.fitness(x) for x in X])
        g_idx = int(np.argmax(pbest_skor))
        gbest = pbest[g_idx].copy()
        gbest_skor = float(pbest_skor[g_idx])

        for it in range(self.iter):
            r1 = self.rng.random((self.n, self.dim))
            r2 = self.rng.random((self.n, self.dim))
            # perbarui kecepatan dan posisi
            V = (self.w * V
                 + self.c1 * r1 * (pbest - X)
                 + self.c2 * r2 * (gbest - X))
            X = np.clip(X + V, lo, hi)

            skor = np.array([self.fitness(x) for x in X])
            lebih_baik = skor > pbest_skor
            pbest[lebih_baik] = X[lebih_baik]
            pbest_skor[lebih_baik] = skor[lebih_baik]

            g_idx = int(np.argmax(pbest_skor))
            if pbest_skor[g_idx] > gbest_skor:
                gbest = pbest[g_idx].copy()
                gbest_skor = float(pbest_skor[g_idx])

            if self.callback:
                self.callback(it + 1, gbest_skor)

        return gbest, gbest_skor
