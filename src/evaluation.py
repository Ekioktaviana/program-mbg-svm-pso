"""
Modul evaluasi model: confusion matrix dan metrik accuracy, precision,
recall, F1-score.
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)


def evaluasi(y_true, y_pred, labels=None):
    """Menghitung metrik evaluasi (rata-rata weighted untuk multikelas)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def matriks_kebingungan(y_true, y_pred, labels):
    """Mengembalikan confusion matrix (numpy array) sesuai urutan labels."""
    return confusion_matrix(y_true, y_pred, labels=labels)


def laporan(y_true, y_pred, labels=None):
    return classification_report(y_true, y_pred, labels=labels, zero_division=0)
