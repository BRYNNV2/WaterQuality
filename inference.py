"""Layanan inferensi BPNN untuk klasifikasi kualitas air."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _apply_activation(x: np.ndarray, act_name: str) -> np.ndarray:
    """Menerapkan fungsi aktivasi secara numerik menggunakan NumPy."""
    if act_name == "relu":
        return np.maximum(0.0, x)
    if act_name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))
    if act_name == "tanh":
        return np.tanh(x)
    if act_name == "linear":
        return x
    raise ValueError(f"Fungsi aktivasi tidak didukung: {act_name}")


class WaterQualityBPNNService:
    """Memuat model BPNN hasil ekspor Colab dan menjalankan inferensi serta analisis lokal."""

    def __init__(self, export_dir: str | Path = "export_dashboard", figures_dir: str | Path = "figures") -> None:
        self.base_dir = Path(__file__).resolve().parent
        self.export_dir = (self.base_dir / export_dir) if not Path(export_dir).is_absolute() else Path(export_dir)
        self.figures_dir = (self.base_dir / figures_dir) if not Path(figures_dir).is_absolute() else Path(figures_dir)

        metadata_path = self.export_dir / "model_metadata.json"
        portable_path = self.export_dir / "best_bpnn_portable.json"
        keras_path = self.export_dir / "best_bpnn_model.keras"
        scaler_path = self.export_dir / "scaler.pkl"

        with metadata_path.open("r", encoding="utf-8") as f:
            self.metadata: dict[str, Any] = json.load(f)

        with portable_path.open("r", encoding="utf-8") as f:
            self.portable: dict[str, Any] = json.load(f)

        self.feature_names: list[str] = list(self.portable["feature_names"])
        self.features_meta: list[dict[str, Any]] = list(self.metadata["features"])
        self.feature_meta_map: dict[str, dict[str, Any]] = {f["name"]: f for f in self.features_meta}
        self.medians = np.array([self.feature_meta_map[name]["median"] for name in self.feature_names], dtype=np.float64)

        self.scaler_mean = np.array(self.portable["scaler_mean"], dtype=np.float64)
        self.scaler_scale = np.array(self.portable["scaler_scale"], dtype=np.float64)

        self.keras_model: Any = None
        self.scaler: Any = None
        self.engine = "portable_numpy"
        self.fallback_reason: str | None = None

        if keras_path.exists() and scaler_path.exists():
            try:
                import joblib
                from tensorflow import keras

                self.scaler = joblib.load(scaler_path)
                self.keras_model = keras.models.load_model(keras_path, compile=False)
                self.engine = "keras"
            except Exception as exc:
                self.keras_model = None
                self.scaler = None
                self.engine = "portable_numpy"
                self.fallback_reason = str(exc)
        else:
            self.fallback_reason = "File best_bpnn_model.keras atau scaler.pkl tidak ditemukan."

    def predict_proba_portable(self, x_raw: np.ndarray) -> np.ndarray:
        """Menjalankan forward pass BPNN murni dengan NumPy dari bobot JSON portabel."""
        out = (np.asarray(x_raw, dtype=np.float64) - self.scaler_mean) / self.scaler_scale
        for layer in self.portable["layers"]:
            ltype = layer["type"]
            if ltype == "Dense":
                kernel = np.array(layer["kernel"], dtype=np.float64)
                bias = np.array(layer["bias"], dtype=np.float64)
                out = _apply_activation(out @ kernel + bias, layer["activation"])
            elif ltype == "BatchNormalization":
                gamma = np.array(layer["gamma"], dtype=np.float64)
                beta = np.array(layer["beta"], dtype=np.float64)
                m_mean = np.array(layer["moving_mean"], dtype=np.float64)
                m_var = np.array(layer["moving_variance"], dtype=np.float64)
                eps = float(layer["epsilon"])
                out = gamma * (out - m_mean) / np.sqrt(m_var + eps) + beta
            elif ltype == "Activation":
                out = _apply_activation(out, layer["activation"])
        return np.clip(out.ravel(), 0.0, 1.0)

    def predict_proba_matrix(self, x_raw: np.ndarray) -> np.ndarray:
        """Menjalankan inferensi probabilitas menggunakan engine aktif (Keras atau fallback NumPy)."""
        arr = np.asarray(x_raw, dtype=np.float64)
        if self.engine == "keras" and self.keras_model is not None and self.scaler is not None:
            scaled = self.scaler.transform(arr)
            probs = self.keras_model.predict(scaled, verbose=0).ravel()
            return np.clip(probs.astype(np.float64), 0.0, 1.0)
        return self.predict_proba_portable(arr)

    def _validate_single_features(self, features: dict[str, Any]) -> np.ndarray:
        missing = [name for name in self.feature_names if name not in features]
        if missing:
            raise ValueError(f"Fitur wajib belum lengkap: {', '.join(missing)}")

        values: list[float] = []
        for name in self.feature_names:
            raw_val = features[name]
            try:
                val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Nilai fitur '{name}' harus berupa angka valid.") from exc
            if not math.isfinite(val):
                raise ValueError(f"Nilai fitur '{name}' tidak boleh NaN atau tak terhingga.")
            if val < 0:
                raise ValueError(f"Nilai fitur '{name}' tidak boleh negatif ({val}).")
            values.append(val)
        return np.array([values], dtype=np.float64)

    def predict_single(self, features: dict[str, Any], threshold: float = 0.5) -> dict[str, Any]:
        """Memprediksi kelayakan 1 sampel air beserta analisis baku mutu dan dampak fitur lokal."""
        if not (0.05 <= threshold <= 0.95):
            raise ValueError("Threshold harus berada pada rentang 0.05 hingga 0.95.")

        x_row = self._validate_single_features(features)
        prob_safe = float(self.predict_proba_matrix(x_row)[0])
        prob_unsafe = 1.0 - prob_safe
        prediction = 1 if prob_safe >= threshold else 0

        # Evaluasi terhadap baku mutu referensi
        exceedances: list[dict[str, Any]] = []
        for idx, name in enumerate(self.feature_names):
            meta = self.feature_meta_map[name]
            val = float(x_row[0, idx])
            guideline = float(meta["guideline"])
            is_exceeded = (val > 0.0) if guideline == 0.0 else (val > guideline)
            if is_exceeded:
                ratio = None if guideline == 0.0 else round(val / guideline, 2)
                exceedances.append(
                    {
                        "name": name,
                        "label": meta["label"],
                        "unit": meta["unit"],
                        "value": round(val, 6),
                        "guideline": guideline,
                        "ratio": ratio,
                        "reference_source": meta["reference_source"],
                    }
                )
        exceedances.sort(key=lambda item: (item["ratio"] is None, item["ratio"] or 0.0), reverse=True)

        # Analisis dampak fitur lokal (baseline = median dataset, dijalankan dalam 1 batch)
        perturbed = np.repeat(x_row, len(self.feature_names), axis=0)
        for i in range(len(self.feature_names)):
            perturbed[i, i] = self.medians[i]
        perturbed_probs = self.predict_proba_matrix(perturbed)

        impacts: list[dict[str, Any]] = []
        for i, name in enumerate(self.feature_names):
            meta = self.feature_meta_map[name]
            delta = prob_safe - float(perturbed_probs[i])
            impacts.append(
                {
                    "name": name,
                    "label": meta["label"],
                    "unit": meta["unit"],
                    "value": round(float(x_row[0, i]), 6),
                    "median": round(float(self.medians[i]), 6),
                    "guideline": float(meta["guideline"]),
                    "delta": round(delta, 5),
                    "direction": "aman" if delta >= 0 else "tidak_aman",
                }
            )
        impacts.sort(key=lambda item: abs(item["delta"]), reverse=True)

        return {
            "engine": self.engine,
            "threshold": round(float(threshold), 3),
            "prediction": prediction,
            "label": "Aman" if prediction == 1 else "Tidak Aman",
            "prob_safe": round(prob_safe, 6),
            "prob_unsafe": round(prob_unsafe, 6),
            "confidence": round(max(prob_safe, prob_unsafe), 6),
            "exceedance_count": len(exceedances),
            "exceedances": exceedances,
            "top_impacts": impacts[:8],
        }

    def predict_batch_csv(self, csv_bytes: bytes, threshold: float = 0.5) -> dict[str, Any]:
        """Memproses file CSV batch dan mengembalikan ringkasan, preview tabel, serta CSV hasil."""
        if not (0.05 <= threshold <= 0.95):
            raise ValueError("Threshold harus berada pada rentang 0.05 hingga 0.95.")

        try:
            text = csv_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = csv_bytes.decode("latin-1", errors="replace")

        if not text.strip():
            raise ValueError("File CSV kosong.")

        df = pd.read_csv(io.StringIO(text))
        missing_cols = [c for c in self.feature_names if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Kolom fitur tidak lengkap pada CSV. Kurang: {', '.join(missing_cols)}")

        raw_rows = len(df)
        work_df = df.copy()
        for col in self.feature_names:
            work_df[col] = pd.to_numeric(work_df[col], errors="coerce")

        valid_mask = work_df[self.feature_names].notna().all(axis=1)
        for col in self.feature_names:
            valid_mask &= work_df[col] >= 0

        valid_df = work_df.loc[valid_mask].copy().reset_index(drop=True)
        dropped_rows = int(raw_rows - len(valid_df))
        if valid_df.empty:
            raise ValueError("Tidak ada baris numerik valid pada file CSV yang diunggah.")

        x_mat = valid_df[self.feature_names].values.astype(np.float64)
        probs = self.predict_proba_matrix(x_mat)
        preds = (probs >= threshold).astype(int)

        valid_df["predicted_prob_safe"] = np.round(probs, 6)
        valid_df["predicted_is_safe"] = preds
        valid_df["predicted_label"] = np.where(preds == 1, "Aman", "Tidak Aman")

        safe_count = int((preds == 1).sum())
        unsafe_count = int((preds == 0).sum())
        total_valid = len(valid_df)

        ground_truth_accuracy: float | None = None
        if "is_safe" in valid_df.columns:
            gt = pd.to_numeric(valid_df["is_safe"], errors="coerce")
            gt_mask = gt.isin([0, 1])
            if gt_mask.any():
                ground_truth_accuracy = round(float((gt.loc[gt_mask].astype(int).values == preds[gt_mask.values]).mean()), 4)

        preview_cols = self.feature_names[:5] + ["predicted_prob_safe", "predicted_is_safe", "predicted_label"]
        if "is_safe" in valid_df.columns:
            preview_cols.append("is_safe")

        preview_records = []
        for idx, row in valid_df.head(100).iterrows():
            rec: dict[str, Any] = {"row_index": int(idx) + 1}
            for col in preview_cols:
                val = row[col]
                if isinstance(val, (np.floating, float)):
                    rec[col] = round(float(val), 4)
                elif isinstance(val, (np.integer, int)):
                    rec[col] = int(val)
                else:
                    rec[col] = str(val)
            preview_records.append(rec)

        edges = np.linspace(0.0, 1.0, 11)
        counts, _ = np.histogram(probs, bins=edges)
        prob_histogram = [
            {
                "start": round(float(edges[i]), 2),
                "end": round(float(edges[i + 1]), 2),
                "count": int(counts[i]),
            }
            for i in range(len(counts))
        ]

        return {
            "engine": self.engine,
            "threshold": round(float(threshold), 3),
            "raw_rows": int(raw_rows),
            "valid_rows": int(total_valid),
            "dropped_rows": dropped_rows,
            "safe_count": safe_count,
            "unsafe_count": unsafe_count,
            "safe_pct": round(safe_count / total_valid * 100, 2),
            "ground_truth_accuracy": ground_truth_accuracy,
            "prob_histogram": prob_histogram,
            "preview_columns": preview_cols,
            "preview": preview_records,
            "csv_output": valid_df.to_csv(index=False),
        }

    def get_architecture_layers(self) -> list[dict[str, Any]]:
        """Merangkum detail layer yang diekspor untuk inspeksi pada dashboard."""
        input_dim = len(self.feature_names)
        summary: list[dict[str, Any]] = [
            {
                "name": "input_features",
                "type": "InputLayer",
                "output_shape": f"(None, {input_dim})",
                "activation": "-",
                "params": 0,
            }
        ]
        prev_dim = input_dim
        for layer in self.portable["layers"]:
            ltype = layer["type"]
            if ltype == "Dense":
                units = int(layer["units"])
                params = prev_dim * units + units
                summary.append(
                    {
                        "name": layer["name"],
                        "type": "Dense",
                        "output_shape": f"(None, {units})",
                        "activation": layer["activation"],
                        "params": params,
                    }
                )
                prev_dim = units
            elif ltype == "BatchNormalization":
                summary.append(
                    {
                        "name": layer["name"],
                        "type": "BatchNormalization",
                        "output_shape": f"(None, {prev_dim})",
                        "activation": "-",
                        "params": prev_dim * 4,
                    }
                )
            elif ltype == "Activation":
                summary.append(
                    {
                        "name": layer["name"],
                        "type": "Activation",
                        "output_shape": f"(None, {prev_dim})",
                        "activation": layer["activation"],
                        "params": 0,
                    }
                )
        return summary

    def get_figures_catalog(self) -> list[dict[str, str]]:
        """Mengembalikan daftar grafik PNG hasil ekspor Google Colab beserta keterangannya."""
        captions = {
            "01_distribusi_kelas.png": ("Distribusi Kelas Target", "Proporsi data Tidak Aman (88,61%) vs Aman (11,39%) yang memicu strategi Stratified Split dan Class Weight."),
            "02_distribusi_fitur.png": ("Distribusi 20 Fitur Numerik", "Histogram & kurva KDE seluruh parameter kimia, mikrobiologi, dan radiologis."),
            "03_korelasi_heatmap.png": ("Heatmap Korelasi Pearson", "Korelasi linear antar 20 fitur kualitas air dan variabel target is_safe."),
            "04_boxplot_outlier.png": ("Analisis Outlier 20 Fitur", "Sebaran kuartil dan nilai ekstrem tinggi yang dipertahankan sebagai sinyal pencemaran nyata."),
            "05_training_curves_all_models.png": ("Kurva Pelatihan 4 Model BPNN", "Perbandingan Training vs Validation Loss dan Accuracy untuk seluruh skenario eksperimen."),
            "06_confusion_matrices.png": ("Confusion Matrix 4 Model", "Perbandingan TP, TN, FP, dan FN pada Test Set untuk keempat arsitektur BPNN."),
            "07_roc_curves_comparison.png": ("Perbandingan Kurva ROC", "Kurva Receiver Operating Characteristic beserta skor AUC seluruh eksperimen."),
            "08_model_metrics_comparison.png": ("Perbandingan Metrik Evaluasi", "Ringkasan Accuracy, Precision, Recall, F1-Score, dan ROC-AUC antar model."),
        }
        items: list[dict[str, str]] = []
        if self.figures_dir.exists():
            for path in sorted(self.figures_dir.glob("*.png")):
                title, desc = captions.get(path.name, (path.stem, "Visualisasi hasil eksperimen Colab."))
                items.append({"filename": path.name, "url": f"/figures/{path.name}", "title": title, "description": desc})
        return items
