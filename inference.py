"""Layanan inferensi BPNN untuk klasifikasi kualitas air.

============================================================================
PETA PRESENTASI ALGORITMA & PERHITUNGAN BPNN (BACKEND PYTHON)
============================================================================
- Model Terpilih  : Model Acuan Jurnal (32) — export_dashboard/best_bpnn_model.keras
- Arsitektur BPNN : Input (20 fitur) -> Hidden Dense (32, ReLU) -> Dropout(0,2) -> Output Dense (1, Sigmoid)
- Total Parameter : 705 bobot & bias -> (20 x 32 + 32 = 672) + (32 x 1 + 1 = 33)
- Pelatihan Colab : Backpropagation + RMSprop (lr=0,001), Binary Cross-Entropy,
                    MinMaxScaler (0–1), SMOTETomek, EarlyStopping (konvergen epoch 179).

Fungsi Utama untuk Presentasi:
1. _apply_activation()      : Fungsi aktivasi ReLU(z)=max(0,z) & Sigmoid(z)=1/(1+e^-z)
2. predict_proba_portable() : Normalisasi MinMaxScaler + Forward Pass NumPy murni
3. predict_proba_matrix()   : Router inferensi (Keras .keras atau fallback NumPy)
4. predict_single()         : Klasifikasi 1 sampel, logit z, & sensitivitas fitur lokal
5. predict_batch_csv()      : Klasifikasi massal CSV, Confusion Matrix, & ROC-AUC
6. get_eda_analytics()      : Korelasi Pearson (r) & distribusi fitur Aman vs Tidak Aman
7. get_threshold_analysis() : Evaluasi trade-off Precision/Recall/F1 pada Testing Set
============================================================================
"""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

TREATMENT_METHODS: dict[str, str] = {
    "aluminium": "Optimasi dosis koagulan (alum) & kontrol pH flokulasi-sedimentasi",
    "ammonia": "Aerasi stripping, nitrifikasi biologis, atau breakpoint chlorination",
    "arsenic": "Adsorpsi media alumina aktif / besi oksida & Reverse Osmosis (RO)",
    "barium": "Pertukaran ion (ion exchange) kation atau Reverse Osmosis (RO)",
    "cadmium": "Presipitasi kimia (lime softening) & filtrasi Reverse Osmosis",
    "chloramine": "Penyesuaian dosis disinfeksi sekunder atau filtrasi karbon aktif granular (GAC)",
    "chromium": "Reduksi Cr(VI) ke Cr(III), koagulasi besi, & pertukaran ion",
    "copper": "Penyesuaian pH/alkalinitas anti-korosi pipa & filtrasi karbon/RO",
    "flouride": "Adsorpsi alumina aktif, bone char, atau Reverse Osmosis",
    "bacteria": "Disinfeksi UV dosis tinggi, klorinasi terkontrol, atau ultrafiltrasi",
    "viruses": "Ultrafiltrasi membran (UF) & disinfeksi UV / ozonasi",
    "lead": "Kontrol korosi ortofosfat, filtrasi karbon blok bersertifikat, atau RO",
    "nitrates": "Pertukaran ion selektif nitrat, denitrifikasi biologis, atau RO",
    "nitrites": "Oksidasi menjadi nitrat lalu pertukaran ion / Reverse Osmosis",
    "mercury": "Adsorpsi karbon aktif granular (GAC) & filtrasi membran RO",
    "perchlorate": "Resin pertukaran ion selektif perklorat atau bioreaktor anaerobik",
    "radium": "Pelunakan kation pertukaran ion, presipitasi kapur, atau RO",
    "selenium": "Koagulasi ferri klorida, adsorpsi besi oksida, atau Reverse Osmosis",
    "silver": "Filtrasi karbon aktif & penyesuaian media filter antibakteri",
    "uranium": "Resin pertukaran ion anionik & Reverse Osmosis",
}


# [ALGORITMA BPNN — FUNGSI AKTIVASI]
# - ReLU (Hidden Layer): max(0, x) -> menahan nilai negatif menjadi 0 untuk mempercepat konvergensi.
# - Sigmoid (Output Layer): 1 / (1 + e^-x) -> mengubah skor logit menjadi probabilitas P(Aman) di rentang [0, 1].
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

        self.scaler_type: str = str(self.portable.get("scaler_type", "standard"))
        self.scaler_min = (
            np.array(self.portable["scaler_min"], dtype=np.float64)
            if "scaler_min" in self.portable
            else np.zeros(len(self.feature_names), dtype=np.float64)
        )
        self.scaler_mean = np.array(
            self.portable.get("scaler_mean", np.zeros(len(self.feature_names))), dtype=np.float64
        )
        self.scaler_scale = np.array(self.portable["scaler_scale"], dtype=np.float64)

        self.keras_model: Any = None
        self.scaler: Any = None
        self.engine = "portable_numpy"
        self.fallback_reason: str | None = None
        self._clean_df: pd.DataFrame | None = None
        self._eda_cache: dict[str, Any] | None = None
        self._threshold_cache: dict[str, Any] | None = None
        self._safe_means_map: dict[str, float] | None = None
        self._score_dist_cache: dict[str, Any] | None = None

        # [ALGORITMA BPNN] Memuat model BPNN terlatih (.keras) dan MinMaxScaler (.pkl) hasil training Colab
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

    # [ALGORITMA BPNN — FORWARD PROPAGATION PORTABEL (NumPy Murni)]
    # Digunakan sebagai fallback jika TensorFlow tidak terpasang serta untuk verifikasi konsistensi bobot JSON:
    # 1) Normalisasi MinMaxScaler (0–1): x_scaled = x * scale_ + min_ (fit khusus data training)
    # 2) Forward pass tiap layer Dense: z = out @ kernel + bias, lalu aktivasi ReLU / Sigmoid
    #    (Dropout 0,2 nonaktif saat inferensi; BatchNormalization opsional untuk eksperimen lain)
    def predict_proba_portable(self, x_raw: np.ndarray) -> np.ndarray:
        """Menjalankan forward pass BPNN murni dengan NumPy dari bobot JSON portabel."""
        arr = np.asarray(x_raw, dtype=np.float64)
        if self.scaler_type == "minmax":
            out = arr * self.scaler_scale + self.scaler_min
        else:
            out = (arr - self.scaler_mean) / self.scaler_scale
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

    # [ALGORITMA BPNN — ROUTER INFERENSI UTAMA]
    # Jika engine Keras tersedia: transformasi input memakai scaler.pkl (MinMaxScaler) -> model.predict()
    # Jika tidak tersedia: jalankan predict_proba_portable() dengan hasil numerik identik (max diff = 0,0).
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

    # [ALGORITMA BPNN — KLASIFIKASI 1 SAMPEL, LOGIT z, & PERTURBATION SENSITIVITY]
    # 1) Hitung P(Aman) dari output Sigmoid dan P(Tidak Aman) = 1 - P(Aman)
    # 2) Keputusan biner: Aman (1) jika P(Aman) >= threshold (default 0,50), selainnya Tidak Aman (0)
    # 3) Perturbation: ganti tiap fitur ke median dataset -> delta = P_awal - P_median (Top 8 pengaruh lokal)
    # 4) Logit z = ln(p / (1 - p)) dan persentil posisi sampel dibanding 1.600 sampel Testing Set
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

        # Profil perbandingan sampel vs rata-rata air aman & baku mutu (Top 8)
        safe_means = self._get_safe_means_map()
        selected_names: list[str] = []
        for ex in exceedances:
            if ex["name"] not in selected_names:
                selected_names.append(ex["name"])
            if len(selected_names) >= 4:
                break
        for imp in impacts:
            if imp["name"] not in selected_names:
                selected_names.append(imp["name"])
            if len(selected_names) >= 8:
                break

        sample_profile: list[dict[str, Any]] = []
        for name in selected_names:
            idx_f = self.feature_names.index(name)
            meta = self.feature_meta_map[name]
            val = float(x_row[0, idx_f])
            guideline = float(meta["guideline"])
            safe_mean = float(safe_means.get(name, self.medians[idx_f]))
            exceeded = (val > 0.0) if guideline == 0.0 else (val > guideline)
            scale_max = max(val, safe_mean, guideline, 1e-6) * 1.12
            sample_profile.append(
                {
                    "name": name,
                    "label": meta["label"],
                    "unit": meta["unit"],
                    "value": round(val, 6),
                    "safe_mean": round(safe_mean, 6),
                    "guideline": guideline,
                    "exceeded": exceeded,
                    "scale_max": round(scale_max, 6),
                }
            )

        p_clip = min(max(prob_safe, 1e-6), 1.0 - 1e-6)
        logit_z = math.log(p_clip / (1.0 - p_clip))
        th_clip = min(max(float(threshold), 1e-6), 1.0 - 1e-6)
        threshold_logit = math.log(th_clip / (1.0 - th_clip))
        decision_margin = prob_safe - float(threshold)

        score_dist = self._get_score_distribution()
        sample_percentile = 50.0
        if score_dist and score_dist.get("test_probs"):
            arr_probs = np.asarray(score_dist["test_probs"], dtype=np.float64)
            sample_percentile = round(float(np.mean(arr_probs <= prob_safe) * 100.0), 1)

        return {
            "engine": self.engine,
            "threshold": round(float(threshold), 3),
            "prediction": prediction,
            "label": "Aman" if prediction == 1 else "Tidak Aman",
            "prob_safe": round(prob_safe, 6),
            "prob_unsafe": round(prob_unsafe, 6),
            "confidence": round(max(prob_safe, prob_unsafe), 6),
            "logit_z": round(logit_z, 4),
            "threshold_logit": round(threshold_logit, 4),
            "decision_margin": round(decision_margin, 6),
            "sample_percentile": sample_percentile,
            "score_distribution": score_dist["bins"] if score_dist else [],
            "exceedance_count": len(exceedances),
            "exceedances": exceedances,
            "top_impacts": impacts[:8],
            "sample_profile": sample_profile,
        }

    # [ALGORITMA BPNN — KLASIFIKASI MASSAL CSV & METRIK EVALUASI]
    # Membersihkan CSV (baris kosong/#NUM!/negatif) -> inferensi batch BPNN -> hitung metrik jika ada kolom is_safe:
    # Confusion Matrix [TN, FP; FN, TP], Accuracy, Precision, Recall, F1-Score, & ROC-AUC.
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

        lines = text.splitlines()
        detected_sep = ","
        if lines:
            first_line = lines[0].strip()
            first_lower = first_line.lower()
            if first_lower.startswith("sep=") and len(first_line) >= 5:
                directive_sep = first_line[4:].strip()
                if directive_sep in (";", ",", "\t", "|"):
                    detected_sep = directive_sep
                elif directive_sep.lower() == "\\t":
                    detected_sep = "\t"
                text = "\n".join(lines[1:])
            else:
                comma_cnt = first_line.count(",")
                semi_cnt = first_line.count(";")
                tab_cnt = first_line.count("\t")
                if semi_cnt > comma_cnt and semi_cnt >= 5:
                    detected_sep = ";"
                elif tab_cnt > comma_cnt and tab_cnt >= 5:
                    detected_sep = "\t"

        if not text.strip():
            raise ValueError("File CSV tidak memiliki header maupun data.")

        df = pd.read_csv(io.StringIO(text), sep=detected_sep)
        df.columns = [str(c).strip().lower() for c in df.columns]
        if "flouride" not in df.columns and "fluoride" in df.columns:
            df = df.rename(columns={"fluoride": "flouride"})

        missing_cols = [c for c in self.feature_names if c not in df.columns]
        if missing_cols:
            found_preview = ", ".join(list(df.columns)[:8])
            if len(df.columns) > 8:
                found_preview += f", ... (total {len(df.columns)} kolom)"
            raise ValueError(
                f"Kolom fitur tidak lengkap pada CSV. Kurang: {', '.join(missing_cols)}. "
                f"Kolom terbaca: [{found_preview}]"
            )

        raw_rows = len(df)
        work_df = df.copy()
        for col in self.feature_names:
            series = work_df[col]
            if series.dtype == "object" or str(series.dtype) == "string":
                cleaned_str = series.astype(str).str.strip()
                if detected_sep in (";", "\t"):
                    cleaned_str = cleaned_str.str.replace(",", ".", regex=False)
                work_df[col] = pd.to_numeric(cleaned_str, errors="coerce")
            else:
                work_df[col] = pd.to_numeric(series, errors="coerce")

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
        ground_truth_eval: dict[str, Any] | None = None
        if "is_safe" in valid_df.columns:
            gt = pd.to_numeric(valid_df["is_safe"], errors="coerce")
            gt_mask = gt.isin([0, 1])
            if gt_mask.any():
                y_true_gt = gt.loc[gt_mask].astype(int).values
                y_pred_gt = preds[gt_mask.values]
                y_prob_gt = probs[gt_mask.values]
                ground_truth_accuracy = round(float((y_true_gt == y_pred_gt).mean()), 4)
                tn_b, fp_b, fn_b, tp_b = confusion_matrix(y_true_gt, y_pred_gt, labels=[0, 1]).ravel()
                eval_dict: dict[str, Any] = {
                    "samples": int(len(y_true_gt)),
                    "accuracy": ground_truth_accuracy,
                    "precision": round(float(precision_score(y_true_gt, y_pred_gt, pos_label=1, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_true_gt, y_pred_gt, pos_label=1, zero_division=0)), 4),
                    "f1_score": round(float(f1_score(y_true_gt, y_pred_gt, pos_label=1, zero_division=0)), 4),
                    "confusion_matrix": [[int(tn_b), int(fp_b)], [int(fn_b), int(tp_b)]],
                    "roc_auc": None,
                    "roc_curve": None,
                }
                if len(np.unique(y_true_gt)) == 2:
                    roc_auc_val = round(float(roc_auc_score(y_true_gt, y_prob_gt)), 4)
                    fpr_arr, tpr_arr, _ = roc_curve(y_true_gt, y_prob_gt)
                    if len(fpr_arr) > 120:
                        sel = np.linspace(0, len(fpr_arr) - 1, 120, dtype=int)
                        fpr_arr = fpr_arr[sel]
                        tpr_arr = tpr_arr[sel]
                    eval_dict["roc_auc"] = roc_auc_val
                    eval_dict["roc_curve"] = {
                        "fpr": [round(float(v), 5) for v in fpr_arr],
                        "tpr": [round(float(v), 5) for v in tpr_arr],
                    }
                ground_truth_eval = eval_dict

        # Sebaran titik sampel CSV di kurva Sigmoid (maks 180 titik representatif)
        sample_indices = np.linspace(0, total_valid - 1, min(total_valid, 180), dtype=int)
        sigmoid_points = []
        for s_idx in sample_indices:
            p_val = float(probs[s_idx])
            p_clip = min(max(p_val, 1e-6), 1.0 - 1e-6)
            sigmoid_points.append(
                {
                    "row_index": int(s_idx) + 1,
                    "prob": round(p_val, 4),
                    "logit_z": round(math.log(p_clip / (1.0 - p_clip)), 3),
                    "pred": int(preds[s_idx]),
                }
            )

        # Kurva sensitivitas threshold pada hasil batch CSV (0.10 - 0.90)
        threshold_sensitivity = []
        for i_th in range(17):
            th_val = round(0.10 + 0.05 * i_th, 2)
            s_cnt = int((probs >= th_val).sum())
            u_cnt = int(total_valid - s_cnt)
            threshold_sensitivity.append(
                {
                    "threshold": th_val,
                    "safe_count": s_cnt,
                    "unsafe_count": u_cnt,
                    "safe_pct": round(s_cnt / total_valid * 100.0, 2),
                    "unsafe_pct": round(u_cnt / total_valid * 100.0, 2),
                }
            )

        confidence_tiers = {
            "high_safe": int((probs >= 0.80).sum()),
            "borderline": int(((probs > 0.20) & (probs < 0.80)).sum()),
            "high_unsafe": int((probs <= 0.20).sum()),
        }

        # Top 8 parameter paling sering melewati baku mutu pada CSV
        exceed_stats = []
        for idx_f, name in enumerate(self.feature_names):
            meta = self.feature_meta_map[name]
            guideline = float(meta["guideline"])
            col_vals = x_mat[:, idx_f]
            cnt = int((col_vals > 0.0).sum()) if guideline == 0.0 else int((col_vals > guideline).sum())
            exceed_stats.append(
                {
                    "name": name,
                    "label": meta["label"],
                    "unit": meta["unit"],
                    "guideline": guideline,
                    "count": cnt,
                    "pct": round(cnt / total_valid * 100.0, 2),
                }
            )
        exceed_stats.sort(key=lambda item: (item["pct"], item["count"]), reverse=True)
        top_exceedances = exceed_stats[:8]

        preview_cols = list(self.feature_names) + ["predicted_prob_safe", "predicted_is_safe", "predicted_label"]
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
            "ground_truth_eval": ground_truth_eval,
            "sigmoid_points": sigmoid_points,
            "threshold_sensitivity": threshold_sensitivity,
            "confidence_tiers": confidence_tiers,
            "top_exceedances": top_exceedances,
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
            "arsitektur_bpnn_waterquality.png": ("Arsitektur BPNN Acuan (20 → 32 → DO 0,2 → 1)", "Diagram topologi model terbaik menggunakan MinMaxScaler (0–1), aktivasi ReLU/Sigmoid, RMSprop, dan SMOTETomek."),
            "confusion_matrix_5_model_rmsprop.png": ("Confusion Matrix 5 Model BPNN (RMSprop)", "Perbandingan TN, FP, FN, dan TP pada Test Set (1.600 sampel) untuk seluruh 5 skenario arsitektur."),
            "kurva_roc_5_model_rmsprop.png": ("Perbandingan Kurva ROC — 5 Model RMSprop", "Kurva Receiver Operating Characteristic beserta skor AUC ke-5 skenario BPNN."),
            "kurva_training_5_model_rmsprop.png": ("Kurva Pelatihan 5 Model BPNN (RMSprop)", "Perkembangan Validation Loss dan Validation Accuracy per epoch hingga konvergensi terbaik."),
        }
        items: list[dict[str, str]] = []
        if self.figures_dir.exists():
            for path in sorted(self.figures_dir.glob("*.png")):
                title, desc = captions.get(path.name, (path.stem, "Visualisasi hasil eksperimen Colab."))
                items.append({"filename": path.name, "url": f"/figures/{path.name}", "title": title, "description": desc})
        return items

    def _load_clean_dataset(self) -> pd.DataFrame:
        """Memuat dan membersihkan dataset waterQuality1.csv identik dengan alur Colab."""
        if self._clean_df is not None:
            return self._clean_df

        csv_path = self.base_dir / "waterQuality1.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Dataset tidak ditemukan: {csv_path}")

        with csv_path.open("r", encoding="utf-8-sig", errors="replace") as f:
            header_line = f.readline()
        sep = ";" if header_line.count(";") > header_line.count(",") else ","

        df = pd.read_csv(csv_path, sep=sep, encoding="utf-8-sig")
        df.columns = [str(c).strip() for c in df.columns]
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].apply(lambda v: v.strip() if isinstance(v, str) else v)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna().copy()
        if self.metadata.get("dataset", {}).get("drop_negative_ammonia", True):
            df = df[(df[self.feature_names] >= 0).all(axis=1)].drop_duplicates().copy()
        for col in self.feature_names:
            df[col] = df[col].astype("float64")
        df["is_safe"] = df["is_safe"].astype("int64")
        self._clean_df = df.reset_index(drop=True)
        return self._clean_df

    def _get_safe_means_map(self) -> dict[str, float]:
        """Mengembalikan rata-rata tiap fitur khusus pada sampel Aman (is_safe = 1)."""
        if self._safe_means_map is not None:
            return self._safe_means_map
        try:
            df = self._load_clean_dataset()
            safe_df = df[df["is_safe"] == 1]
            self._safe_means_map = {col: float(safe_df[col].mean()) for col in self.feature_names}
        except Exception:
            self._safe_means_map = {name: float(self.medians[i]) for i, name in enumerate(self.feature_names)}
        return self._safe_means_map

    # [ANALISIS STATISTIK DATASET — KORELASI PEARSON & DISTRIBUSI KELAS]
    # Menghitung koefisien korelasi Pearson (r) tiap 20 fitur terhadap label biner is_safe (0/1)
    # serta histogram distribusi persentase kelas Aman vs Tidak Aman pada data bersih (7.996 sampel).
    def get_eda_analytics(self) -> dict[str, Any]:
        """Menghitung korelasi fitur terhadap is_safe serta distribusi Aman vs Tidak Aman per fitur."""
        if self._eda_cache is not None:
            return self._eda_cache

        df = self._load_clean_dataset()
        safe_df = df[df["is_safe"] == 1]
        unsafe_df = df[df["is_safe"] == 0]

        corr_series = df.corr(numeric_only=True)["is_safe"].drop("is_safe")
        correlations = [
            {
                "name": name,
                "label": self.feature_meta_map[name]["label"],
                "r": round(float(corr_series[name]), 4),
            }
            for name in self.feature_names
        ]
        correlations.sort(key=lambda item: abs(item["r"]), reverse=True)

        feature_distributions: dict[str, dict[str, Any]] = {}
        n_safe = max(1, len(safe_df))
        n_unsafe = max(1, len(unsafe_df))

        for name in self.feature_names:
            meta = self.feature_meta_map[name]
            f_min = float(df[name].min())
            f_max = float(df[name].max())
            if f_max <= f_min:
                f_max = f_min + 1.0
            edges = np.linspace(f_min, f_max, 13)
            c_safe, _ = np.histogram(safe_df[name].values, bins=edges)
            c_unsafe, _ = np.histogram(unsafe_df[name].values, bins=edges)

            bins = [
                {
                    "start": round(float(edges[i]), 5),
                    "end": round(float(edges[i + 1]), 5),
                    "count_safe": int(c_safe[i]),
                    "count_unsafe": int(c_unsafe[i]),
                    "pct_safe": round(float(c_safe[i]) / n_safe * 100.0, 2),
                    "pct_unsafe": round(float(c_unsafe[i]) / n_unsafe * 100.0, 2),
                }
                for i in range(len(edges) - 1)
            ]

            feature_distributions[name] = {
                "name": name,
                "label": meta["label"],
                "unit": meta["unit"],
                "guideline": float(meta["guideline"]),
                "reference_source": meta["reference_source"],
                "min": round(f_min, 6),
                "max": round(f_max, 6),
                "safe_mean": round(float(safe_df[name].mean()), 6),
                "safe_median": round(float(safe_df[name].median()), 6),
                "unsafe_mean": round(float(unsafe_df[name].mean()), 6),
                "unsafe_median": round(float(unsafe_df[name].median()), 6),
                "bins": bins,
            }

        self._eda_cache = {
            "clean_rows": int(len(df)),
            "safe_rows": int(len(safe_df)),
            "unsafe_rows": int(len(unsafe_df)),
            "correlations": correlations,
            "feature_distributions": feature_distributions,
        }
        return self._eda_cache

    # [EVALUASI TRADE-OFF THRESHOLD PADA TESTING SET]
    # Merekonstruksi Testing Set 20% (1.600 sampel, stratified random_state=42) lalu menghitung
    # Confusion Matrix (TN, FP, FN, TP), Accuracy, Precision, Recall, dan F1-Score di threshold 0,10–0,90.
    def get_threshold_analysis(self) -> dict[str, Any]:
        """Mengevaluasi Precision, Recall, F1-Score, Accuracy pada Test Set untuk threshold 0.10-0.90."""
        if self._threshold_cache is not None:
            return self._threshold_cache

        df = self._load_clean_dataset()
        x_all = df[self.feature_names].values
        y_all = df["is_safe"].values

        if self.metadata.get("dataset", {}).get("split", {}).get("test") == 1600:
            _, x_test, _, y_test = train_test_split(x_all, y_all, test_size=0.20, stratify=y_all, random_state=42)
        else:
            _, x_temp, _, y_temp = train_test_split(x_all, y_all, test_size=0.30, stratify=y_all, random_state=42)
            _, x_test, _, y_test = train_test_split(x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

        probs = self.predict_proba_matrix(x_test)
        thresholds = [round(0.10 + 0.05 * i, 2) for i in range(17)]

        points: list[dict[str, Any]] = []
        for th in thresholds:
            preds = (probs >= th).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
            points.append(
                {
                    "threshold": th,
                    "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                    "precision": round(float(precision_score(y_test, preds, pos_label=1, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_test, preds, pos_label=1, zero_division=0)), 4),
                    "f1_score": round(float(f1_score(y_test, preds, pos_label=1, zero_division=0)), 4),
                    "tn": int(tn),
                    "fp": int(fp),
                    "fn": int(fn),
                    "tp": int(tp),
                }
            )

        optimal = max(points, key=lambda p: (p["f1_score"], p["accuracy"]))
        default_050 = next((p for p in points if abs(p["threshold"] - 0.50) < 1e-6), points[len(points) // 2])

        self._threshold_cache = {
            "test_size": int(len(y_test)),
            "points": points,
            "optimal": optimal,
            "default_050": default_050,
        }
        return self._threshold_cache

    def _get_score_distribution(self) -> dict[str, Any] | None:
        """Menghitung distribusi probabilitas prediksi pada Test Set untuk referensi posisi sampel."""
        if self._score_dist_cache is not None:
            return self._score_dist_cache
        try:
            df = self._load_clean_dataset()
        except FileNotFoundError:
            return None

        x_all = df[self.feature_names].values
        y_all = df["is_safe"].values
        if self.metadata.get("dataset", {}).get("split", {}).get("test") == 1600:
            _, x_test, _, y_test = train_test_split(x_all, y_all, test_size=0.20, stratify=y_all, random_state=42)
        else:
            _, x_temp, _, y_temp = train_test_split(x_all, y_all, test_size=0.30, stratify=y_all, random_state=42)
            _, x_test, _, y_test = train_test_split(x_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

        probs = self.predict_proba_matrix(x_test)
        safe_probs = probs[y_test == 1]
        unsafe_probs = probs[y_test == 0]

        edges = np.linspace(0.0, 1.0, 13)
        c_safe, _ = np.histogram(safe_probs, bins=edges)
        c_unsafe, _ = np.histogram(unsafe_probs, bins=edges)

        n_safe = max(1, len(safe_probs))
        n_unsafe = max(1, len(unsafe_probs))
        bins = [
            {
                "start": round(float(edges[i]), 3),
                "end": round(float(edges[i + 1]), 3),
                "count_safe": int(c_safe[i]),
                "count_unsafe": int(c_unsafe[i]),
                "pct_safe": round(float(c_safe[i]) / n_safe * 100.0, 2),
                "pct_unsafe": round(float(c_unsafe[i]) / n_unsafe * 100.0, 2),
            }
            for i in range(len(edges) - 1)
        ]

        self._score_dist_cache = {
            "test_probs": probs.tolist(),
            "bins": bins,
        }
        return self._score_dist_cache

    # [ALGORITMA BPNN + GREEDY COUNTERFACTUAL] Optimasi Treatment Advisor:
    # Mencari kombinasi perubahan parameter air minimal yang menaikkan probabilitas BPNN >= threshold aman
    def recommend_treatment(
        self,
        features: dict[str, Any],
        threshold: float = 0.5,
        max_changes: int = 5,
    ) -> dict[str, Any]:
        """Mencari rekomendasi perubahan parameter minimal agar sampel air menjadi Aman menurut BPNN."""
        if not (0.05 <= threshold <= 0.95):
            raise ValueError("Threshold harus berada pada rentang 0.05 hingga 0.95.")
        if not (1 <= max_changes <= 8):
            raise ValueError("Maksimal perubahan harus berada pada rentang 1 hingga 8.")

        x_init = self._validate_single_features(features)
        initial_prob = float(self.predict_proba_matrix(x_init)[0])
        initial_dict = {name: round(float(x_init[0, i]), 6) for i, name in enumerate(self.feature_names)}

        if initial_prob >= threshold:
            return {
                "engine": self.engine,
                "threshold": round(float(threshold), 3),
                "initial_prob": round(initial_prob, 6),
                "final_prob": round(initial_prob, 6),
                "prob_gain": 0.0,
                "already_safe": True,
                "reached_safe": True,
                "steps": [],
                "trajectory": [
                    {
                        "step": 0,
                        "label": "Kondisi Awal",
                        "prob_safe": round(initial_prob, 6),
                        "action": "Sudah memenuhi ambang kelayakan",
                    }
                ],
                "initial_features": initial_dict,
                "recommended_features": initial_dict,
            }

        safe_means = self._get_safe_means_map()
        goal_prob = min(0.88, max(float(threshold) + 0.15, 0.70))

        cur_vec = x_init[0].copy()
        cur_prob = initial_prob
        used_indices: set[int] = set()
        steps: list[dict[str, Any]] = []
        trajectory: list[dict[str, Any]] = [
            {
                "step": 0,
                "label": "Awal",
                "prob_safe": round(initial_prob, 6),
                "action": "Kondisi awal sampel",
            }
        ]

        for step_num in range(1, max_changes + 1):
            candidates: list[tuple[int, float, np.ndarray]] = []
            for idx_f, name in enumerate(self.feature_names):
                if idx_f in used_indices:
                    continue
                meta = self.feature_meta_map[name]
                cur_val = float(cur_vec[idx_f])
                guideline = float(meta["guideline"])
                s_mean = float(safe_means.get(name, self.medians[idx_f]))
                s_med = float(self.medians[idx_f])
                f_max = float(meta["max"])

                raw_vals = [
                    0.0,
                    round(guideline * 0.5, 5),
                    round(guideline, 5),
                    round(s_med, 5),
                    round(s_mean, 5),
                    round(0.5 * (cur_val + s_mean), 5),
                ]
                seen_vals: set[float] = set()
                for cand_val in raw_vals:
                    cand_clamped = max(0.0, min(f_max, float(cand_val)))
                    if abs(cand_clamped - cur_val) < 1e-6:
                        continue
                    key_v = round(cand_clamped, 5)
                    if key_v in seen_vals:
                        continue
                    seen_vals.add(key_v)
                    vec_copy = cur_vec.copy()
                    vec_copy[idx_f] = cand_clamped
                    candidates.append((idx_f, cand_clamped, vec_copy))

            if not candidates:
                break

            cand_matrix = np.vstack([c[2] for c in candidates])
            cand_probs = self.predict_proba_matrix(cand_matrix)
            best_i = int(np.argmax(cand_probs))
            best_prob = float(cand_probs[best_i])
            gain = best_prob - cur_prob
            if gain < 0.005:
                break

            feat_idx, new_val, next_vec = candidates[best_i]
            feat_name = self.feature_names[feat_idx]
            meta = self.feature_meta_map[feat_name]
            old_val = float(cur_vec[feat_idx])
            action_type = "Turunkan" if new_val < old_val else "Sesuaikan / Naikkan"

            steps.append(
                {
                    "step": step_num,
                    "name": feat_name,
                    "label": meta["label"],
                    "unit": meta["unit"],
                    "guideline": float(meta["guideline"]),
                    "from_value": round(old_val, 5),
                    "to_value": round(new_val, 5),
                    "prob_before": round(cur_prob, 6),
                    "prob_after": round(best_prob, 6),
                    "delta_prob": round(gain, 6),
                    "action_type": action_type,
                    "treatment_method": TREATMENT_METHODS.get(feat_name, "Pengolahan air spesifik parameter"),
                }
            )
            trajectory.append(
                {
                    "step": step_num,
                    "label": f"+ {meta['label']}",
                    "prob_safe": round(best_prob, 6),
                    "action": f"{action_type} {meta['label']}: {round(old_val, 4)} -> {round(new_val, 4)} {meta['unit']}",
                }
            )

            cur_vec = next_vec
            cur_prob = best_prob
            used_indices.add(feat_idx)

            if cur_prob >= goal_prob:
                break

        rec_dict = {name: round(float(cur_vec[i]), 6) for i, name in enumerate(self.feature_names)}
        return {
            "engine": self.engine,
            "threshold": round(float(threshold), 3),
            "initial_prob": round(initial_prob, 6),
            "final_prob": round(cur_prob, 6),
            "prob_gain": round(cur_prob - initial_prob, 6),
            "already_safe": False,
            "reached_safe": cur_prob >= threshold,
            "steps": steps,
            "trajectory": trajectory,
            "initial_features": initial_dict,
            "recommended_features": rec_dict,
        }

    # [ALGORITMA BPNN] Klasifikasi real-time aliran data sensor (Live Telemetry) menggunakan model BPNN
    def get_telemetry_stream(
        self,
        count: int = 40,
        scenario: str = "mixed",
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Menghasilkan aliran pembacaan sensor nyata dari dataset untuk simulasi monitoring real-time."""
        if not (0.05 <= threshold <= 0.95):
            raise ValueError("Threshold harus berada pada rentang 0.05 hingga 0.95.")

        count = max(10, min(80, int(count)))
        df = self._load_clean_dataset()
        safe_df = df[df["is_safe"] == 1]
        unsafe_df = df[df["is_safe"] == 0]

        if scenario == "normal":
            sampled = safe_df.sample(n=min(count, len(safe_df)), replace=len(safe_df) < count)
        elif scenario == "critical":
            sampled = unsafe_df.sample(n=min(count, len(unsafe_df)), replace=len(unsafe_df) < count)
        elif scenario == "random":
            sampled = df.sample(n=min(count, len(df)))
        else:
            # Skenario mixed: mayoritas aman dengan lonjakan insiden kontaminasi berkala
            spike_count = max(4, count // 4)
            normal_count = count - spike_count
            s_part = safe_df.sample(n=normal_count, replace=len(safe_df) < normal_count).reset_index()
            u_part = unsafe_df.sample(n=spike_count, replace=len(unsafe_df) < spike_count).reset_index()

            rows_order = []
            spike_slots = {max(2, count // 5), max(4, count // 2), max(6, (count * 4) // 5)}
            s_idx, u_idx = 0, 0
            i = 0
            while len(rows_order) < count:
                if i in spike_slots and u_idx < len(u_part):
                    burst = min(2, len(u_part) - u_idx, count - len(rows_order))
                    for _ in range(burst):
                        rows_order.append(u_part.iloc[u_idx])
                        u_idx += 1
                elif s_idx < len(s_part):
                    rows_order.append(s_part.iloc[s_idx])
                    s_idx += 1
                elif u_idx < len(u_part):
                    rows_order.append(u_part.iloc[u_idx])
                    u_idx += 1
                i += 1
            sampled = pd.DataFrame(rows_order).set_index("index")

        x_mat = sampled[self.feature_names].values.astype(np.float64)
        probs = self.predict_proba_matrix(x_mat)
        preds = (probs >= threshold).astype(int)

        key_sensor_names = ["aluminium", "cadmium", "arsenic", "chloramine", "viruses", "nitrates"]
        readings: list[dict[str, Any]] = []

        for idx_r, (orig_idx, row) in enumerate(sampled.iterrows(), start=1):
            prob = float(probs[idx_r - 1])
            pred = int(preds[idx_r - 1])

            exceed_list = []
            for f_name in self.feature_names:
                meta = self.feature_meta_map[f_name]
                val = float(row[f_name])
                guide = float(meta["guideline"])
                if (val > 0.0) if guide == 0.0 else (val > guide):
                    ratio = None if guide == 0.0 else round(val / guide, 2)
                    exceed_list.append(
                        {
                            "name": f_name,
                            "label": meta["label"],
                            "unit": meta["unit"],
                            "value": round(val, 4),
                            "guideline": guide,
                            "ratio": ratio,
                        }
                    )
            exceed_list.sort(key=lambda item: (item["ratio"] is None, item["ratio"] or 0.0), reverse=True)

            key_sensors = []
            for s_name in key_sensor_names:
                meta = self.feature_meta_map[s_name]
                val = float(row[s_name])
                guide = float(meta["guideline"])
                key_sensors.append(
                    {
                        "name": s_name,
                        "label": meta["label"],
                        "unit": meta["unit"],
                        "value": round(val, 4),
                        "guideline": guide,
                        "exceeded": (val > 0.0) if guide == 0.0 else (val > guide),
                    }
                )

            readings.append(
                {
                    "seq": idx_r,
                    "dataset_row": int(orig_idx) + 1,
                    "prob_safe": round(prob, 4),
                    "prediction": pred,
                    "label": "Aman" if pred == 1 else "Tidak Aman",
                    "exceed_count": len(exceed_list),
                    "top_exceedances": exceed_list[:3],
                    "key_sensors": key_sensors,
                    "features": {f_name: round(float(row[f_name]), 6) for f_name in self.feature_names},
                }
            )

        return {
            "engine": self.engine,
            "scenario": scenario,
            "threshold": round(float(threshold), 3),
            "count": len(readings),
            "readings": readings,
        }
