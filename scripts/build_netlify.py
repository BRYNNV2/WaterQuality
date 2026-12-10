"""Membangun bundel statis siap-deploy ke Netlify pada folder dist/."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from inference import WaterQualityBPNNService  # noqa: E402

DIST_DIR = BASE_DIR / "dist"


def build_dist() -> None:
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    DIST_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Salin dashboard HTML & static assets
    shutil.copy2(BASE_DIR / "dashboard" / "index.html", DIST_DIR / "index.html")
    shutil.copytree(BASE_DIR / "dashboard" / "static", DIST_DIR / "static")

    # 2. Salin gambar EDA & evaluasi Colab
    figures_src = BASE_DIR / "figures"
    if figures_src.exists():
        shutil.copytree(figures_src, DIST_DIR / "figures")

    # 3. Salin model portabel & metadata, lalu bangkitkan static_analytics.json
    data_dir = DIST_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BASE_DIR / "export_dashboard" / "model_metadata.json", data_dir / "model_metadata.json")
    shutil.copy2(BASE_DIR / "export_dashboard" / "best_bpnn_portable.json", data_dir / "best_bpnn_portable.json")

    svc = WaterQualityBPNNService()
    eda = svc.get_eda_analytics()
    threshold_analysis = svc.get_threshold_analysis()
    score_dist = svc._get_score_distribution()
    safe_means = {k: round(float(v), 6) for k, v in svc._get_safe_means_map().items()}

    # Ambil pool sampel riil (60 Aman + 60 Tidak Aman) untuk Live Telemetry statis
    df = svc._load_clean_dataset()
    safe_df = df[df["is_safe"] == 1].sample(n=min(60, int((df["is_safe"] == 1).sum())), random_state=42)
    unsafe_df = df[df["is_safe"] == 0].sample(n=min(60, int((df["is_safe"] == 0).sum())), random_state=42)

    def pack_rows(sub_df) -> list[dict]:
        rows = []
        for orig_idx, row in sub_df.iterrows():
            rows.append(
                {
                    "dataset_row": int(orig_idx) + 1,
                    "features": {col: round(float(row[col]), 6) for col in svc.feature_names},
                }
            )
        return rows

    static_analytics = {
        "eda_analytics": eda,
        "threshold_analysis": threshold_analysis,
        "score_distribution": score_dist["bins"] if score_dist else [],
        "test_probs": [round(float(p), 4) for p in (score_dist["test_probs"] if score_dist else [])],
        "safe_means": safe_means,
        "layers": svc.get_architecture_layers(),
        "figures": svc.get_figures_catalog(),
        "telemetry_pool": {
            "safe": pack_rows(safe_df),
            "unsafe": pack_rows(unsafe_df),
        },
    }

    out_json = data_dir / "static_analytics.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(static_analytics, f, separators=(",", ":"), allow_nan=False)

    total_bytes = sum(p.stat().st_size for p in DIST_DIR.rglob("*") if p.is_file())
    print(f"Bundel Netlify berhasil dibuat di: {DIST_DIR}")
    print(f"Total ukuran dist/: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    build_dist()
