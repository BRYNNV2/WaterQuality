/**
 * ============================================================================
 * PETA PRESENTASI ALGORITMA & PERHITUNGAN BPNN (HYDROBPNN — SISI BROWSER)
 * ============================================================================
 * Model Terpilih : Model Acuan Jurnal (32)
 * Arsitektur     : Input (20 fitur) -> Hidden Dense (32, ReLU) -> Dropout(0,2)
 *                  -> Output Dense (1, Sigmoid)
 * Total Parameter: 705 bobot & bias -> (20 x 32 + 32 = 672) + (32 x 1 + 1 = 33)
 * Pelatihan      : Backpropagation dengan optimizer RMSprop (lr = 0,001),
 *                  loss Binary Cross-Entropy, resampling SMOTETomek,
 *                  dan normalisasi MinMaxScaler (0–1) di Google Colab.
 *
 * Indeks Fungsi Penting untuk Tanya-Jawab Presentasi:
 * 1. applyActivationVal() : Rumus ReLU(z) = max(0, z) & Sigmoid(z) = 1/(1+e^-z)
 * 2. predictProbaMatrix() : Normalisasi MinMaxScaler + Forward Propagation BPNN
 * 3. predictSingle()      : Aturan threshold, Logit z, & Sensitivitas Fitur Lokal
 * 4. computeRocData()     : Kurva ROC (TPR vs FPR) & ROC-AUC (Aturan Trapesium)
 * 5. predictBatchCsv()    : Cleaning CSV, inferensi massal, & Confusion Matrix
 * ============================================================================
 */
(() => {
  "use strict";

  const TREATMENT_METHODS = {
    aluminium: "Optimasi dosis koagulan (alum) & kontrol pH flokulasi-sedimentasi",
    ammonia: "Aerasi stripping, nitrifikasi biologis, atau breakpoint chlorination",
    arsenic: "Adsorpsi media alumina aktif / besi oksida & Reverse Osmosis (RO)",
    barium: "Pertukaran ion (ion exchange) kation atau Reverse Osmosis (RO)",
    cadmium: "Presipitasi kimia (lime softening) & filtrasi Reverse Osmosis",
    chloramine: "Penyesuaian dosis disinfeksi sekunder atau filtrasi karbon aktif granular (GAC)",
    chromium: "Reduksi Cr(VI) ke Cr(III), koagulasi besi, & pertukaran ion",
    copper: "Penyesuaian pH/alkalinitas anti-korosi pipa & filtrasi karbon/RO",
    flouride: "Adsorpsi alumina aktif, bone char, atau Reverse Osmosis",
    bacteria: "Disinfeksi UV dosis tinggi, klorinasi terkontrol, atau ultrafiltrasi",
    viruses: "Ultrafiltrasi membran (UF) & disinfeksi UV / ozonasi",
    lead: "Kontrol korosi ortofosfat, filtrasi karbon blok bersertifikat, atau RO",
    nitrates: "Pertukaran ion selektif nitrat, denitrifikasi biologis, atau RO",
    nitrites: "Oksidasi menjadi nitrat lalu pertukaran ion / Reverse Osmosis",
    mercury: "Adsorpsi karbon aktif granular (GAC) & filtrasi membran RO",
    perchlorate: "Resin pertukaran ion selektif perklorat atau bioreaktor anaerobik",
    radium: "Pelunakan kation pertukaran ion, presipitasi kapur, atau RO",
    selenium: "Koagulasi ferri klorida, adsorpsi besi oksida, atau Reverse Osmosis",
    silver: "Filtrasi karbon aktif & penyesuaian media filter antibakteri",
    uranium: "Resin pertukaran ion anionik & Reverse Osmosis",
  };

  let _ready = false;
  let _metadata = null;
  let _portable = null;
  let _analytics = null;
  let _featureNames = [];
  let _featureMetaMap = {};
  let _medians = [];

  // [ALGORITMA BPNN — FUNGSI AKTIVASI]
  // - ReLU (Hidden Layer): f(z) = max(0, z) -> menyaring sinyal negatif menjadi 0 agar gradien tidak mudah hilang.
  // - Sigmoid (Output Layer): σ(z) = 1 / (1 + e^-z) -> memetakan skor logit ke probabilitas P(Aman) ∈ [0, 1].
  //   (nilai z di-clip pada [-60, 60] untuk mencegah overflow numerik saat menghitung Math.exp)
  function applyActivationVal(v, actName) {
    if (actName === "relu") return v > 0 ? v : 0;
    if (actName === "sigmoid") {
      const clipped = Math.max(-60, Math.min(60, v));
      return 1 / (1 + Math.exp(-clipped));
    }
    if (actName === "tanh") return Math.tanh(v);
    if (actName === "linear") return v;
    throw new Error(`Aktivasi tidak didukung: ${actName}`);
  }

  // [ALGORITMA BPNN — FORWARD PROPAGATION]
  // Menjalankan perhitungan maju BPNN di browser menggunakan bobot (W) dan bias (b) hasil Backpropagation dari Colab.
  // Tahapan: Input (20 fitur) -> Normalisasi MinMaxScaler (0–1) -> Hidden Layer (32 ReLU) -> Output (1 Sigmoid).
  function predictProbaMatrix(rows) {
    if (!_portable) throw new Error("Model portabel belum dimuat.");
    const mean = _portable.scaler_mean || [];
    const minArr = _portable.scaler_min || [];
    const scale = _portable.scaler_scale;
    const isMinMax = _portable.scaler_type === "minmax";
    const nFeat = _featureNames.length;

    // [LANGKAH 1 — PREPROCESSING NORMALISASI MinMaxScaler (0–1)]
    // Rumus MinMaxScaler (scikit-learn): x_scaled = x * scale + min_
    // (ekuivalen dengan (x - x_min) / (x_max - x_min) menggunakan parameter hasil fit pada data training saja)
    let current = rows.map((row) => {
      const scaled = new Array(nFeat);
      for (let j = 0; j < nFeat; j++) {
        scaled[j] = isMinMax ? row[j] * scale[j] + minArr[j] : (row[j] - mean[j]) / scale[j];
      }
      return scaled;
    });

    // [LANGKAH 2 — FORWARD PASS ANTAR-LAYER]
    // Catatan Dropout(0,2): Hanya aktif saat training (mematikan 20% neuron secara acak untuk cegah overfitting).
    // Saat inferensi/prediksi di aplikasi, layer Dropout otomatis dilewati (nonaktif).
    for (const layer of _portable.layers) {
      if (layer.type === "Dense") {
        // Perkalian matriks Dense: z_j = bias_j + Σ(input_i * kernel[i][j]), lalu dikenai aktivasi ReLU / Sigmoid
        const kernel = layer.kernel;
        const bias = layer.bias;
        const units = layer.units;
        const act = layer.activation;
        current = current.map((vec) => {
          const out = new Array(units);
          const inLen = vec.length;
          for (let j = 0; j < units; j++) {
            let acc = bias[j];
            for (let i = 0; i < inLen; i++) {
              acc += vec[i] * kernel[i][j];
            }
            out[j] = applyActivationVal(acc, act);
          }
          return out;
        });
      } else if (layer.type === "BatchNormalization") {
        // [OPSIONAL — Eksperimen Model 3 & 4] Rumus BatchNormalization: gamma * (x - mean) / sqrt(var + eps) + beta
        const gamma = layer.gamma;
        const beta = layer.beta;
        const mMean = layer.moving_mean;
        const mVar = layer.moving_variance;
        const eps = layer.epsilon;
        current = current.map((vec) =>
          vec.map((val, j) => gamma[j] * ((val - mMean[j]) / Math.sqrt(mVar[j] + eps)) + beta[j])
        );
      } else if (layer.type === "Activation") {
        const act = layer.activation;
        current = current.map((vec) => vec.map((val) => applyActivationVal(val, act)));
      }
    }

    // [LANGKAH 3 — OUTPUT PROBABILITAS] Hasil akhir output layer Sigmoid dibatasi pada rentang [0, 1] sebagai P(Aman)
    return current.map((vec) => Math.max(0, Math.min(1, vec[0])));
  }

  function validateSingleFeatures(features) {
    const missing = _featureNames.filter((name) => !(name in features));
    if (missing.length) {
      throw new Error(`Fitur wajib belum lengkap: ${missing.join(", ")}`);
    }
    return _featureNames.map((name) => {
      const val = Number(features[name]);
      if (!Number.isFinite(val)) {
        throw new Error(`Nilai fitur '${name}' harus berupa angka valid.`);
      }
      if (val < 0) {
        throw new Error(`Nilai fitur '${name}' tidak boleh negatif (${val}).`);
      }
      return val;
    });
  }

  function roundTo(val, digits) {
    const f = Math.pow(10, digits);
    return Math.round(val * f) / f;
  }

  // [ALGORITMA BPNN — KLASIFIKASI 1 SAMPEL & ANALISIS INTERPRETASI]
  function predictSingle(features, threshold = 0.5) {
    if (threshold < 0.05 || threshold > 0.95) {
      throw new Error("Threshold harus berada pada rentang 0.05 hingga 0.95.");
    }
    const xRow = validateSingleFeatures(features);

    // Aturan Keputusan Biner:
    // - P(Aman) = hasil output Sigmoid BPNN
    // - P(Tidak Aman) = 1 - P(Aman)
    // - Jika P(Aman) >= threshold (default 0,50) -> Kelas 1 (Aman), selainnya -> Kelas 0 (Tidak Aman)
    const probSafe = predictProbaMatrix([xRow])[0];
    const probUnsafe = 1 - probSafe;
    const prediction = probSafe >= threshold ? 1 : 0;

    // [PEMBANDING BAKU MUTU] Mengecek pelanggaran batas aman referensi (WHO/US EPA/Permenkes/Dataset)
    // dengan rasio = nilai / baku_mutu. Catatan: ini HANYA pembanding visual, bukan penentu kelas BPNN.
    const exceedances = [];
    for (let idx = 0; idx < _featureNames.length; idx++) {
      const name = _featureNames[idx];
      const meta = _featureMetaMap[name];
      const val = xRow[idx];
      const guideline = Number(meta.guideline);
      const isExceeded = guideline === 0 ? val > 0 : val > guideline;
      if (isExceeded) {
        exceedances.push({
          name,
          label: meta.label,
          unit: meta.unit,
          value: roundTo(val, 6),
          guideline,
          ratio: guideline === 0 ? null : roundTo(val / guideline, 2),
          reference_source: meta.reference_source,
        });
      }
    }
    exceedances.sort((a, b) => {
      const aNull = a.ratio === null ? 1 : 0;
      const bNull = b.ratio === null ? 1 : 0;
      if (aNull !== bNull) return bNull - aNull;
      return (b.ratio || 0) - (a.ratio || 0);
    });

    // [ANALISIS SENSITIVITAS FITUR LOKAL — PERTURBATION]
    // Mengukur pengaruh tiap parameter terhadap keputusan BPNN pada sampel ini:
    // Setiap fitur ke-i diganti nilainya ke median dataset (baseline), lalu dihitung:
    // delta = P_awal - P_median -> positif (+) artinya nilai saat ini mendorong ke Aman; negatif (-) ke Tidak Aman.
    const perturbed = _featureNames.map((_, i) => {
      const copy = xRow.slice();
      copy[i] = _medians[i];
      return copy;
    });
    const perturbedProbs = predictProbaMatrix(perturbed);

    const impacts = _featureNames.map((name, i) => {
      const meta = _featureMetaMap[name];
      const delta = probSafe - perturbedProbs[i];
      return {
        name,
        label: meta.label,
        unit: meta.unit,
        value: roundTo(xRow[i], 6),
        median: roundTo(_medians[i], 6),
        guideline: Number(meta.guideline),
        delta: roundTo(delta, 5),
        direction: delta >= 0 ? "aman" : "tidak_aman",
      };
    });
    impacts.sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta));

    const safeMeans = _analytics?.safe_means || {};
    const selectedNames = [];
    for (const ex of exceedances) {
      if (!selectedNames.includes(ex.name)) selectedNames.push(ex.name);
      if (selectedNames.length >= 4) break;
    }
    for (const imp of impacts) {
      if (!selectedNames.includes(imp.name)) selectedNames.push(imp.name);
      if (selectedNames.length >= 8) break;
    }

    const sampleProfile = selectedNames.map((name) => {
      const idxF = _featureNames.indexOf(name);
      const meta = _featureMetaMap[name];
      const val = xRow[idxF];
      const guideline = Number(meta.guideline);
      const safeMean = Number(safeMeans[name] ?? _medians[idxF]);
      const exceeded = guideline === 0 ? val > 0 : val > guideline;
      const scaleMax = Math.max(val, safeMean, guideline, 1e-6) * 1.12;
      return {
        name,
        label: meta.label,
        unit: meta.unit,
        value: roundTo(val, 6),
        safe_mean: roundTo(safeMean, 6),
        guideline,
        exceeded,
        scale_max: roundTo(scaleMax, 6),
      };
    });

    // [PERHITUNGAN LOGIT z, MARGIN THRESHOLD, & PERSENTIL TEST SET]
    // - Logit z = ln(p / (1 - p)) adalah invers dari fungsi Sigmoid untuk memplot posisi sampel di kurva σ(z)
    // - decision_margin = P(Aman) - threshold -> positif jika di atas ambang Aman, negatif jika di bawah ambang
    const pClip = Math.min(Math.max(probSafe, 1e-6), 1 - 1e-6);
    const logitZ = Math.log(pClip / (1 - pClip));
    const thClip = Math.min(Math.max(threshold, 1e-6), 1 - 1e-6);
    const thresholdLogit = Math.log(thClip / (1 - thClip));
    const decisionMargin = probSafe - threshold;

    // Hitung persentil skor sampel dibanding distribusi 1.600 sampel Testing Set
    const testProbs = _analytics?.test_probs || [];
    let samplePercentile = 50.0;
    if (testProbs.length) {
      let leCount = 0;
      for (const tp of testProbs) {
        if (tp <= probSafe) leCount += 1;
      }
      samplePercentile = roundTo((leCount / testProbs.length) * 100, 1);
    }

    return {
      engine: "portable_browser",
      threshold: roundTo(threshold, 3),
      prediction,
      label: prediction === 1 ? "Aman" : "Tidak Aman",
      prob_safe: roundTo(probSafe, 6),
      prob_unsafe: roundTo(probUnsafe, 6),
      confidence: roundTo(Math.max(probSafe, probUnsafe), 6),
      logit_z: roundTo(logitZ, 4),
      threshold_logit: roundTo(thresholdLogit, 4),
      decision_margin: roundTo(decisionMargin, 6),
      sample_percentile: samplePercentile,
      score_distribution: _analytics?.score_distribution || [],
      exceedance_count: exceedances.length,
      exceedances,
      top_impacts: impacts.slice(0, 8),
      sample_profile: sampleProfile,
    };
  }

  function parseCsvLine(line, sep) {
    const out = [];
    let cur = "";
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"') {
        if (inQuotes && line[i + 1] === '"') {
          cur += '"';
          i += 1;
        } else {
          inQuotes = !inQuotes;
        }
      } else if (ch === sep && !inQuotes) {
        out.push(cur);
        cur = "";
      } else {
        cur += ch;
      }
    }
    out.push(cur);
    return out;
  }

  // [METRIK EVALUASI — KURVA ROC & SKOR ROC-AUC]
  // 1) Mengurutkan sampel berdasarkan probabilitas P(Aman) dari tertinggi ke terendah
  // 2) Menghitung TPR = TP / (TP + FN) dan FPR = FP / (FP + TN) di setiap titik ambang skor
  // 3) Menghitung luas di bawah kurva (ROC-AUC) memakai Aturan Trapesium: Σ (FPR_k - FPR_{k-1}) * (TPR_k + TPR_{k-1}) / 2
  function computeRocData(yTrue, yProb) {
    const pairs = yTrue.map((y, i) => ({ y, p: yProb[i] })).sort((a, b) => b.p - a.p);
    const totalPos = yTrue.filter((y) => y === 1).length;
    const totalNeg = yTrue.length - totalPos;
    if (totalPos === 0 || totalNeg === 0) return null;

    const fpr = [0];
    const tpr = [0];
    let tp = 0;
    let fp = 0;
    let i = 0;
    while (i < pairs.length) {
      const score = pairs[i].p;
      while (i < pairs.length && pairs[i].p === score) {
        if (pairs[i].y === 1) tp += 1;
        else fp += 1;
        i += 1;
      }
      fpr.push(roundTo(fp / totalNeg, 5));
      tpr.push(roundTo(tp / totalPos, 5));
    }

    let auc = 0;
    for (let k = 1; k < fpr.length; k++) {
      auc += (fpr[k] - fpr[k - 1]) * ((tpr[k] + tpr[k - 1]) / 2);
    }

    let outFpr = fpr;
    let outTpr = tpr;
    if (fpr.length > 120) {
      outFpr = [];
      outTpr = [];
      for (let s = 0; s < 120; s++) {
        const idx = Math.round((s * (fpr.length - 1)) / 119);
        outFpr.push(fpr[idx]);
        outTpr.push(tpr[idx]);
      }
    }
    return {
      roc_auc: roundTo(auc, 4),
      roc_curve: { fpr: outFpr, tpr: outTpr },
    };
  }

  // [ALGORITMA BPNN — KLASIFIKASI MASSAL FILE CSV & EVALUASI GROUND TRUTH]
  // Alur: Deteksi delimiter (, / ; / tab) -> Cleaning (#NUM!, kosong, negatif) -> Inferensi batch BPNN
  // -> Hitung Confusion Matrix [TN, FP; FN, TP], Accuracy, Precision, Recall, F1, ROC-AUC (jika kolom is_safe ada)
  // -> Bentuk sebaran kurva Sigmoid, sensitivitas threshold (0,10–0,90), dan top pelanggaran baku mutu.
  function predictBatchCsv(csvText, threshold = 0.5) {
    if (threshold < 0.05 || threshold > 0.95) {
      throw new Error("Threshold harus berada pada rentang 0.05 hingga 0.95.");
    }
    let text = String(csvText || "").replace(/^\uFEFF/, "");
    if (!text.trim()) {
      throw new Error("File CSV kosong.");
    }

    let lines = text.split(/\r?\n/).filter((l) => l.trim().length > 0);
    let detectedSep = ",";
    if (lines.length) {
      const firstLine = lines[0].trim();
      if (firstLine.toLowerCase().startsWith("sep=") && firstLine.length >= 5) {
        const dirSep = firstLine.slice(4).trim();
        if ([";", ",", "\t", "|"].includes(dirSep)) detectedSep = dirSep;
        else if (dirSep.toLowerCase() === "\\t") detectedSep = "\t";
        lines = lines.slice(1);
      } else {
        const commaCnt = (firstLine.match(/,/g) || []).length;
        const semiCnt = (firstLine.match(/;/g) || []).length;
        const tabCnt = (firstLine.match(/\t/g) || []).length;
        if (semiCnt > commaCnt && semiCnt >= 5) detectedSep = ";";
        else if (tabCnt > commaCnt && tabCnt >= 5) detectedSep = "\t";
      }
    }

    if (lines.length < 2) {
      throw new Error("File CSV tidak memiliki header atau baris data.");
    }

    const rawHeaders = parseCsvLine(lines[0], detectedSep).map((h) => h.trim().toLowerCase());
    if (!rawHeaders.includes("flouride") && rawHeaders.includes("fluoride")) {
      rawHeaders[rawHeaders.indexOf("fluoride")] = "flouride";
    }

    const colIndexMap = {};
    rawHeaders.forEach((h, idx) => {
      if (!(h in colIndexMap)) colIndexMap[h] = idx;
    });

    const missingCols = _featureNames.filter((c) => !(c in colIndexMap));
    if (missingCols.length) {
      const previewCols = rawHeaders.slice(0, 8).join(", ") + (rawHeaders.length > 8 ? `, ... (total ${rawHeaders.length} kolom)` : "");
      throw new Error(`Kolom fitur tidak lengkap pada CSV. Kurang: ${missingCols.join(", ")}. Kolom terbaca: [${previewCols}]`);
    }

    const rawRows = lines.length - 1;
    const validRows = [];
    const validGt = [];
    const hasGtCol = "is_safe" in colIndexMap;

    for (let r = 1; r < lines.length; r++) {
      const cells = parseCsvLine(lines[r], detectedSep);
      const vec = new Array(_featureNames.length);
      let ok = true;
      for (let c = 0; c < _featureNames.length; c++) {
        const colName = _featureNames[c];
        let rawVal = (cells[colIndexMap[colName]] ?? "").trim();
        if (detectedSep === ";" || detectedSep === "\t") {
          rawVal = rawVal.replace(",", ".");
        }
        if (rawVal === "" || rawVal.toUpperCase() === "#NUM!") {
          ok = false;
          break;
        }
        const num = Number(rawVal);
        if (!Number.isFinite(num) || num < 0) {
          ok = false;
          break;
        }
        vec[c] = num;
      }
      if (ok) {
        validRows.push(vec);
        if (hasGtCol) {
          const gtRaw = (cells[colIndexMap.is_safe] ?? "").trim();
          const gtNum = Number(gtRaw);
          validGt.push(gtRaw !== "" && (gtNum === 0 || gtNum === 1) ? gtNum : null);
        }
      }
    }

    const totalValid = validRows.length;
    const droppedRows = rawRows - totalValid;
    if (totalValid === 0) {
      throw new Error("Tidak ada baris numerik valid pada file CSV yang diunggah.");
    }

    const probs = predictProbaMatrix(validRows);
    const preds = probs.map((p) => (p >= threshold ? 1 : 0));

    let safeCount = 0;
    for (const p of preds) {
      if (p === 1) safeCount += 1;
    }
    const unsafeCount = totalValid - safeCount;

    let groundTruthAccuracy = null;
    let groundTruthEval = null;
    if (hasGtCol) {
      const gtIdx = [];
      for (let i = 0; i < totalValid; i++) {
        if (validGt[i] === 0 || validGt[i] === 1) gtIdx.push(i);
      }
      if (gtIdx.length) {
        let tn = 0, fp = 0, fn = 0, tp = 0;
        const yTrueGt = [];
        const yProbGt = [];
        for (const idx of gtIdx) {
          const yt = validGt[idx];
          const yp = preds[idx];
          yTrueGt.push(yt);
          yProbGt.push(probs[idx]);
          if (yt === 0 && yp === 0) tn += 1;
          else if (yt === 0 && yp === 1) fp += 1;
          else if (yt === 1 && yp === 0) fn += 1;
          else if (yt === 1 && yp === 1) tp += 1;
        }
        // Rumus Metrik Evaluasi Klasifikasi Biner dari Confusion Matrix (TN, FP, FN, TP):
        // - Accuracy  = (TP + TN) / N
        // - Precision = TP / (TP + FP)
        // - Recall    = TP / (TP + FN)
        // - F1-Score  = 2 * (Precision * Recall) / (Precision + Recall)
        groundTruthAccuracy = roundTo((tp + tn) / gtIdx.length, 4);
        const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
        const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
        const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
        const rocRes = computeRocData(yTrueGt, yProbGt);
        groundTruthEval = {
          samples: gtIdx.length,
          accuracy: groundTruthAccuracy,
          precision: roundTo(prec, 4),
          recall: roundTo(rec, 4),
          f1_score: roundTo(f1, 4),
          confusion_matrix: [[tn, fp], [fn, tp]],
          roc_auc: rocRes ? rocRes.roc_auc : null,
          roc_curve: rocRes ? rocRes.roc_curve : null,
        };
      }
    }

    const previewCols = [..._featureNames, "predicted_prob_safe", "predicted_is_safe", "predicted_label"];
    if (hasGtCol) previewCols.push("is_safe");

    const preview = [];
    for (let i = 0; i < Math.min(100, totalValid); i++) {
      const rec = { row_index: i + 1 };
      for (let c = 0; c < _featureNames.length; c++) {
        rec[_featureNames[c]] = roundTo(validRows[i][c], 4);
      }
      rec.predicted_prob_safe = roundTo(probs[i], 4);
      rec.predicted_is_safe = preds[i];
      rec.predicted_label = preds[i] === 1 ? "Aman" : "Tidak Aman";
      if (hasGtCol) rec.is_safe = validGt[i] === null ? "" : validGt[i];
      preview.push(rec);
    }

    const histCounts = new Array(10).fill(0);
    for (const p of probs) {
      const binIdx = Math.min(9, Math.floor(Math.max(0, Math.min(1, p)) * 10));
      histCounts[binIdx] += 1;
    }
    const probHistogram = histCounts.map((cnt, i) => ({
      start: roundTo(i * 0.1, 2),
      end: roundTo((i + 1) * 0.1, 2),
      count: cnt,
    }));

    const sigTargetCount = Math.min(totalValid, 180);
    const sigmoidPoints = [];
    for (let k = 0; k < sigTargetCount; k++) {
      const sIdx = sigTargetCount === 1 ? 0 : Math.round((k * (totalValid - 1)) / (sigTargetCount - 1));
      const pVal = probs[sIdx];
      const pClip = Math.min(Math.max(pVal, 1e-6), 1 - 1e-6);
      sigmoidPoints.push({
        row_index: sIdx + 1,
        prob: roundTo(pVal, 4),
        logit_z: roundTo(Math.log(pClip / (1 - pClip)), 3),
        pred: preds[sIdx],
      });
    }

    const thresholdSensitivity = [];
    for (let i = 0; i < 17; i++) {
      const thVal = roundTo(0.1 + 0.05 * i, 2);
      let sCnt = 0;
      for (const p of probs) {
        if (p >= thVal) sCnt += 1;
      }
      const uCnt = totalValid - sCnt;
      thresholdSensitivity.push({
        threshold: thVal,
        safe_count: sCnt,
        unsafe_count: uCnt,
        safe_pct: roundTo((sCnt / totalValid) * 100, 2),
        unsafe_pct: roundTo((uCnt / totalValid) * 100, 2),
      });
    }

    let highSafe = 0, borderline = 0, highUnsafe = 0;
    for (const p of probs) {
      if (p >= 0.8) highSafe += 1;
      else if (p <= 0.2) highUnsafe += 1;
      else borderline += 1;
    }

    const exceedStats = _featureNames.map((name, idxF) => {
      const meta = _featureMetaMap[name];
      const guideline = Number(meta.guideline);
      let cnt = 0;
      for (let r = 0; r < totalValid; r++) {
        const val = validRows[r][idxF];
        if (guideline === 0 ? val > 0 : val > guideline) cnt += 1;
      }
      return {
        name,
        label: meta.label,
        unit: meta.unit,
        guideline,
        count: cnt,
        pct: roundTo((cnt / totalValid) * 100, 2),
      };
    });
    exceedStats.sort((a, b) => b.pct - a.pct || b.count - a.count);

    const outHeader = [..._featureNames, ...(hasGtCol ? ["is_safe"] : []), "predicted_prob_safe", "predicted_is_safe", "predicted_label"];
    const outLines = [outHeader.join(",")];
    for (let i = 0; i < totalValid; i++) {
      const rowArr = [
        ...validRows[i],
        ...(hasGtCol ? [validGt[i] === null ? "" : validGt[i]] : []),
        roundTo(probs[i], 6),
        preds[i],
        preds[i] === 1 ? "Aman" : "Tidak Aman",
      ];
      outLines.push(rowArr.join(","));
    }

    return {
      engine: "portable_browser",
      threshold: roundTo(threshold, 3),
      raw_rows: rawRows,
      valid_rows: totalValid,
      dropped_rows: droppedRows,
      safe_count: safeCount,
      unsafe_count: unsafeCount,
      safe_pct: roundTo((safeCount / totalValid) * 100, 2),
      ground_truth_accuracy: groundTruthAccuracy,
      ground_truth_eval: groundTruthEval,
      sigmoid_points: sigmoidPoints,
      threshold_sensitivity: thresholdSensitivity,
      confidence_tiers: { high_safe: highSafe, borderline, high_unsafe: highUnsafe },
      top_exceedances: exceedStats.slice(0, 8),
      prob_histogram: probHistogram,
      preview_columns: previewCols,
      preview,
      csv_output: outLines.join("\n"),
    };
  }

  // [ALGORITMA BPNN + GREEDY COUNTERFACTUAL] Pencarian rekomendasi perbaikan air (Treatment Advisor) memakai BPNN
  function recommendTreatment(features, threshold = 0.5, maxChanges = 5) {
    if (threshold < 0.05 || threshold > 0.95) {
      throw new Error("Threshold harus berada pada rentang 0.05 hingga 0.95.");
    }
    const xInit = validateSingleFeatures(features);
    const initialProb = predictProbaMatrix([xInit])[0];
    const initialDict = {};
    _featureNames.forEach((name, i) => {
      initialDict[name] = roundTo(xInit[i], 6);
    });

    if (initialProb >= threshold) {
      return {
        engine: "portable_browser",
        threshold: roundTo(threshold, 3),
        initial_prob: roundTo(initialProb, 6),
        final_prob: roundTo(initialProb, 6),
        prob_gain: 0.0,
        already_safe: true,
        reached_safe: true,
        steps: [],
        trajectory: [{ step: 0, label: "Kondisi Awal", prob_safe: roundTo(initialProb, 6), action: "Sudah memenuhi ambang kelayakan" }],
        initial_features: initialDict,
        recommended_features: initialDict,
      };
    }

    const safeMeans = _analytics?.safe_means || {};
    const goalProb = Math.min(0.88, Math.max(threshold + 0.15, 0.7));
    let curVec = xInit.slice();
    let curProb = initialProb;
    const used = new Set();
    const steps = [];
    const trajectory = [{ step: 0, label: "Awal", prob_safe: roundTo(initialProb, 6), action: "Kondisi awal sampel" }];

    for (let stepNum = 1; stepNum <= maxChanges; stepNum++) {
      const candidates = [];
      for (let idxF = 0; idxF < _featureNames.length; idxF++) {
        if (used.has(idxF)) continue;
        const name = _featureNames[idxF];
        const meta = _featureMetaMap[name];
        const curVal = curVec[idxF];
        const guideline = Number(meta.guideline);
        const sMean = Number(safeMeans[name] ?? _medians[idxF]);
        const sMed = _medians[idxF];
        const fMax = Number(meta.max);

        const rawVals = [
          0.0,
          roundTo(guideline * 0.5, 5),
          roundTo(guideline, 5),
          roundTo(sMed, 5),
          roundTo(sMean, 5),
          roundTo(0.5 * (curVal + sMean), 5),
        ];
        const seen = new Set();
        for (const cand of rawVals) {
          const clamped = Math.max(0, Math.min(fMax, cand));
          if (Math.abs(clamped - curVal) < 1e-6) continue;
          const key = roundTo(clamped, 5);
          if (seen.has(key)) continue;
          seen.add(key);
          const vecCopy = curVec.slice();
          vecCopy[idxF] = clamped;
          candidates.push({ idxF, newVal: clamped, vecCopy });
        }
      }

      if (!candidates.length) break;
      const candProbs = predictProbaMatrix(candidates.map((c) => c.vecCopy));
      let bestI = 0;
      for (let i = 1; i < candProbs.length; i++) {
        if (candProbs[i] > candProbs[bestI]) bestI = i;
      }
      const bestProb = candProbs[bestI];
      const gain = bestProb - curProb;
      if (gain < 0.005) break;

      const chosen = candidates[bestI];
      const featName = _featureNames[chosen.idxF];
      const meta = _featureMetaMap[featName];
      const oldVal = curVec[chosen.idxF];
      const actionType = chosen.newVal < oldVal ? "Turunkan" : "Sesuaikan / Naikkan";

      steps.push({
        step: stepNum,
        name: featName,
        label: meta.label,
        unit: meta.unit,
        guideline: Number(meta.guideline),
        from_value: roundTo(oldVal, 5),
        to_value: roundTo(chosen.newVal, 5),
        prob_before: roundTo(curProb, 6),
        prob_after: roundTo(bestProb, 6),
        delta_prob: roundTo(gain, 6),
        action_type: actionType,
        treatment_method: TREATMENT_METHODS[featName] || "Pengolahan air spesifik parameter",
      });
      trajectory.push({
        step: stepNum,
        label: `+ ${meta.label}`,
        prob_safe: roundTo(bestProb, 6),
        action: `${actionType} ${meta.label}: ${roundTo(oldVal, 4)} -> ${roundTo(chosen.newVal, 4)} ${meta.unit}`,
      });

      curVec = chosen.vecCopy;
      curProb = bestProb;
      used.add(chosen.idxF);
      if (curProb >= goalProb) break;
    }

    const recDict = {};
    _featureNames.forEach((name, i) => {
      recDict[name] = roundTo(curVec[i], 6);
    });

    return {
      engine: "portable_browser",
      threshold: roundTo(threshold, 3),
      initial_prob: roundTo(initialProb, 6),
      final_prob: roundTo(curProb, 6),
      prob_gain: roundTo(curProb - initialProb, 6),
      already_safe: false,
      reached_safe: curProb >= threshold,
      steps,
      trajectory,
      initial_features: initialDict,
      recommended_features: recDict,
    };
  }

  function pickRandom(arr, n) {
    const out = [];
    for (let i = 0; i < n; i++) {
      out.push(arr[Math.floor(Math.random() * arr.length)]);
    }
    return out;
  }

  // [ALGORITMA BPNN] Klasifikasi aliran pembacaan sensor real-time (Live Telemetry) memakai BPNN di browser
  function getTelemetryStream(count = 40, scenario = "mixed", threshold = 0.5) {
    const safePool = _analytics?.telemetry_pool?.safe || [];
    const unsafePool = _analytics?.telemetry_pool?.unsafe || [];
    const allPool = [...safePool, ...unsafePool];
    if (!allPool.length) {
      throw new Error("Telemetry pool belum tersedia.");
    }

    const cnt = Math.max(10, Math.min(80, Number(count) || 40));
    let sampled = [];
    if (scenario === "normal" && safePool.length) {
      sampled = pickRandom(safePool, cnt);
    } else if (scenario === "critical" && unsafePool.length) {
      sampled = pickRandom(unsafePool, cnt);
    } else if (scenario === "random") {
      sampled = pickRandom(allPool, cnt);
    } else {
      const spikeCount = Math.max(4, Math.floor(cnt / 4));
      const normalCount = cnt - spikeCount;
      const sPart = pickRandom(safePool.length ? safePool : allPool, normalCount);
      const uPart = pickRandom(unsafePool.length ? unsafePool : allPool, spikeCount);
      const spikeSlots = new Set([Math.max(2, Math.floor(cnt / 5)), Math.max(4, Math.floor(cnt / 2)), Math.max(6, Math.floor((cnt * 4) / 5))]);
      let sIdx = 0, uIdx = 0, i = 0;
      while (sampled.length < cnt) {
        if (spikeSlots.has(i) && uIdx < uPart.length) {
          const burst = Math.min(2, uPart.length - uIdx, cnt - sampled.length);
          for (let b = 0; b < burst; b++) {
            sampled.push(uPart[uIdx++]);
          }
        } else if (sIdx < sPart.length) {
          sampled.push(sPart[sIdx++]);
        } else if (uIdx < uPart.length) {
          sampled.push(uPart[uIdx++]);
        }
        i += 1;
      }
    }

    const xMat = sampled.map((item) => _featureNames.map((f) => Number(item.features[f])));
    const probs = predictProbaMatrix(xMat);
    const keySensorNames = ["aluminium", "cadmium", "arsenic", "chloramine", "viruses", "nitrates"];

    const readings = sampled.map((item, idx) => {
      const prob = probs[idx];
      const pred = prob >= threshold ? 1 : 0;
      const exceedList = [];
      for (const fName of _featureNames) {
        const meta = _featureMetaMap[fName];
        const val = Number(item.features[fName]);
        const guide = Number(meta.guideline);
        if (guide === 0 ? val > 0 : val > guide) {
          exceedList.push({
            name: fName,
            label: meta.label,
            unit: meta.unit,
            value: roundTo(val, 4),
            guideline: guide,
            ratio: guide === 0 ? null : roundTo(val / guide, 2),
          });
        }
      }
      exceedList.sort((a, b) => {
        const aNull = a.ratio === null ? 1 : 0;
        const bNull = b.ratio === null ? 1 : 0;
        if (aNull !== bNull) return bNull - aNull;
        return (b.ratio || 0) - (a.ratio || 0);
      });

      const keySensors = keySensorNames.map((sName) => {
        const meta = _featureMetaMap[sName];
        const val = Number(item.features[sName]);
        const guide = Number(meta.guideline);
        return {
          name: sName,
          label: meta.label,
          unit: meta.unit,
          value: roundTo(val, 4),
          guideline: guide,
          exceeded: guide === 0 ? val > 0 : val > guide,
        };
      });

      return {
        seq: idx + 1,
        dataset_row: item.dataset_row,
        prob_safe: roundTo(prob, 4),
        prediction: pred,
        label: pred === 1 ? "Aman" : "Tidak Aman",
        exceed_count: exceedList.length,
        top_exceedances: exceedList.slice(0, 3),
        key_sensors: keySensors,
        features: { ...item.features },
      };
    });

    return {
      engine: "portable_browser",
      scenario,
      threshold: roundTo(threshold, 3),
      count: readings.length,
      readings,
    };
  }

  function hydrate(metadata, portable, analytics) {
    _metadata = metadata;
    _portable = portable;
    _analytics = analytics;
    _featureNames = [...portable.feature_names];
    _featureMetaMap = Object.fromEntries(metadata.features.map((f) => [f.name, f]));
    _medians = _featureNames.map((name) => Number(_featureMetaMap[name].median));
    _ready = true;
  }

  async function init(baseDataPath = "/data") {
    if (_ready) return true;
    const [metaRes, portRes, anaRes] = await Promise.all([
      fetch(`${baseDataPath}/model_metadata.json`),
      fetch(`${baseDataPath}/best_bpnn_portable.json`),
      fetch(`${baseDataPath}/static_analytics.json`),
    ]);
    if (!metaRes.ok || !portRes.ok || !anaRes.ok) {
      throw new Error("Gagal memuat file model statis (/data/*.json).");
    }
    const [metadata, portable, analytics] = await Promise.all([metaRes.json(), portRes.json(), anaRes.json()]);
    hydrate(metadata, portable, analytics);
    return true;
  }

  function getMetadata() {
    return {
      ..._metadata,
      runtime: {
        engine: "Browser BPNN (Static)",
        fallback_reason: null,
        layers: _analytics?.layers || [],
      },
      figures: _analytics?.figures || [],
    };
  }

  function getEdaAnalytics() {
    return _analytics?.eda_analytics;
  }

  function getThresholdAnalysis() {
    return _analytics?.threshold_analysis;
  }

  const api = {
    init,
    hydrate,
    isReady: () => _ready,
    getMetadata,
    getEdaAnalytics,
    getThresholdAnalysis,
    predictProbaMatrix,
    predictSingle,
    predictBatchCsv,
    recommendTreatment,
    getTelemetryStream,
  };

  if (typeof window !== "undefined") {
    window.HydroClientBPNN = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})();
