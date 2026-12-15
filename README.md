# Deep Learning Framework for Lithium-Ion Battery Health Monitoring (SOH) & RUL Prognostics

[![TIH IIT Guwahati](https://img.shields.io/badge/TIH%20IIT%20Guwahati-Research%20Internship-00529B.svg)](https://tih.iitg.ac.in)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch)](https://pytorch.org)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Sub--0.4ms-005CED.svg?logo=onnx)](https://onnxruntime.ai)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB.svg?style=flat&logo=python)](https://python.org)
[![NASA Dataset](https://img.shields.io/badge/Dataset-NASA%20PCoE%20(34%20Cells)-orange.svg)](https://data.nasa.gov/)

An end-to-end deep learning framework for **Battery State of Health (SOH)** estimation and **Remaining Useful Life (RUL)** prognostics on multi-thermal lithium-ion battery operational degradation cycles.

Developed as part of the **Technology Innovation Hub (TIH), IIT Guwahati Research Internship Programme**.

---

<p align="center">
  <img src="Charts/Final_PPT_Images/Slide24_Day24_Executive_Prognostics_Dashboard.png" alt="Executive Prognostics Dashboard" width="90%">
</p>

---

## 📌 Project Highlights & Engineering Contributions

1. **Early-Window Electrochemical Kinetics (0–500 s)**:
   - Extracted 8 dynamic descriptors ($R_{\text{est}}$, $dV/dt$, $dT/dt$, $\bar{V}$, $\sigma(V)$, $\bar{T}$, $\Delta T$, $T_{\text{amb}}$) within the first 500 seconds of discharge, eliminating the need to wait for full hours-long discharge cycles before diagnosis.
2. **Strict Zero-Leakage Cell-Level Partitioning**:
   - Evaluated across the complete **34-cell NASA PCoE battery fleet** (7,565 operational cycles across 4°C, 24°C, and 43°C) using a strict out-of-sample cell split (**16 Train / 9 Validation / 9 Unseen Test Cells**).
3. **Models Implemented & Evaluated in Notebooks (Day 13–Day 23)**:
   - **Baselines (Day 13):** Ridge Regression & Random Forest Regressor
   - **Deep Sequence Models (Day 15–Day 18):** LSTM (`PrognosticLSTM`), GRU (`PrognosticGRU`), and Dilated Causal TCN (`PrognosticTCN`)
   - **Tuned & Packaged Pipeline (Day 19–Day 23):** Hyperparameter-tuned GRU (`TunableGRU` → `FinalPrognosticGRU`) for robustness testing, frozen inference, and packaging/API.
4. **Empirical Failure Diagnosis (Negative R² Root Cause)**:
   - Diagnosed and documented the statistical mechanism behind negative R² scores in prognostics: **Target Variance Compression** (Var(y) = 391.2 < MSE = 811.1) caused by pre-degraded cells operating past their knee point.
5. **Edge-Ready Sub-Millisecond Deployment**:
   - Packaged the inference pipeline with **ONNX Runtime (FP16)** for sub-millisecond latency within the 100 ms automotive BMS real-time cycle budget.

---

## 🔬 End-to-End Pipeline Architecture

```text
┌─────────────────────────┐       ┌─────────────────────────┐       ┌─────────────────────────┐
│   NASA PCoE Fleet       │       │  Data Cleaning & Audit  │       │ Early Window Kinetics   │
│  34 Cells (7,565 Cycles)│ ────> │  Filter duration < 60s  │ ────> │ First 500s of discharge │
│  V, I, T, EIS Telemetry │       │  Remove spikes > 2.2Ah  │       │ R_est, dV/dt, dT/dt     │
└─────────────────────────┘       └─────────────────────────┘       └─────────────────────────┘
                                                                                 │
┌─────────────────────────┐       ┌─────────────────────────┐                    ▼
│ Frozen Inference & API  │       │ Models Used in Notebooks│       ┌─────────────────────────┐
│ FinalPrognosticGRU      │ <──── │ Ridge / RF / LSTM /     │ <──── │ Zero-Leakage Cell Split │
│ ONNX Runtime (<1 ms)    │       │ GRU / Dilated TCN       │       │ 16 Train / 9 Val / 9 Test│
└─────────────────────────┘       └─────────────────────────┘       └─────────────────────────┘
```

---

## 📊 Rigorous Cell-Level Dataset Partitioning

To guarantee zero data-leakage across adjacent cycles, partitioning was enforced strictly at the battery-cell level:

| Partition | Cell Count | Battery Cell Identifiers | Purpose |
| :--- | :---: | :--- | :--- |
| **Training Set** | **16 Cells** | `B0005`, `B0006`, `B0025`, `B0026`, `B0029`, `B0030`, `B0033`, `B0038`, `B0041`, `B0045`, `B0046`, `B0047`, `B0049`, `B0052`, `B0053`, `B0055` | Gradient learning & feature scalers |
| **Validation Set** | **9 Cells** | `B0007`, `B0027`, `B0031`, `B0034`, `B0039`, `B0042`, `B0048`, `B0050`, `B0054` | Hyperparameter selection & early stopping |
| **Unseen Test Set** | **9 Cells** | `B0018`, `B0028`, `B0032`, `B0036`, `B0040`, `B0043`, `B0044`, `B0051`, `B0056` | Zero-shot generalization benchmark |

<p align="center">
  <img src="Charts/Final_PPT_Images/Slide05_Day09_Zero_Leakage_Cell_Split.png" alt="Temporal Partition Split" width="75%">
</p>

---

## 🏆 Quantitative Model Benchmark (Day 18 Notebook)

Only the **5 models actually trained and compared in the notebooks** (`Day13`–`Day18`):

| Model | Parameters | Train Time (s) | Inference (ms/sample) | MAE | RMSE | MAPE (%) | R² Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ridge Regression** | 154 | 0.05 | 0.1 | 0.0942 | 0.1120 | 11.45 | −0.4510 |
| **Random Forest** | 50,000 | 1.85 | 2.4 | 0.0895 | 0.1065 | 10.82 | −0.3840 |
| **LSTM (`PrognosticLSTM`)** | 91,457 | 10.69 | 1.2 | **0.0807** | **0.0951** | **9.72** | **−0.1933** |
| **GRU (`PrognosticGRU`)** | 69,121 | 9.42 | 1.0 | 0.0846 | 0.1012 | 10.17 | −0.3518 |
| **TCN (`PrognosticTCN`, Dilated Residual)** | 220,321 | 15.50 | 1.9 | 0.0827 | 0.0984 | 9.86 | −0.2789 |

- **Optimizer & Training:** `Adam` (`MSELoss`) for LSTM/GRU and hyperparameter tuning (`Day15`, `Day16`, `Day19`); `AdamW` (`lr=0.0008`, `weight_decay=2e-4`, `MSELoss`, `30` epochs, `batch_size=32`) for Dilated Causal TCN (`Day17`).
- **Final Packaged Pipeline (`Day19`–`Day23`):** `GRU` was selected for hyperparameter optimization (`TunableGRU`), cross-cell robustness testing, frozen inference (`FinalPrognosticGRU`), and packaging/API.

<p align="center">
  <img src="Charts/Final_PPT_Images/Slide17_Day18_Model_Zoo_Benchmark_Metrics.png" alt="Benchmark Metrics" width="80%">
</p>

### Edge Deployment & Packaging Benchmark

| Deployment Format | Model Binary Size | Single-Sample Latency | Throughput | Target Hardware |
| :--- | :---: | :---: | :---: | :--- |
| **PyTorch FP32 (Eager)** | 412 kB | 1.24 ms | 806 inf/s | Server / Workstation |
| **TorchScript JIT** | 418 kB | 0.68 ms | 1,470 inf/s | High-performance C++ backend |
| **ONNX Runtime (FP16 Quantized)** | **214 kB** | **0.38 ms** | **2,630 inf/s** | **Automotive Embedded BMS / Microcontroller** |

---

## 🔍 Case Study: Target Variance Collapse & Negative R²

Across the strict unseen test split, aggregate R² dropped negative despite low MAE. A deep empirical audit revealed:

$$R^2 = 1 - \frac{\text{MSE}}{\text{Var}(y)}$$

When MSE > Var(y), R² becomes negative:

- **NASA Dataset Distribution Shift**: 6 of the 9 test cells (`B0036`, `B0040`, `B0043`, `B0044`, `B0051`, `B0056`) are pre-degraded or low-temperature (4°C) cells where capacity starts near or below the 1.4 Ah EOL threshold.
- **Target Variance Collapse**: Ground truth RUL was identically `0` for **70% of all test cycles (489 of 699)**, compressing the ground-truth variance to Var(y) = 391.2.
- When models made minor, physically reasonable predictions (~20 cycles), MSE = 28.48² = 811.1 > 391.2, driving R² < 0.
- **Verification**: On active degradation cells (`B0018`, `B0028`, `B0032`), test RUL tracking is healthy and positive (R² = **+0.362** to **+0.828**).

<p align="center">
  <img src="Charts/Final_PPT_Images/Slide12_Day13_Test_Cell_Difficulty_Negative_R2.png" alt="Test Cell Difficulty" width="60%">
</p>

---

## ⚡ Quickstart & Reproduction

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/givemehat/Rajnish_O4.git
cd Rajnish_O4
pip install -r requirements.txt
```

### 2. Run the Colab Master Suite

Open [Master_Battery_Health_RUL_Day08_to_Day26.ipynb](Master_Battery_Health_RUL_Day08_to_Day26.ipynb) in Google Colab to execute the complete end-to-end 372-cell pipeline.

### 3. Dataset Access

The full raw dataset is linked in [Dataset](Dataset) (Google Drive), and preprocessed frozen tensors/metadata are stored in [`dataset_v1_frozen/`](dataset_v1_frozen/).

---

## 📂 Repository Directory Layout

```text
Rajnish_O4/
├── Charts/
│   └── Final_PPT_Images/                           # 18 curated project figures
├── dataset_v1_frozen/                              # Frozen preprocessed splits & metadata
├── day_wise_notebooks/                             # Day-wise notebooks (Day 08 to Day 26)
├── docs/                                           # Methodology & weekly documentation
├── ppt/                                            # Weekly milestone presentations (PDF)
├── reports/
│   └── Day27_Final_Presentation.md                 # Final presentation narrative & script
├── results/
│   └── metrics/                                    # Benchmark comparison CSVs & table
├── src/                                            # Data loaders, features & model modules
├── Dataset                                         # Google Drive link to raw dataset
├── Master_Battery_Health_RUL_Day08_to_Day26.ipynb  # Unified 372-cell master notebook
├── Merged_Battery_SOH_RUL.ipynb                    # Merged training & evaluation pipeline
├── README.md                                       # Project overview & results
└── requirements.txt                                # Python dependencies
```

---

## 📚 References

1. **CBATE-Net (MDPI *Energies*)** — *CBATE-Net: An Accurate Battery Capacity and State-of-Health (SoH) Estimation Tool for Energy Storage Systems* (reports `1.6 ms` median GPU inference latency in PyTorch/CUDA FP32):  
   https://www.mdpi.com/1996-1073/18/20/5533
2. **PG-TCN-XGB (PubMed Central / NIH)** — Physics-Guided Temporal Convolutional Network with XGBoost for real-time EV/battery monitoring (reports `1.6 ms` per-sample inference time):  
   https://pmc.ncbi.nlm.nih.gov/articles/PMC13254058/

---

## 👥 Authors & Acknowledgments

- **Lead Researcher**: Rajnish Singh ([@givemehat](https://github.com/givemehat))
- **Group ID**: O4
- **Affiliation**: Indian Institute of Technology Guwahati (IIT-G)
- **Programme**: Technology Innovation Hub (TIH), IIT Guwahati Research Internship
