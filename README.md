# Performance Analysis of MANET Routing Protocols Using Supervised Machine Learning

**Student:** B C Nihaal Pemmaiah  
**USN:** 1JB24AI006  
**Course:** Machine Learning (23AII503) — Capstone Project (2026–27)  
**Department:** Artificial Intelligence and Machine Learning, SJB Institute of Technology (SJBIT), Bengaluru  

## Project Overview
This project performs a quantitative **Performance Analysis of MANET Routing Protocols** (**AODV**, **DSR**, and **OLSR**) paired with a leak-free multi-class supervised Machine Learning pipeline for automated network performance and packet-loss regime classification (`benign`, `mobility`, `congestion`, `interference`, and `malicious`).

The benchmark dataset (`data/manet_routing_protocols.csv`, **5,000** stratified WiFi MANET flows, 21 input attributes) is derived from real **NS-3.45** IEEE 802.11 simulation telemetry in the open-access IEEE DataPort **PL-CausesNS3-50k** archive (DOI: `10.21227/86dj-xd45`). To eliminate data leakage, a stratified 80/20 split (`4,000` train / `1,000` held-out test, `random_state=42`) is applied **before** engineering three domain networking features (`Throughput_Est_kbps`, `MAC_Overhead_Ratio`, `Congestion_Delay_Index`), one-hot encoding protocol and mobility categories (`28` features total), and standardizing numeric telemetry.

## MANET Routing Protocol QoS Audit (n = 5,000 Flows)

| Protocol | Paradigm | Flows | Mean PRR | Mean Delay (ms) | Mean Jitter (ms) | Mean ETX |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **AODV** | Reactive (On-Demand Distance Vector) | 1,507 | 0.9160 | 32.10 | 9.47 | 1.102 |
| **DSR** | Reactive (Dynamic Source Routing) | 997 | 0.9143 | 31.46 | 9.44 | 1.100 |
| **OLSR** | Proactive (Optimized Link State) | 2,496 | 0.9132 | 31.84 | 9.33 | 1.115 |

## Model Comparison Results (Held-Out Test Set, n = 1,000)

| Classifier | Test Accuracy | Macro Precision | Macro Recall | Macro F1-score | Macro OvR ROC-AUC | 5-Fold CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Best)** | **86.20%** | **0.7228** | **0.7610** | **0.7402** | **0.9207** | **85.97% ± 0.40%** |
| Artificial Neural Network (MLP) | 86.20% | 0.7294 | 0.7544 | 0.7401 | 0.9214 | 85.70% ± 0.13% |
| Decision Tree Classifier | 84.70% | 0.7739 | 0.7417 | 0.7392 | 0.9001 | 84.05% ± 0.48% |
| Gaussian Naïve Bayes | 84.00% | 0.7461 | 0.7413 | 0.7229 | 0.9130 | 83.45% ± 0.80% |
| Weighted KNN (`k = 15`, distance) | 83.20% | 0.7966 | 0.6962 | 0.7077 | 0.9035 | 82.70% ± 0.71% |
| K-Nearest Neighbors (`k = 15`, uniform) | 82.80% | 0.7946 | 0.6874 | 0.7007 | 0.9036 | 82.33% ± 0.69% |

### Sample Operational MANET Flow Prediction
For a representative IEEE 802.11 **AODV** flow under **Random Waypoint** mobility (`node_count = 60`, `pps = 210`, `channel_busy_ratio = 0.88`, `queue_len_norm = 0.86`, `PRR = 0.82`, `delay_ms = 68.5 ms`), the recommended **Logistic Regression** classifier predicts **`CONGESTION`** with **`99.98%`** posterior confidence.

## Repository Structure
```text
├── manet_routing_analysis.py     # End-to-end training, evaluation & plotting script
├── manet_routing_analysis.ipynb  # Interactive Jupyter Notebook version
├── data/
│   └── manet_routing_protocols.csv # NS-3.45 WiFi MANET benchmark (5,000 flows: AODV, DSR, OLSR)
├── figures/                      # All 16 EDA and model evaluation plots
├── results/
│   └── metrics_summary.json      # Saved metrics, 5-fold CV scores, and sample prediction
├── requirements.txt              # Python dependencies
├── .gitignore
└── README.md
```

## How to Run Locally
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Run the complete pipeline:**
   ```bash
   python manet_routing_analysis.py
   ```
   This trains all six models, prints the evaluation summary, and regenerates all 16 plots in `figures/` along with `results/metrics_summary.json`.
3. **Or open the Jupyter Notebook:**
   ```bash
   jupyter notebook manet_routing_analysis.ipynb
   ```
   You can also open `manet_routing_analysis.ipynb` directly in **Google Colab** by uploading the notebook and `data/manet_routing_protocols.csv`.

## Dataset Attribution
- Marwat, S., et al. (2025). *PL-CausesNS3-50k: A Machine Learning Dataset for Fine-Grained Analysis of Packet Loss Causes in MANETs and IoT Networks*. IEEE DataPort, DOI: `10.21227/86dj-xd45`.
