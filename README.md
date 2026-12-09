# network-anomaly-detector
GPU-accelerated network intrusion and anomaly detection using a PyTorch Autoencoder trained on normal traffic telemetry.
# GPU-Accelerated Network Anomaly Detector

## Overview
An unsupervised deep learning intrusion detection system built with PyTorch and CUDA. Trained exclusively on normal network traffic telemetry, the Autoencoder learns a compressed latent representation of baseline behavior and flags cyber attacks—including DDoS floods, port scans, and brute-force attempts—via reconstruction error spikes.

## Model & Hardware Setup
* **GPU:** NVIDIA GeForce GTX 1650 Ti (4.00 GB GDDR6 VRAM)
* **Architecture:** Symmetric Feedforward Autoencoder (`12 -> 32 -> 16 -> 4 -> 16 -> 32 -> 12`)
* **Loss & Optimizer:** Mean Squared Error (MSE) with Adam (`lr=1e-3`, batch size `256`)

## Evaluation Results

| Metric | Value |
| :--- | :---: |
| **Training Time (30 Epochs)** | 3.688 seconds |
| **Peak VRAM Allocated** | 16.48 MB |
| **Anomaly Threshold (97th Percentile MSE)** | 1.18676 |
| **Precision** | 90.54% |
| **Recall (Detection Rate)** | 100.00% |
| **F1-Score** | 95.04% |

![Anomaly Detection Visualization](anomaly_detection_result.png)

## Key Security & Engineering Insights
1. **Zero Missed Attacks:** Achieving **100.00% recall** and a **95.04% F1-Score** proves that learning purely from normal baseline traffic effectively isolates unseen attack patterns without needing labeled threat signatures.
2. **Threshold Trade-off:** Setting the MSE threshold at `1.18676` (97th percentile of normal training error) yields `90.54%` precision, prioritizing threat containment over minor false-positive alerts.
3. **Lightweight Edge Footprint:** Training completes in under 4 seconds while consuming only `16.48 MB` of VRAM, making the model viable for real-time packet inspection on consumer GPUs.
