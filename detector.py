import time
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_network_traffic(seed=42):
    """Membuat simulasi dataset telemetri jaringan (Normal vs Serangan Siber)."""
    rng = np.random.default_rng(seed)

    # 12 Fitur Trafik: durasi, src_bytes, dst_bytes, paket, rate, SYN, ACK, RST, entropi_port, gagal_login, payload, jeda
    # Trafik Normal (12.000 sampel)
    n_normal = 12000
    normal_data = np.column_stack([
        rng.normal(1.2, 0.4, n_normal),      # durasi koneksi (detik)
        rng.normal(500, 120, n_normal),      # bytes dikirim
        rng.normal(1800, 400, n_normal),     # bytes diterima
        rng.normal(15, 4, n_normal),         # jumlah paket
        rng.normal(12, 3, n_normal),         # paket per detik
        rng.uniform(0.05, 0.15, n_normal),   # rasio SYN flag
        rng.uniform(0.70, 0.90, n_normal),   # rasio ACK flag
        rng.uniform(0.00, 0.05, n_normal),   # rasio RST flag
        rng.uniform(0.10, 0.35, n_normal),   # entropi port tujuan
        rng.poisson(0.05, n_normal),         # percobaan gagal login
        rng.normal(240, 50, n_normal),       # rata-rata ukuran payload
        rng.normal(0.08, 0.02, n_normal),    # jeda antar paket
    ])

    # Trafik Serangan (900 sampel: DDoS, Port Scan, Brute Force)
    n_each = 300
    ddos = np.column_stack([
        rng.normal(0.1, 0.05, n_each),
        rng.normal(60, 15, n_each),
        rng.normal(0, 5, n_each),
        rng.normal(250, 40, n_each),
        rng.normal(1500, 300, n_each),       # lonjakan paket/detik ekstrem
        rng.uniform(0.85, 1.00, n_each),     # SYN flood
        rng.uniform(0.00, 0.05, n_each),
        rng.uniform(0.00, 0.10, n_each),
        rng.uniform(0.05, 0.15, n_each),
        np.zeros(n_each),
        rng.normal(40, 10, n_each),
        rng.normal(0.001, 0.0005, n_each),
    ])

    port_scan = np.column_stack([
        rng.normal(0.05, 0.02, n_each),
        rng.normal(44, 8, n_each),
        rng.normal(40, 10, n_each),
        rng.normal(2, 1, n_each),
        rng.normal(90, 20, n_each),
        rng.uniform(0.50, 0.70, n_each),
        rng.uniform(0.00, 0.10, n_each),
        rng.uniform(0.40, 0.60, n_each),     # banyak koneksi di-reset
        rng.uniform(0.85, 0.99, n_each),     # menyapu banyak port acak
        np.zeros(n_each),
        rng.normal(20, 5, n_each),
        rng.normal(0.01, 0.005, n_each),
    ])

    brute_force = np.column_stack([
        rng.normal(2.5, 0.5, n_each),
        rng.normal(320, 40, n_each),
        rng.normal(280, 40, n_each),
        rng.normal(18, 3, n_each),
        rng.normal(15, 4, n_each),
        rng.uniform(0.10, 0.20, n_each),
        rng.uniform(0.60, 0.80, n_each),
        rng.uniform(0.10, 0.25, n_each),
        rng.uniform(0.05, 0.15, n_each),
        rng.poisson(12, n_each),             # gagal login berulang kali
        rng.normal(110, 20, n_each),
        rng.normal(0.15, 0.03, n_each),
    ])

    attack_data = np.vstack([ddos, port_scan, brute_force])

    # Bagi data: 9.000 normal untuk training, 3.000 normal + 900 serangan untuk testing
    X_train = normal_data[:9000]
    X_test = np.vstack([normal_data[9000:], attack_data])
    y_test = np.hstack([np.zeros(3000), np.ones(len(attack_data))])

    # Normalisasi Z-Score berdasarkan statistik trafik normal
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train_scaled = ((X_train - mean) / std).astype(np.float32)
    X_test_scaled = ((X_test - mean) / std).astype(np.float32)

    return X_train_scaled, X_test_scaled, y_test


class TrafficAutoencoder(nn.Module):
    """Arsitektur Encoder-Decoder untuk memampatkan dan menyusun ulang trafik."""

    def __init__(self, input_dim=12):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 4),  # Bottleneck: representasi inti trafik normal
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"\n=== Network Anomaly Detector (Device: {device_name}) ===")

    X_train, X_test, y_test = generate_network_traffic()
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train)), batch_size=256, shuffle=True
    )

    model = TrafficAutoencoder(input_dim=12).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    epochs = 30
    loss_history = []
    start_train = time.perf_counter()

    # Proses Training hanya pada trafik normal
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * batch_x.size(0)

        avg_loss = epoch_loss / len(X_train)
        loss_history.append(avg_loss)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch [{epoch:02d}/{epochs}] - Reconstruction Loss: {avg_loss:.5f}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - start_train
    peak_vram = (
        torch.cuda.max_memory_allocated() / (1024**2) if device.type == "cuda" else 0.0
    )

    # Evaluasi pada data uji campuran (Normal + Serangan Siber)
    model.eval()
    with torch.no_grad():
        train_tensor = torch.from_numpy(X_train).to(device)
        train_errors = torch.mean((model(train_tensor) - train_tensor) ** 2, dim=1).cpu().numpy()

        test_tensor = torch.from_numpy(X_test).to(device)
        test_errors = torch.mean((model(test_tensor) - test_tensor) ** 2, dim=1).cpu().numpy()

    # Tentukan batas ambang (threshold) di persentil ke-97 trafik normal
    threshold = np.percentile(train_errors, 97)
    predictions = (test_errors > threshold).astype(int)

    tp = np.sum((predictions == 1) & (y_test == 1))
    fp = np.sum((predictions == 1) & (y_test == 0))
    fn = np.sum((predictions == 0) & (y_test == 1))

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)

    print("\n=== Hasil Evaluasi Deteksi Ancaman ===")
    print(f"Waktu Training ({epochs} Epoch) : {train_time:.3f} detik")
    print(f"Peak VRAM Terpakai       : {peak_vram:.2f} MB")
    print(f"Anomaly Threshold (MSE)  : {threshold:.5f}")
    print(f"Precision                : {precision * 100:.2f}%")
    print(f"Recall (Detection Rate)  : {recall * 100:.2f}%")
    print(f"F1-Score                 : {f1_score * 100:.2f}%")

    # Simpan model & grafik visualisasi
    torch.save(model.state_dict(), "anomaly_autoencoder.pth")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(range(1, epochs + 1), loss_history, color="#2ecc71", linewidth=2)
    axes[0].set_title("Training Convergence (Normal Traffic)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Reconstruction Loss")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    normal_err = test_errors[y_test == 0]
    attack_err = test_errors[y_test == 1]
    axes[1].hist(normal_err, bins=50, alpha=0.7, label="Normal Traffic", color="#3498db", range=(0, 3.0))
    axes[1].hist(attack_err, bins=50, alpha=0.7, label="Cyber Attacks (DDoS/Scan/Brute)", color="#e74c3c", range=(0, 3.0))
    axes[1].axvline(threshold, color="#f1c40f", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.2f})")
    axes[1].set_title("Reconstruction Error Distribution")
    axes[1].set_xlabel("MSE Error Score")
    axes[1].set_ylabel("Jumlah Paket")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("anomaly_detection_result.png", dpi=150)
    print("\nSelesai! Model tersimpan sebagai 'anomaly_autoencoder.pth' dan grafik sebagai 'anomaly_detection_result.png'.")


if __name__ == "__main__":
    main()