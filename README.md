# 🚀 Convolutional Autoencoder (PyTorch + GPU)

This project implements a **Convolutional Autoencoder** trained on the MNIST dataset using **PyTorch** with **CUDA GPU acceleration**.

The model is trained using:
- ✅ NVIDIA RTX 5090
- ✅ Mixed Precision (AMP)
- ✅ BCEWithLogitsLoss (numerically stable)
- ✅ Automatic checkpoint saving
- ✅ Resume training capability

---

## 🧠 Model Architecture

Encoder:
- Conv2D (1 → 16)
- MaxPool
- Conv2D (16 → 8)
- MaxPool
- Conv2D (8 → 8)
- MaxPool

Decoder:
- Conv2D
- Upsampling
- Conv2D
- Upsampling
- Conv2D
- Upsampling
- Output Conv2D

Final output size: **28 × 28**

---

## 📦 Requirements

Install dependencies:

```bash
pip install torch torchvision matplotlib
If using GPU, install CUDA version of PyTorch:

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
Run Training
python Conv_autoencoder_pytorch.py


The script will:

Train for 50 epochs

Save model checkpoint automatically

Resume training if checkpoint exists

Display original vs reconstructed images
Saved Model

The model checkpoint is saved as:

autoencoder_checkpoint.pth


This file contains:

Model weights

Optimizer state

Last epoch number

📊 Results

Top row: Original images
Bottom row: Reconstructed images

The model converges to approximately:

Validation Loss ≈ 0.09

GPU Info (Example Setup)

GPU: NVIDIA RTX 5090

CUDA: 12.8

PyTorch: 2.10.0+cu128

Mixed Precision: Enabled