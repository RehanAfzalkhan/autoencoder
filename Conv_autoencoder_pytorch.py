import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import os


class ConvAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 8, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2, 2, ceil_mode=True)
        )

        self.dec1 = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.Conv2d(8, 8, 3, padding=1), nn.ReLU())
        self.dec3 = nn.Sequential(nn.Conv2d(8, 16, 3, padding=1), nn.ReLU())
        self.out = nn.Conv2d(16, 1, 3, padding=1)

    def forward(self, x):
        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)

        x = self.dec1(x)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.dec2(x)
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.dec3(x)
        x = F.interpolate(x, scale_factor=2, mode="nearest")

        x = self.out(x)
        x = x[:, :, 2:30, 2:30]
        return x


def main():

    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))

    transform = transforms.ToTensor()
    train_ds = datasets.MNIST("./data", train=True, download=True, transform=transform)
    test_ds = datasets.MNIST("./data", train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True,
                              num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False,
                             num_workers=4, pin_memory=True, persistent_workers=True)

    model = ConvAutoencoder().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    checkpoint_path = "autoencoder_checkpoint.pth"

    start_epoch = 1
    epochs = 50

    # ✅ LOAD CHECKPOINT IF EXISTS
    if os.path.exists(checkpoint_path):
        print("Loading existing checkpoint...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"Resuming from epoch {start_epoch}")

    def evaluate():
        model.eval()
        total = 0
        with torch.no_grad():
            for x, _ in test_loader:
                x = x.to(device, non_blocking=True)
                logits = model(x)
                loss = loss_fn(logits, x)
                total += loss.item()
        return total / len(test_loader)

    # 🔥 TRAINING
    for epoch in range(start_epoch, epochs + 1):

        model.train()
        total_loss = 0

        for x, _ in train_loader:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, x)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss = evaluate()

        print(f"Epoch {epoch:02d}/50 | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        # ✅ SAVE CHECKPOINT AFTER EACH EPOCH
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }, checkpoint_path)

    print("Training complete. Model saved.")

    # 🔎 VISUALIZATION
    model.eval()
    x_batch, _ = next(iter(test_loader))
    x_batch = x_batch.to(device)

    with torch.no_grad():
        recon = torch.sigmoid(model(x_batch)).cpu()

    x_batch = x_batch.cpu()

    n = 10
    fig = plt.figure(figsize=(20, 6))
    fig.suptitle("Convolutional Autoencoder Results", fontsize=16)

    for i in range(n):
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(x_batch[i][0], cmap="gray")
        plt.title("Original")
        plt.axis("off")

        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(recon[i][0], cmap="gray")
        plt.title("Reconstructed")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
