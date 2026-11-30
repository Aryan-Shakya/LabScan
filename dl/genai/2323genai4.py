# LAB 4: Variational Autoencoder (VAE) on MNIST

import torch
print("PyTorch version:", torch.__version__)
print("GPU available:", torch.cuda.is_available())

import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

transform = transforms.ToTensor()
train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)
test_dataset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)
test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False
)

images, labels = next(iter(train_loader))
plt.figure(figsize=(10,4))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(images[i].squeeze(), cmap="gray")
    plt.title(f"Digit: {labels[i].item()}")
    plt.axis("off")
plt.tight_layout()
plt.show()

class VAE(nn.Module):
    def __init__(self, latent_dim=20):
        super(VAE, self).__init__()
        self.fc1 = nn.Linear(784, 400)
        self.fc_mu = nn.Linear(400, latent_dim)
        self.fc_logvar = nn.Linear(400, latent_dim)
        self.fc3 = nn.Linear(latent_dim, 400)
        self.fc4 = nn.Linear(400, 784)

    def encode(self, x):
        h = torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        h = torch.relu(self.fc3(z))
        return torch.sigmoid(self.fc4(h))

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar

latent_dim = 20
model = VAE(latent_dim=latent_dim).to(device)
print(model)

def vae_loss(reconstruction, x, mu, logvar):
    reconstruction_loss = nn.functional.binary_cross_entropy(
        reconstruction,
        x,
        reduction="sum"
    )
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return reconstruction_loss + kl_loss

torch.manual_seed(42)
optimizer = optim.Adam(model.parameters(), lr=0.001)
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0
    for images, _ in train_loader:
        images = images.view(-1, 784).to(device)
        optimizer.zero_grad()

        reconstruction, mu, logvar = model(images)
        loss = vae_loss(reconstruction, images, mu, logvar)

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    average_loss = total_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {average_loss:.2f}")

torch.save(model.state_dict(), "vae_mnist.pth")
print("Trained VAE saved to vae_mnist.pth")

pretrained_vae = VAE(latent_dim=latent_dim).to(device)
pretrained_vae.load_state_dict(torch.load("vae_mnist.pth", map_location=device))
pretrained_vae.eval()
print("Pre-trained VAE loaded successfully!")

images, labels = next(iter(test_loader))
images = images.to(device)

with torch.no_grad():
    flat_images = images.view(-1, 784)
    reconstruction, mu, logvar = pretrained_vae(flat_images)
    reconstruction = reconstruction.view(-1, 1, 28, 28)

plt.figure(figsize=(12,5))
for i in range(10):
    plt.subplot(2, 10, i+1)
    plt.imshow(images[i].cpu().squeeze(), cmap="gray")
    plt.title("Original", fontsize=8)
    plt.axis("off")

    plt.subplot(2, 10, i+11)
    plt.imshow(reconstruction[i].cpu().squeeze(), cmap="gray")
    plt.title("Reconstructed", fontsize=8)
    plt.axis("off")

plt.tight_layout()
plt.show()

mse = nn.functional.mse_loss(reconstruction, images).item()
print(f"Mean squared reconstruction error on this batch: {mse:.4f}")

from sklearn.decomposition import PCA

all_mu, all_labels = [], []
with torch.no_grad():
    for imgs, lbls in test_loader:
        mu_batch, _ = pretrained_vae.encode(imgs.view(-1, 784).to(device))
        all_mu.append(mu_batch.cpu())
        all_labels.append(lbls)

all_mu = torch.cat(all_mu).numpy()
all_labels = torch.cat(all_labels).numpy()
print("Latent vectors shape:", all_mu.shape)

pca = PCA(n_components=2)
latent_2d = pca.fit_transform(all_mu)
print("Variance explained by the 2 components:", np.round(pca.explained_variance_ratio_, 3))

plt.figure(figsize=(8,7))
scatter = plt.scatter(latent_2d[:, 0], latent_2d[:, 1], c=all_labels, cmap="tab10", s=4)
plt.colorbar(scatter, ticks=range(10), label="Digit")
plt.title("VAE latent space of MNIST test digits (PCA, 2D)")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.show()

torch.manual_seed(7)
z = torch.randn(16, latent_dim).to(device)
with torch.no_grad():
    new_digits = pretrained_vae.decode(z).view(-1, 1, 28, 28).cpu()

plt.figure(figsize=(8,8))
for i in range(16):
    plt.subplot(4, 4, i+1)
    plt.imshow(new_digits[i].squeeze(), cmap="gray")
    plt.axis("off")
plt.suptitle("New digits decoded from random latent vectors")
plt.tight_layout()
plt.show()

images, labels = next(iter(test_loader))
with torch.no_grad():
    mu_a, _ = pretrained_vae.encode(images[0].view(1, 784).to(device))
    mu_b, _ = pretrained_vae.encode(images[1].view(1, 784).to(device))
    steps = 10
    row = []
    for t in torch.linspace(0, 1, steps):
        z = (1 - t) * mu_a + t * mu_b
        row.append(pretrained_vae.decode(z).view(28, 28).cpu())

plt.figure(figsize=(14,2))
for i in range(steps):
    plt.subplot(1, steps, i+1)
    plt.imshow(row[i], cmap="gray")
    plt.axis("off")
plt.suptitle(f"Interpolation from digit {labels[0].item()} to digit {labels[1].item()}")
plt.show()

# Algorithm
# 1. Start. Import the libraries and select GPU or CPU.
# 2. Load MNIST and create data loaders (batch size 64).
# 3. Define the encoder (outputs mean μ and log variance) and the decoder.
# 4. Reparameterize: z = μ + σ × ε.
# 5. Define the loss as reconstruction loss + KL divergence.
# 6. Train for 10 epochs with Adam (learning rate 0.001).
# 7. Reconstruct test images.
# 8. Display original and reconstructed images. Stop.
