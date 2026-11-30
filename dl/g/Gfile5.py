# LAB 5: Deep Convolutional GAN (DCGAN) on MNIST

import torch

print("PyTorch version:", torch.__version__)
print("GPU available:", torch.cuda.is_available())

import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using:", device)

class Generator(nn.Module):
    def __init__(self, z_dim, img_channels, features_g):
        super().__init__()
        self.gen = nn.Sequential(
            nn.ConvTranspose2d(z_dim, features_g * 8, 4, 1, 0),
            nn.BatchNorm2d(features_g * 8),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g * 8, features_g * 4, 4, 2, 1),
            nn.BatchNorm2d(features_g * 4),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g * 4, features_g * 2, 4, 2, 1),
            nn.BatchNorm2d(features_g * 2),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g * 2, features_g, 4, 2, 1),
            nn.BatchNorm2d(features_g),
            nn.ReLU(),

            nn.ConvTranspose2d(features_g, img_channels, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, x):
        return self.gen(x)

class Discriminator(nn.Module):
    def __init__(self, img_channels, features_d):
        super().__init__()
        self.disc = nn.Sequential(
            nn.Conv2d(img_channels, features_d, 4, 2, 1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d, features_d * 2, 4, 2, 1),
            nn.BatchNorm2d(features_d * 2),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d * 2, features_d * 4, 4, 2, 1),
            nn.BatchNorm2d(features_d * 4),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d * 4, features_d * 8, 4, 2, 1),
            nn.BatchNorm2d(features_d * 8),
            nn.LeakyReLU(0.2),

            nn.Conv2d(features_d * 8, 1, 4, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.disc(x).view(-1)

def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
            nn.init.normal_(m.weight.data, 0.0, 0.02)

z_dim = 100
img_channels = 1
features_g = 64
features_d = 64

generator = Generator(z_dim, img_channels, features_g).to(device)
discriminator = Discriminator(img_channels, features_d).to(device)
initialize_weights(generator)
initialize_weights(discriminator)
print("Generator and Discriminator created successfully.")

transform = transforms.Compose([
    transforms.Resize(64),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
loader = DataLoader(dataset, batch_size=128, shuffle=True)
print("Training images:", len(dataset))

torch.manual_seed(42)
epochs = 10
criterion = nn.BCELoss()
opt_g = optim.Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = optim.Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))

fixed_noise = torch.randn(16, z_dim, 1, 1, device=device)
progress = {}

for epoch in range(1, epochs + 1):
    generator.train()
    discriminator.train()
    d_total, g_total = 0, 0
    for real, _ in loader:
        real = real.to(device)
        noise = torch.randn(real.size(0), z_dim, 1, 1, device=device)
        fake = generator(noise)

        d_real = discriminator(real)
        d_fake = discriminator(fake.detach())
        loss_d = (criterion(d_real, torch.ones_like(d_real)) +
                  criterion(d_fake, torch.zeros_like(d_fake))) / 2
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()

        output = discriminator(fake)
        loss_g = criterion(output, torch.ones_like(output))
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()

        d_total += loss_d.item()
        g_total += loss_g.item()

    print(f"Epoch [{epoch}/{epochs}]  Discriminator loss: {d_total/len(loader):.4f}  Generator loss: {g_total/len(loader):.4f}")

    if epoch in (1, 5, 10):
        generator.eval()
        with torch.no_grad():
            progress[epoch] = generator(fixed_noise).cpu()

torch.save(generator.state_dict(), "dcgan_generator_mnist.pth")
print("Trained generator saved to dcgan_generator_mnist.pth")

pretrained_generator = Generator(z_dim, img_channels, features_g).to(device)
pretrained_generator.load_state_dict(torch.load("dcgan_generator_mnist.pth", map_location=device))
pretrained_generator.eval()
print("Pre-trained DCGAN generator loaded successfully!")

num_images = 16
torch.manual_seed(1)
noise = torch.randn(num_images, z_dim, 1, 1, device=device)
print("Noise shape:", noise.shape)

with torch.no_grad():
    generated_images = pretrained_generator(noise)

print("Generated image tensor shape:", generated_images.shape)

generated_images = generated_images.cpu()

plt.figure(figsize=(8, 8))
for i in range(16):
    plt.subplot(4, 4, i + 1)
    image = generated_images[i]
    image = (image + 1) / 2
    plt.imshow(image.squeeze(), cmap="gray")
    plt.axis("off")

plt.suptitle("16 digits generated by the pre-trained DCGAN")
plt.tight_layout()
plt.show()

num_images_32 = 32
noise_32 = torch.randn(num_images_32, z_dim, 1, 1, device=device)

with torch.no_grad():
    generated_images_32 = pretrained_generator(noise_32).cpu()

plt.figure(figsize=(12, 6))
for i in range(32):
    plt.subplot(4, 8, i + 1)
    image = (generated_images_32[i] + 1) / 2
    plt.imshow(image.squeeze(), cmap="gray")
    plt.axis("off")

plt.suptitle("32 digits generated by the pre-trained DCGAN")
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 4.5))
for row, ep in enumerate((1, 5, 10)):
    for i in range(8):
        plt.subplot(3, 8, row * 8 + i + 1)
        plt.imshow(((progress[ep][i] + 1) / 2).squeeze(), cmap="gray")
        plt.axis("off")
        if i == 0:
            plt.title(f"Epoch {ep}", fontsize=9, loc="left")
plt.tight_layout()
plt.show()

# Algorithm
# 1. Start. Import the libraries and select the device.
# 2. Define the generator using transposed convolutions, batch normalization, ReLU and a final Tanh.
# 3. Create the generator (latent size 100, 3 channels, 64 features).
# 4. Create 48 random noise vectors.
# 5. Pass the noise through the generator without gradient calculation.
# 6. Display the outputs in an 8 × 6 grid. Stop.
# Note: This generator is untrained, so expect noise-like patterns.
