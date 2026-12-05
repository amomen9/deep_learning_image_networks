#!/usr/bin/env python
# coding: utf-8

# # Introduction to Deep Learning, Assignment 2, Task 1
# 
# <div style="text-align: right">   </div>
# 
# In this notebook we are going to cover two generative models for generating novel images using **PyTorch**:
# 
# 1. Variational Autoencoders (**VAEs**)
# 2. Generative Adversarial Networks (**GANs**)
# 
# <img src="https://lilianweng.github.io/lil-log/assets/images/three-generative-models.png" width="500">
# 
# Your main goal will be to retrain these models on a dataset of your choice and do some experiments on the learned latent space.
# 
# When using the Lab Computers, download the Jupyter Notebook to one of the machines first.
# 
# If you want to use Google Colab, you should first copy this notebook and enable GPU runtime in 'Runtime -> Change runtime type -> Hardware acceleration -> GPU'.
# 

# ### Notation used in the shared settings and the baseline
# 
# - $d$: size of the latent vector; $z \in \mathbb{R}^d$: a latent vector; $\mathcal{N}(0, I)$: the standard normal prior.
# - $x_{uint8}$: a pixel value as stored (0 to 255); $x_{[0,1]}$, $x_{[-1,1]}$: the same value in the two pixel ranges.
# - $P = 3 \cdot 64 \cdot 64 = 12{,}288$: pixel values per image; $x_j$, $\hat{x}_j$: pixel value $j$ of an image and of its reconstruction.
# - $\mu_k$, $\sigma_k^2$: mean and variance of latent dimension $k$ given by the VAE encoder.
# - BCE (binary cross-entropy) and KL (Kullback-Leibler divergence): the reconstruction term and the prior term of the losses.

# In[ ]:


get_ipython().run_line_magic('reset', '-f')


# In[ ]:


# If running in Google Colab, uncomment below to mount your drive:
# from google.colab import drive
# drive.mount('/content/drive', force_remount=True)


# In[ ]:


import os
from tqdm.auto import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'inline')
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision import datasets, transforms

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# In[4]:


# !wget https://surfdrive.surf.nl/s/wxStiBetTKDJC32/download -O face_dataset_64x64.npy


# ### Dataset
# 
# This dataset is called [Flickr-Faces-HQ Dataset](https://github.com/NVlabs/ffhq-dataset). Here we will use a downsampled version of it (64x64x3) that will speed up all the experiments. [Download](https://surfdrive.surf.nl/s/wxStiBetTKDJC32).
# 
# After downloading you should copy it to your working directory (or modify the code to load it from elsewhere).
# 
# After running the notebook on this default dataset you then need to find a dataset of your own.
# 

# ### Our dataset: Oxford 102 Flowers
# 
# [Oxford 102 Flowers](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) (Nilsback and Zisserman, 2008): 8,189 photos of 102 flower species common in the UK, collected for fine-grained classification. The photos have different sizes and aspect ratios.
# 

# The next cell runs once. It downloads the set with **torchvision** into **data/flowers-102/**, scales the shorter side of every photo to 64 px and keeps the middle 64x64 square. All 8,189 images are saved as one **uint8** array of shape (8189, 64, 64, 3) in **data/flowers102_64x64.npy**, the same layout as the face file, so **load_real_samples()** reads it with no other change.
# 
# The official train/val/test split is meant for classification. A generative model learns from all images, so the three splits are joined and shuffled once with a fixed seed.
# 

# In[ ]:


FLOWERS_PATH = 'data/flowers102_64x64.npy'
FLOWERS_ROOT = 'data'


# In[ ]:


def prepare_flowers(path=FLOWERS_PATH, root=FLOWERS_ROOT, size=64, seed=0):
    if os.path.exists(path):
        print(f"{path} already exists, nothing to prepare.")
        return
    to_square = transforms.Compose([
        transforms.Resize(size),       # shorter side to 64 px, aspect ratio kept
        transforms.CenterCrop(size),   # middle 64x64 square, where the flower usually is
    ])
    images = []
    for split in ('train', 'val', 'test'):
        for img, _ in datasets.Flowers102(root, split=split, transform=to_square, download=True):
            images.append(np.asarray(img.convert('RGB'), dtype=np.uint8))
    X = np.stack(images)                                 # (8189, 64, 64, 3)
    X = X[np.random.default_rng(seed).permutation(len(X))]
    np.save(path, X)
    print(f"Saved {X.shape} to {path}")

prepare_flowers()


# In[ ]:


# Loading real samples and converting to PyTorch tensors (B, C, H, W)
def load_real_samples(scale=False, path=FLOWERS_PATH):
    if not os.path.exists(path):
        # Create a synthetic placeholder dataset if file is not yet downloaded
        print(f"Dataset {path} not found. Using synthetic random dataset for demonstration.")
        X = np.random.randint(0, 256, (100, 64, 64, 3), dtype=np.uint8)
    else:
        X = np.load(path)

    # Convert from uint8 [0, 255] (N, H, W, C) to float32 [0, 1] or [-1, 1] (N, C, H, W)
    X = X.astype(np.float32)
    if scale:
        # Scale to [-1, 1] for GANs (matching Tanh activation output)
        X = (X - 127.5) / 127.5
    else:
        # Scale to [0, 1] for CAE and VAE (matching Sigmoid activation output)
        X = X / 255.0

    # Permute dimensions to PyTorch format: (N, C, H, W)
    X = np.transpose(X, (0, 3, 1, 2))
    return torch.tensor(X, dtype=torch.float32)

# We will use this function to display the output of our models throughout this notebook
def grid_plot(images, epoch='', name='', n=3, save=False, scale=False):
    if isinstance(images, torch.Tensor):
        images = images.detach().cpu().numpy()

    # Transpose back from (N, C, H, W) to (N, H, W, C) for matplotlib
    if images.ndim == 4 and images.shape[1] in [1, 3]:
        images = np.transpose(images, (0, 2, 3, 1))

    if scale:
        # Rescale from [-1, 1] to [0, 1] for plotting
        images = (images + 1.0) / 2.0
    images = np.clip(images, 0.0, 1.0)

    fig, axes = plt.subplots(n, n, figsize=(6, 6))
    for index, ax in enumerate(axes.flat):
        if index < len(images):
            ax.imshow(images[index])
        ax.axis('off')
    fig.suptitle(f"{name} {epoch}", fontsize=14)
    plt.tight_layout()
    if save:
        os.makedirs('results', exist_ok=True)
        filename = f"results/generated_plot_e{epoch:03d}.png"
        plt.savefig(filename)
        plt.close()
    plt.show()

dataset = load_real_samples()
sample_indices = np.random.randint(0, len(dataset), min(9, len(dataset)))
grid_plot(dataset[sample_indices], name='Oxford 102 Flowers (64x64x3)', n=3)


# ### Shared settings for all Task 1 models (kickoff)
# 
# #### Introduction
# 
# The CAE (Convolutional Autoencoder), the VAE (Variational Autoencoder) and the GAN (Generative Adversarial Network) share these settings, so their results can be compared:
# 
# - **seed** 0 for Python, NumPy and PyTorch;
# - **held-out split**: the last 10% of the shuffled images (818) are never trained on, and reconstruction losses are measured on them;
# - **latent size** $d = 128$ for the CAE and the VAE;
# - **pixel range** $[0, 1]$ for the CAE and the VAE (sigmoid output) and $[-1, 1]$ for the GAN (tanh output);
# - **fixed latent grid**: 16 vectors $z \sim \mathcal{N}(0, I)$ drawn once from the seed, so samples of different epochs and models start from the same $z$; **fixed_latent_grid** takes $d$ as an argument, so a model with another latent size (the final GAN uses $d = 512$) gets its own fixed grid;
# - **loss-log format**: one row per model, run, epoch, data split and loss term.

# The two pixel ranges are linked by
# 
# $$x_{[0,1]} = \frac{x_{uint8}}{255}, \qquad x_{[-1,1]} = 2\,x_{[0,1]} - 1$$

# #### -##-Example:-##-
# 
# A pixel stored as 191 becomes $191/255 = 0.749$ for the CAE and the VAE, and $2 \cdot 0.749 - 1 = 0.498$ for the GAN, the same value that **load_real_samples(scale=True)** gives with $(191 - 127.5)/127.5$.

# In[ ]:


# Begin: Kickoff settings: seed, held-out split, latent size, pixel range, fixed latent grid and loss-log format shared by the Task 1 models
import random

SEED = 0
HELD_OUT_FRACTION = 0.1   # last 10% of the shuffled images, never trained on
LATENT_DIM = 128          # latent size of the CAE and the VAE
N_GRID = 16               # vectors in the fixed latent grid

def set_seed(seed=SEED):
    ### Python, NumPy and PyTorch (CPU and GPU) generators
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True   ### only deterministic cuDNN algorithms, so a rerun on the same machine repeats
    torch.backends.cudnn.benchmark = False

def split_held_out(data, fraction=HELD_OUT_FRACTION):
    ### prepare_flowers already shuffled the images, so the last ones are a random subset
    n_held_out = int(len(data) * fraction)
    return data[:-n_held_out], data[-n_held_out:]

def to_gan_range(images):
    ### [0, 1] -> [-1, 1], the range of the generator's tanh output
    return 2 * images - 1

def fixed_latent_grid(latent_dim=LATENT_DIM, n=N_GRID, seed=SEED):
    ### The same z for every epoch, model and run with this latent size
    return torch.randn(n, latent_dim, generator=torch.Generator().manual_seed(seed))

loss_log = []   # rows of the shared loss-log format

def log_losses(model, run, epoch, split, **terms):
    ### One row per loss term, e.g. log_losses('vae', 'baseline', 3, 'held-out', bce=0.53, kl=112.0)
    for term, value in terms.items():
        loss_log.append({'model': model, 'run': run, 'epoch': epoch, 'split': split, 'term': term, 'value': float(value)})

set_seed()
train_data, held_out_data = split_held_out(dataset)
print(f"training images {tuple(train_data.shape)}, held-out images {tuple(held_out_data.shape)}")
print(f"pixel range [0, 1]: {dataset.min().item():.3f} to {dataset.max().item():.3f}; "
      f"GAN range [-1, 1]: {to_gan_range(dataset[:256]).min().item():.3f} to {to_gan_range(dataset[:256]).max().item():.3f}")
print(f"fixed latent grid: {tuple(fixed_latent_grid().shape)}, the same z on every call: "
      f"{torch.equal(fixed_latent_grid(), fixed_latent_grid())}")
# End: Kickoff settings


# In[7]:


# Settings
SEED = 0
LATENT_DIM = 128
FILTERS = 128
BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3
HELD_OUT_FRACTION = 0.1

torch.manual_seed(SEED)
np.random.seed(SEED)

# Last 10% of the (already shuffled) images are kept aside and never trained on
n_held_out = int(len(dataset) * HELD_OUT_FRACTION)
train_data = dataset[:-n_held_out]
held_out_data = dataset[-n_held_out:]
print(train_data.shape, held_out_data.shape)


# ## 2.1 Introduction
# 
# The generative models that we are going to cover both have the following components:
# 
# 1. A downsampling architecture (encoder in case of VAE, and discriminator in case of GAN) to either extract features from the data or model its distribution.
# 2. An upsampling architecture (decoder for VAE, generator for GAN) that will use some kind of latent vector to generate new samples that resemble the data that it was trained on.
# 
# Since we are going to be dealing with images, we are going to use convolutional networks for upsampling and downsampling, similar to what you see below.
# 
# <img src="https://i2.wp.com/sefiks.com/wp-content/uploads/2018/03/convolutional-autoencoder.png" width="500">
# 
# #### Code for building these components in PyTorch:
# 

# In[ ]:


class ConvEncoder(nn.Module):
    """
    Build a basic downsampling convolutional network in PyTorch
    """
    def __init__(self, in_channels=3, out_dim=512, filters=128, n_downsampling_layers=4, out_activation='sigmoid'):
        super().__init__()
        layers = []
        c_in = in_channels
        for _ in range(n_downsampling_layers):
            layers.append(nn.Conv2d(c_in, filters, kernel_size=3, stride=2, padding=1))
            layers.append(nn.ReLU(inplace=True))
            c_in = filters
        self.conv_net = nn.Sequential(*layers)
        self.flatten = nn.Flatten()
        # 64x64 after 4 downsamplings (stride 2) becomes 4x4 spatial resolution
        self.fc = nn.Linear(filters * 4 * 4, out_dim)
        self.out_activation = out_activation

    def forward(self, x):
        h = self.conv_net(x)
        h = self.flatten(h)
        out = self.fc(h)
        if self.out_activation == 'sigmoid':
            return torch.sigmoid(out)
        elif self.out_activation == 'tanh':
            return torch.tanh(out)
        return out


class ConvDecoder(nn.Module):
    """
    Build a deconvolutional network for decoding/upscaling latent vectors in PyTorch

    When building the deconvolutional architecture, usually it is best to use the same layer sizes that
    were used in the downsampling network and ConvTranspose2d layers are used instead of Conv2d layers.
    Using matching layers and hyperparameters ensures that the dimensionality of our output matches the
    shape of our input images (64x64x3).
    """
    def __init__(self, latent_dim=512, out_channels=3, filters=128, n_upsampling_layers=4, activation_out='sigmoid'):
        super().__init__()
        self.filters = filters
        self.fc = nn.Linear(latent_dim, filters * 4 * 4)
        layers = []
        for _ in range(n_upsampling_layers):
            layers.append(nn.ConvTranspose2d(filters, filters, kernel_size=3, stride=2, padding=1, output_padding=1))
            layers.append(nn.ReLU(inplace=True))
        self.deconv_net = nn.Sequential(*layers)
        self.conv_out = nn.Conv2d(filters, out_channels, kernel_size=3, stride=1, padding=1)
        self.activation_out = activation_out

    def forward(self, z):
        h = F.relu(self.fc(z))
        h = h.view(-1, self.filters, 4, 4)
        h = self.deconv_net(h)
        out = self.conv_out(h)
        if self.activation_out == 'sigmoid':
            return torch.sigmoid(out)
        elif self.activation_out == 'tanh':
            return torch.tanh(out)
        return out


# ### Convolutional Autoencoder example
# 
# Using these two basic building blocks we can now build a Convolutional Autoencoder (CAE).
# 
# <img src="https://lilianweng.github.io/lil-log/assets/images/autoencoder-architecture.png" width="500">
# 
# Even though it's not a generative model, CAE is a great way to illustrate how these two components (convolutional and deconvolutional networks) can be used together to reconstruct images.
# 
# You can view such model as a compression/dimensionality reduction method as each image gets compressed to a vector of numbers by the encoder and gets decompressed back into an image using the decoder network.
# 

# In[9]:


class CAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=512, filters=128):
        super().__init__()
        self.encoder = ConvEncoder(in_channels=in_channels, out_dim=latent_dim, filters=filters, out_activation='sigmoid')
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels, filters=filters, activation_out='sigmoid')

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


# In[10]:


# Evaluation and training

def evaluate(model, data):
    """Mean BCE and mean squared error per pixel value on a dataset."""
    model.eval()
    bce_sum, mse_sum = 0.0, 0.0
    with torch.no_grad():
        for (x,) in DataLoader(TensorDataset(data), batch_size=BATCH_SIZE):
            x = x.to(device)
            recon = model(x)
            bce_sum += F.binary_cross_entropy(recon, x, reduction='sum').item()
            mse_sum += F.mse_loss(recon, x, reduction='sum').item()
    return bce_sum / data.numel(), mse_sum / data.numel()

torch.manual_seed(SEED)
cae = CAE(in_channels=3, latent_dim=LATENT_DIM, filters=FILTERS).to(device)
optimizer = optim.Adam(cae.parameters(), lr=LR)
criterion = nn.BCELoss()
dataloader = DataLoader(TensorDataset(train_data), batch_size=BATCH_SIZE, shuffle=True)

train_curve, held_curve = [], []
for epoch in range(EPOCHS):
    cae.train()
    total_loss = 0.0
    for (batch_x,) in dataloader:
        batch_x = batch_x.to(device)
        optimizer.zero_grad()
        loss = criterion(cae(batch_x), batch_x)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_x)
    train_curve.append(total_loss / len(train_data))
    held_curve.append(evaluate(cae, held_out_data)[0])
    print(f"Epoch {epoch+1}/{EPOCHS} - train loss: {train_curve[-1]:.4f} - held-out loss: {held_curve[-1]:.4f}")

held_bce, held_mse = evaluate(cae, held_out_data)
print(f"\nFinal (latent_dim={LATENT_DIM}): train BCE {train_curve[-1]:.4f} | "
      f"held-out BCE {held_bce:.4f} | held-out MSE {held_mse:.5f}")


# In[11]:


# Loss curves

os.makedirs('results', exist_ok=True)

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(range(1, EPOCHS + 1), train_curve, label='train')
ax.plot(range(1, EPOCHS + 1), held_curve, linestyle='--', label='held-out')
ax.set_xlabel('epoch')
ax.set_ylabel('BCE per pixel value')
ax.set_title(f'CAE loss (latent_dim = {LATENT_DIM})')
ax.legend()
fig.tight_layout()
fig.savefig('results/cae_loss_curves.png', dpi=150)
plt.show()


# In[12]:


# Originals and Reconstructions

n_show = 8
shown = held_out_data[:n_show]
cae.eval()
with torch.no_grad():
    recon_shown = cae(shown.to(device)).cpu()

fig, axes = plt.subplots(2, n_show, figsize=(2 * n_show, 4.6))
for c in range(n_show):
    for r, imgs in enumerate([shown, recon_shown]):
        axes[r, c].imshow(imgs[c].permute(1, 2, 0).clamp(0, 1).numpy())
        axes[r, c].axis('off')
axes[0, 0].set_title('Original', loc='left')
axes[1, 0].set_title('Reconstruction', loc='left')
fig.tight_layout()
fig.savefig('results/cae_reconstructions.png', dpi=150)
plt.show()


# *Note: You may experiment with the latent dimensionality and number of filters in your convolutional network to see how it affects the reconstruction quality. Remember that this also affects the size of the model and time it takes to train.*
# 

# ---
# ---
# 
# ## 2.2 Variational Autoencoders (VAEs)
# 
# <img src="https://lilianweng.github.io/lil-log/assets/images/vae-gaussian.png" width="500">
# 
# #### Encoder network
# This defines the approximate posterior distribution $q(z|x)$, which takes as input an observation and outputs parameters for the conditional distribution of the latent representation (mean $\mu$ and log-variance $\log \sigma^2$). We output log-variance instead of variance directly for numerical stability.
# 
# #### Decoder network
# This defines the conditional distribution $p(x|z)$, taking latent sample $z$ as input and reconstructing the observation. We model the latent prior as a standard unit Gaussian $\mathcal{N}(0, I)$.
# 
# #### Reparameterization trick
# To sample $z$ differentiably during training, we apply the reparameterization trick:
# $$z = \mu + \sigma \odot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)$$
# where $\sigma = \exp(0.5 \cdot \log \sigma^2)$.
# 
# #### Loss Function
# The VAE loss consists of two parts:
# 1. **Reconstruction loss:** Binary cross entropy (or MSE) between reconstructed image and original image.
# 2. **KL Divergence:** Analytical KL divergence between $\mathcal{N}(\mu, \sigma^2)$ and $\mathcal{N}(0, I)$:
# $$\mathcal{L}_{\text{KL}} = -\frac{1}{2} \sum_{j} \left( 1 + \log \sigma_j^2 - \mu_j^2 - \sigma_j^2 \right)$$
# 

# In[ ]:


class VAE(nn.Module):
    def __init__(self, in_channels=3, latent_dim=64, filters=64, n_downsampling_layers=4):
        super().__init__()
        self.latent_dim = latent_dim
        self.filters = filters

        # Downsampling convolutional encoder backbone
        layers = []
        c_in = in_channels
        for _ in range(n_downsampling_layers):
            layers.append(nn.Conv2d(c_in, filters, kernel_size=3, stride=2, padding=1))
            layers.append(nn.ReLU(inplace=True))
            c_in = filters
        self.encoder_backbone = nn.Sequential(*layers)
        self.flatten = nn.Flatten()

        # Linear projection heads for mean and log-variance
        self.fc_mu = nn.Linear(filters * 4 * 4, latent_dim)
        self.fc_logvar = nn.Linear(filters * 4 * 4, latent_dim)

        # Deconvolutional decoder
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=in_channels, filters=filters, activation_out='sigmoid')

    def encode(self, x):
        h = self.flatten(self.encoder_backbone(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

def vae_loss_function(recon_x, x, mu, logvar):
    # Binary cross entropy reconstruction loss
    bce = F.binary_cross_entropy(recon_x, x, reduction='sum')
    # Analytical KL divergence
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    # Normalize by batch size
    return (bce + kl) / x.size(0)


# In[14]:


VAE_LATENT_DIM = 128   
BETA = 1.0 

def vae_terms(recon, x, mu, logvar):
    """Reconstruction (BCE) and KL divergence, each summed over the batch."""
    rec = F.binary_cross_entropy(recon, x, reduction='sum')
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return rec, kl

def evaluate_vae(model, data):
    """Mean reconstruction term and mean KL term per image."""
    model.eval()
    rec_sum, kl_sum = 0.0, 0.0
    with torch.no_grad():
        for (x,) in DataLoader(TensorDataset(data), batch_size=BATCH_SIZE):
            x = x.to(device)
            recon, mu, logvar = model(x)
            rec, kl = vae_terms(recon, x, mu, logvar)
            rec_sum += rec.item()
            kl_sum += kl.item()
    return rec_sum / len(data), kl_sum / len(data)


# In[15]:


# Training the VAE

torch.manual_seed(SEED)
vae = VAE(in_channels=3, latent_dim=VAE_LATENT_DIM, filters=FILTERS).to(device)
optimizer = optim.Adam(vae.parameters(), lr=LR)
dataloader = DataLoader(TensorDataset(train_data), batch_size=BATCH_SIZE, shuffle=True)

history = {"train_rec": [], "train_kl": [], "val_rec": [], "val_kl": []}
for epoch in range(EPOCHS):
    vae.train()
    rec_sum, kl_sum = 0.0, 0.0
    for (x,) in dataloader:
        x = x.to(device)
        optimizer.zero_grad()
        recon, mu, logvar = vae(x)
        rec, kl = vae_terms(recon, x, mu, logvar)
        loss = (rec + BETA * kl) / len(x)
        loss.backward()
        optimizer.step()
        rec_sum += rec.item()
        kl_sum += kl.item()
    history["train_rec"].append(rec_sum / len(train_data))
    history["train_kl"].append(kl_sum / len(train_data))
    val_rec, val_kl = evaluate_vae(vae, held_out_data)
    history["val_rec"].append(val_rec)
    history["val_kl"].append(val_kl)
    print(f"Epoch {epoch+1}/{EPOCHS} - train: rec {history['train_rec'][-1]:.1f}, KL {history['train_kl'][-1]:.1f}"
          f" | validation: rec {val_rec:.1f}, KL {val_kl:.1f}")

n_pixel_values = 3 * 64 * 64
print(f"\nFinal validation reconstruction BCE per pixel value: {history['val_rec'][-1] / n_pixel_values:.4f}")


# In[16]:


os.makedirs('results', exist_ok=True)
epochs_axis = range(1, EPOCHS + 1)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(epochs_axis, history["train_rec"], label='train')
axes[0].plot(epochs_axis, history["val_rec"], linestyle='--', label='validation')
axes[0].set_title('Reconstruction term (BCE per image)')
axes[1].plot(epochs_axis, history["train_kl"], label='train')
axes[1].plot(epochs_axis, history["val_kl"], linestyle='--', label='validation')
axes[1].set_title('KL term (per image)')
for ax in axes:
    ax.set_xticks(range(0, EPOCHS + 1, 5))
    ax.set_xlabel('epoch')
    ax.legend()
fig.suptitle(f'VAE training (latent_dim = {VAE_LATENT_DIM}, beta = {BETA})')
fig.tight_layout()
fig.savefig(f'results/vae_loss_curves_z{VAE_LATENT_DIM}_beta{BETA}.png', dpi=150)
plt.show()


# *Note: again, you might experiment with the latent dimensionality, batch size and the architecture of your convolutional nets to see how it affects the generative capabilities of this model.*
# 

# In[17]:


n_show = 8
shown = held_out_data[:n_show]
tag = f'z{VAE_LATENT_DIM}_beta{BETA}'
os.makedirs('results', exist_ok=True)

vae.eval()
with torch.no_grad():
    mu_shown, _ = vae.encode(shown.to(device))
    recon_shown = vae.decoder(mu_shown).cpu()          # decode the mean: no random noise

    g = torch.Generator().manual_seed(SEED)
    z = torch.randn(2 * n_show, VAE_LATENT_DIM, generator=g).to(device)
    samples = vae.decoder(z).cpu()                     # new images from the prior N(0, I)

# Figure 1: originals vs reconstructions
fig, axes = plt.subplots(2, n_show, figsize=(2 * n_show, 4.6))
for c in range(n_show):
    for r, imgs in enumerate([shown, recon_shown]):
        axes[r, c].imshow(imgs[c].permute(1, 2, 0).clamp(0, 1).numpy())
        axes[r, c].axis('off')
axes[0, 0].set_title('Original', loc='left')
axes[1, 0].set_title('VAE reconstruction', loc='left')
fig.tight_layout()
fig.savefig(f'results/vae_reconstructions_{tag}.png', dpi=150)
plt.show()

# Figure 2: random samples from the prior
fig, axes = plt.subplots(2, n_show, figsize=(2 * n_show, 4.6))
for i, ax in enumerate(axes.flat):
    ax.imshow(samples[i].permute(1, 2, 0).clamp(0, 1).numpy())
    ax.axis('off')
fig.suptitle(f'VAE samples from N(0, I) (latent_dim = {VAE_LATENT_DIM}, beta = {BETA})')
fig.tight_layout()
fig.savefig(f'results/vae_samples_{tag}.png', dpi=150)
plt.show()


# In[18]:


n_steps = 10
n_pairs = 3
tag = f'z{VAE_LATENT_DIM}_beta{BETA}'
os.makedirs('results', exist_ok=True)

alphas = torch.linspace(0, 1, n_steps)
g = torch.Generator().manual_seed(SEED + 1)
z1 = torch.randn(n_pairs, VAE_LATENT_DIM, generator=g)
z2 = torch.randn(n_pairs, VAE_LATENT_DIM, generator=g)

vae.eval()
rows = []
with torch.no_grad():
    for p in range(n_pairs):
        z_path = torch.stack([(1 - a) * z1[p] + a * z2[p] for a in alphas]).to(device)
        rows.append(vae.decoder(z_path).cpu())

fig, axes = plt.subplots(n_pairs, n_steps, figsize=(1.8 * n_steps, 1.9 * n_pairs))
for r in range(n_pairs):
    for c in range(n_steps):
        axes[r, c].imshow(rows[r][c].permute(1, 2, 0).clamp(0, 1).numpy())
        axes[r, c].axis('off')
        if r == 0:
            axes[r, c].set_title(f'α={alphas[c]:.2f}', fontsize=9)
fig.suptitle(f'VAE latent interpolation (latent_dim = {VAE_LATENT_DIM}, beta = {BETA})')
fig.tight_layout()
fig.savefig(f'results/vae_interpolation_{tag}.png', dpi=150)
plt.show()


# In[19]:


BETAS = [0.1, 0.5, 1.0, 2.0, 4.0]
n_pixel_values = 3 * 64 * 64

def train_vae(beta):
    torch.manual_seed(SEED)
    model = VAE(in_channels=3, latent_dim=VAE_LATENT_DIM, filters=FILTERS).to(device)
    opt = optim.Adam(model.parameters(), lr=LR)
    loader = DataLoader(TensorDataset(train_data), batch_size=BATCH_SIZE, shuffle=True)
    hist = {"val_rec": [], "val_kl": []}
    for epoch in range(EPOCHS):
        model.train()
        for (x,) in loader:
            x = x.to(device)
            opt.zero_grad()
            recon, mu, logvar = model(x)
            rec, kl = vae_terms(recon, x, mu, logvar)
            loss = (rec + beta * kl) / len(x)
            loss.backward()
            opt.step()
        val_rec, val_kl = evaluate_vae(model, held_out_data)
        hist["val_rec"].append(val_rec)
        hist["val_kl"].append(val_kl)
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"beta {beta} | epoch {epoch+1}/{EPOCHS} | validation rec {val_rec:.1f}, KL {val_kl:.1f}")
    return model, hist

sweep_models, sweep_hist = {}, {}
for beta in BETAS:
    print(f"\n--- beta = {beta} ---")
    sweep_models[beta], sweep_hist[beta] = train_vae(beta)


# In[20]:


def active_units(model, data, threshold=0.01):
    """Number of latent dimensions whose average KL (in nats) exceeds the threshold."""
    model.eval()
    kl_dim_sum = torch.zeros(VAE_LATENT_DIM, device=device)
    with torch.no_grad():
        for (x,) in DataLoader(TensorDataset(data), batch_size=BATCH_SIZE):
            _, mu, logvar = model(x.to(device))
            kl_dim_sum += (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(dim=0)
    kl_per_dim = kl_dim_sum / len(data)
    return int((kl_per_dim > threshold).sum().item()), kl_per_dim.cpu()

def mse_from_mean(model, data):
    """Mean squared error per pixel value when decoding the mean mu (no noise)."""
    model.eval()
    total = 0.0
    with torch.no_grad():
        for (x,) in DataLoader(TensorDataset(data), batch_size=BATCH_SIZE):
            x = x.to(device)
            mu, _ = model.encode(x)
            total += F.mse_loss(model.decoder(mu), x, reduction='sum').item()
    return total / data.numel()

rows = []
for beta in BETAS:
    m, h = sweep_models[beta], sweep_hist[beta]
    n_active, _ = active_units(m, held_out_data)
    rows.append({
        "beta": beta,
        "val rec / image": round(h["val_rec"][-1], 1),
        "val rec / pixel value": round(h["val_rec"][-1] / n_pixel_values, 4),
        "val KL / image": round(h["val_kl"][-1], 1),
        "val MSE (decode mu)": round(mse_from_mean(m, held_out_data), 5),
        f"active dims (of {VAE_LATENT_DIM})": n_active,
    })
sweep_table = pd.DataFrame(rows)
display(sweep_table)
os.makedirs('results', exist_ok=True)
sweep_table.to_csv(f'results/vae_beta_sweep_z{VAE_LATENT_DIM}.csv', index=False)


# In[21]:


epochs_axis = range(1, EPOCHS + 1)
colors = plt.cm.viridis([i / (len(BETAS) - 1) for i in range(len(BETAS))])

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for beta, col in zip(BETAS, colors):
    axes[0].plot(epochs_axis, sweep_hist[beta]["val_rec"], color=col, label=f'beta = {beta}')
    axes[1].plot(epochs_axis, sweep_hist[beta]["val_kl"], color=col, label=f'beta = {beta}')
axes[0].set_title('Validation reconstruction term (BCE per image)')
axes[1].set_title('Validation KL term (per image)')
for ax in axes:
    ax.set_xticks(range(0, EPOCHS + 1, 5))
    ax.set_xlabel('epoch')
    ax.legend()
fig.suptitle(f'VAE beta sweep (latent_dim = {VAE_LATENT_DIM})')
fig.tight_layout()
fig.savefig(f'results/vae_beta_sweep_curves_z{VAE_LATENT_DIM}.png', dpi=150)
plt.show()


# In[22]:


n_cols = 8
g = torch.Generator().manual_seed(SEED)
z_fixed = torch.randn(n_cols, VAE_LATENT_DIM, generator=g).to(device)

fig, axes = plt.subplots(len(BETAS), n_cols, figsize=(2 * n_cols, 2.2 * len(BETAS)))
for r, beta in enumerate(BETAS):
    sweep_models[beta].eval()
    with torch.no_grad():
        imgs = sweep_models[beta].decoder(z_fixed).cpu()
    for c in range(n_cols):
        axes[r, c].imshow(imgs[c].permute(1, 2, 0).clamp(0, 1).numpy())
        axes[r, c].axis('off')
    axes[r, 0].set_title(f'beta = {beta}', loc='left', fontsize=11)
fig.suptitle(f'VAE samples from N(0, I), same z in every row (latent_dim = {VAE_LATENT_DIM})')
fig.tight_layout()
fig.savefig(f'results/vae_beta_sweep_samples_z{VAE_LATENT_DIM}.png', dpi=150)
plt.show()


# In[23]:


assert LATENT_DIM == VAE_LATENT_DIM, "cae and vae should have the same code size"

n_show = 8
shown = held_out_data[:n_show]
os.makedirs('results', exist_ok=True)

cae.eval()
vae.eval()
with torch.no_grad():
    x = shown.to(device)
    cae_recon = cae(x).cpu()
    mu, _ = vae.encode(x)
    vae_recon = vae.decoder(mu).cpu()          # decode the mean: no sampling

rows = [('Original', shown), ('CAE', cae_recon), ('VAE', vae_recon)]
fig, axes = plt.subplots(len(rows), n_show, figsize=(1.2 * n_show, 1.25 * len(rows)))
for r, (label, imgs) in enumerate(rows):
    for c in range(n_show):
        ax = axes[r, c]
        ax.imshow(imgs[c].permute(1, 2, 0).clamp(0, 1).numpy())
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[r, 0].set_ylabel(label, fontsize=11)
fig.subplots_adjust(wspace=0.03, hspace=0.03)
fig.savefig(f'results/reconstructions_cae_vae_z{VAE_LATENT_DIM}.png', dpi=200, bbox_inches='tight')
plt.show()


# ### Baseline on Flowers: the starter settings
# 
# #### Introduction
# 
# The CAE and the VAE of the starter notebook, with its settings unchanged, trained on the shared training split and logged in the shared format. They are the reference for the tuned CAE and VAE runs:
# 
# - CAE: $d = 512$, 128 filters, batch size 64;
# - VAE: $d = 64$, 64 filters, batch size 8;
# - both: Adam with learning rate $10^{-3}$ and 5 epochs, as in the starter cells.
# 
# The GAN baseline is run 0 of the GAN section (the starter generator and discriminator).

# #### Logged terms
# 
# For an image $x$ with reconstruction $\hat{x}$, both models log the BCE per pixel value, and the VAE also logs its KL term per image:
# 
# $$\mathrm{BCE} = -\frac{1}{P} \sum_{j=1}^{P} \big[x_j \ln \hat{x}_j + (1 - x_j) \ln (1 - \hat{x}_j)\big], \qquad \mathrm{KL} = -\frac{1}{2} \sum_{k=1}^{d} \big(1 + \ln \sigma_k^2 - \mu_k^2 - \sigma_k^2\big)$$
# 
# The CAE minimizes the mean BCE; the VAE minimizes $P \cdot \mathrm{BCE} + \mathrm{KL}$ per image (the starter **vae_loss_function**).

# #### -##-Example:-##-
# 
# A pixel value $x_j = 0.8$ reconstructed as $\hat{x}_j = 0.7$ costs $-(0.8 \ln 0.7 + 0.2 \ln 0.3) = 0.285 + 0.241 = 0.526$. Even a perfect $\hat{x}_j = 0.8$ costs $-(0.8 \ln 0.8 + 0.2 \ln 0.2) = 0.500$, which is why the BCE of these images stays near 0.5. A latent dimension with $\mu_k = 1$ and $\sigma_k^2 = 1$ adds $-\frac{1}{2}(1 + 0 - 1 - 1) = 0.5$ to the KL term.

# In[ ]:


# Begin: Baseline on Flowers: the starter CAE and VAE settings on the shared split, logged in the shared format
BASELINE_SETTINGS = {
    'cae': dict(latent_dim=512, filters=128, batch_size=64, epochs=5),
    'vae': dict(latent_dim=64, filters=64, batch_size=8, epochs=5),
}

def loss_terms(model, kind, x):
    ### BCE summed over the pixel values and KL summed over the images (0 for the CAE)
    if kind == 'cae':
        recon, kl = model(x), torch.zeros((), device=x.device)
    else:
        recon, mu, logvar = model(x)
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return F.binary_cross_entropy(recon, x, reduction='sum'), kl

def log_baseline_terms(kind, epoch, split, sums, data):
    ### BCE per pixel value for both models, KL per image for the VAE
    terms = {'bce': sums[0].item() / data.numel()}
    if kind == 'vae':
        terms['kl'] = sums[1].item() / len(data)
    log_losses(kind, 'baseline', epoch, split, **terms)

def train_baseline(kind):
    ### Starter model, loss and settings; logs the training and held-out terms after every epoch
    cfg = BASELINE_SETTINGS[kind]
    set_seed()
    model = (CAE if kind == 'cae' else VAE)(in_channels=3, latent_dim=cfg['latent_dim'], filters=cfg['filters']).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(train_data), batch_size=cfg['batch_size'], shuffle=True)
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        sums = torch.zeros(2, device=device)
        for (x,) in loader:
            x = x.to(device)
            bce, kl = loss_terms(model, kind, x)
            ### Starter losses: mean BCE per pixel value for the CAE, (BCE + KL) per image for the VAE
            loss = bce / x.numel() if kind == 'cae' else (bce + kl) / len(x)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            sums += torch.stack([bce.detach(), kl.detach()])
        log_baseline_terms(kind, epoch, 'train', sums, train_data)
        model.eval()
        sums = torch.zeros(2, device=device)
        with torch.no_grad():
            for (x,) in DataLoader(TensorDataset(held_out_data), batch_size=256):
                sums += torch.stack(loss_terms(model, kind, x.to(device)))
        log_baseline_terms(kind, epoch, 'held-out', sums, held_out_data)
    return model

baseline_cae = train_baseline('cae')
baseline_vae = train_baseline('vae')
baseline_log = pd.DataFrame(loss_log).query("run == 'baseline'")
display(baseline_log.pivot_table(index=['model', 'epoch'], columns=['split', 'term'], values='value').round(4))
# End: Baseline on Flowers


# Held-out originals, their CAE and VAE reconstructions (the VAE decodes the mean $\mu$, without noise), and VAE samples decoded from the first 8 vectors of the fixed latent grid.

# In[ ]:


# Begin: Baseline images: held-out originals, CAE and VAE reconstructions, and VAE samples from the fixed latent grid
def show_baseline_images(n_show=8):
    ### Rows: originals, CAE reconstructions, VAE reconstructions of the mean, VAE samples from the fixed grid
    shown = held_out_data[:n_show].to(device)
    baseline_cae.eval()
    baseline_vae.eval()
    with torch.no_grad():
        mu, _ = baseline_vae.encode(shown)
        z = fixed_latent_grid(BASELINE_SETTINGS['vae']['latent_dim'])[:n_show].to(device)
        rows = [('held-out original', shown), ('CAE, d = 512', baseline_cae(shown)),
                ('VAE, d = 64', baseline_vae.decoder(mu)), ('VAE sample, fixed z', baseline_vae.decoder(z))]
    fig, axes = plt.subplots(len(rows), n_show, figsize=(1.6 * n_show, 1.75 * len(rows)))
    for r, (name, images) in enumerate(rows):
        for c in range(n_show):
            axes[r, c].imshow(images[c].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(name, fontsize=8)
    fig.suptitle('Baseline: starter settings, 5 epochs')
    fig.tight_layout()
    plt.show()

show_baseline_images()
# End: Baseline images


# #### Observations
# 
# - After 5 epochs the held-out BCE per pixel value is 0.548 for the CAE and 0.539 for the VAE. The held-out values stay at or below the training values (the training value is the mean over an epoch in which the model still improves), so neither model overfits yet.
# - The VAE's lower BCE, despite its smaller code ($d = 64$ against 512), comes at least partly from its batch size: 8 instead of 64 gives it 4,610 gradient steps in 5 epochs against 580 for the CAE.
# - The held-out KL term of the VAE grows from 76 to 99 per image: as the reconstructions improve, the encoder moves further from the prior to carry more information about each image.
# - Both reconstructions are blurry. The CAE gives most flowers a pink cast and loses white petals; the VAE keeps the main colors.
# - The VAE samples from the fixed grid are soft blobs of flower colors on green backgrounds: after 5 epochs the decoder has learned the color layout of the data set, not yet flower shapes.

# ---
# 
# ## 2.3 Generative Adversarial Networks (GANs)
# 
# ### GAN architecture
# Generative adversarial networks consist of two models: a generative model and a discriminative model.
# 
# <img src="https://media.springernature.com/original/springer-static/image/chp%3A10.1007%2F978-1-4842-3679-6_8/MediaObjects/463582_1_En_8_Fig1_HTML.jpg" width="500">
# 
# **The discriminator** model is a classifier that determines whether a given image looks like a real image from the dataset or like an artificially created image. This is a binary classifier implemented as a convolutional neural network (CNN).
# 
# **The generator** model takes random input vectors (noise) and transforms them into images through a deconvolutional neural network.
# 
# Over the course of training iterations, the weights in the discriminator and the generator are updated through backpropagation. The discriminator learns to distinguish real images from generated ones, while the generator learns to produce convincing images that deceive the discriminator.
# 

# In[ ]:


# =====================================================================================
# GAN development history (all runs on Oxford 102 Flowers, 64x64x3, data in [-1, 1],
# Adam lr=2e-4, betas=(0.5, 0.999), batch size 64, Sigmoid + BCELoss throughout)
#
# Run 0 (20 Nov): original course models (GeneratorOriginal + DiscriminatorOriginal).
#   The discriminator was far too strong for the generator: by epoch 64 the generator
#   had fully collapsed (all 9 samples identical, saturated red/blue/magenta stripes).
#   Stripes = checkerboard artifacts from 3x3 / stride-2 transposed convolutions.
#
# Run 1 (20 Nov): balanced the two networks. DCGAN-style Generator (4x4 transposed
#   convs + BatchNorm, filters=64, latent_dim=256) vs DiscriminatorV1 (3x3 convs,
#   BatchNorm on every layer). No collapse: colour blobs at epoch 31, petals and
#   flower centres at epoch 49, horizontal streaks at epoch 51 (discriminator briefly
#   overpowering the generator), recovered by epoch 55.
#
# Run 2 (22 Nov): latent_dim 256 -> 512 and the same number of filters in both
#   networks (filters=128). DiscriminatorBaseline (also removed batch-norm from first layer).
#   Samples stayed blurry and patchy: the generator has ~19M parameters vs ~0.45M
#   for the discriminator, so the discriminator was now too weak.
#
# Run 3 (22 Nov, final): the discriminator mirrors the generator's channels
#   (D: 128 -> 256 -> 512 -> 1024, G: 1024 -> 512 -> 256 -> 128), 4x4 kernels,
#   BatchNorm. 100 epochs; epoch 85 selected for the latent-space experiments.
# =====================================================================================

class Discriminator(nn.Module):
    """
    FINAL discriminator (run 3), DCGAN-style for 64x64 RGB images.
    Mirrors the Generator: 4x4 kernels, channels double at each step
    (filters -> 2f -> 4f -> 8f), BatchNorm on all but the first layer.
    """
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(filters, filters*2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(filters*2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(filters*2, filters*4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(filters*4),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(filters*4, filters*8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(filters*8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters*8 * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class Generator(nn.Module):
    """
    DCGAN-style generator, used in runs 1, 2 and 3. 4x4 transposed convs + BatchNorm, channels halve at each
    step (8f -> 4f -> 2f -> f -> 3). Run 1: filters=64, latent_dim=256.
    Runs 2 and 3: filters=128, latent_dim=512.
    """
    def __init__(self, latent_dim=256, out_channels=3, filters=64):
        super().__init__()
        f = filters
        layers = [nn.ConvTranspose2d(latent_dim, f*8, 4, 1, 0, bias=False),
                  nn.BatchNorm2d(f*8), nn.ReLU(True)]
        c = f*8
        for _ in range(3):
            layers += [nn.ConvTranspose2d(c, c//2, 4, 2, 1, bias=False),
                       nn.BatchNorm2d(c//2), nn.ReLU(True)]
            c //= 2
        layers += [nn.ConvTranspose2d(c, out_channels, 4, 2, 1), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z.view(z.size(0), -1, 1, 1))


# ### Defining custom functions for training your GANs
# 
# ---
# 

# In[ ]:


def train_gan(generator, discriminator, dataset_scaled, latent_dim, n_epochs=20, batch_size=64, lr=0.0002, beta_1=0.5, save_root="checkpoints", run_name=None):

    if run_name is None:
        run_name = "run_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(save_root, run_name)

    base, i = run_dir, 1
    while os.path.exists(run_dir):
        run_dir = f"{base}_{i}"
        i += 1
    os.makedirs(run_dir)

    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(beta_1, 0.999))
    optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(beta_1, 0.999))
    criterion = nn.BCELoss()

    dataloader = DataLoader(TensorDataset(dataset_scaled), batch_size=batch_size, shuffle=True, drop_last=True)

    # --- Progress bars: created ONCE so they stay at the top of the output ---
    epoch_bar = tqdm(total=n_epochs, desc="Epochs", position=0)
    batch_bar = tqdm(total=len(dataloader), desc="Batches", position=1)
    print(f"Saving checkpoints to: {run_dir}")

    for epoch in range(n_epochs):
        sum_d, sum_g, sum_dx, sum_dgz, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        batch_bar.reset(total=len(dataloader))          # reuse the same bar each epoch
        batch_bar.set_description(f"Epoch {epoch+1}/{n_epochs}")

        for (real_images,) in dataloader:
            current_batch_size = real_images.size(0)
            real_images = real_images.to(device)

            real_labels = torch.ones(current_batch_size, 1, device=device)
            fake_labels = torch.zeros(current_batch_size, 1, device=device)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()

            outputs_real = discriminator(real_images)
            d_loss_real = criterion(outputs_real, real_labels)

            z = torch.randn(current_batch_size, latent_dim, device=device)
            fake_images = generator(z)
            outputs_fake = discriminator(fake_images.detach())
            d_loss_fake = criterion(outputs_fake, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            optimizer_d.step()

            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            outputs = discriminator(fake_images)
            g_loss = criterion(outputs, real_labels)
            g_loss.backward()
            optimizer_g.step()

            # Running averages for the epoch summary
            sum_d   += d_loss.item()
            sum_g   += g_loss.item()
            sum_dx  += outputs_real.mean().item()
            sum_dgz += outputs_fake.mean().item()
            n_batches += 1

            batch_bar.set_postfix(d_loss=f"{d_loss.item():.3f}", g_loss=f"{g_loss.item():.3f}")
            batch_bar.update(1)

        epoch_bar.update(1)

        #  Epoch summary
        print(f"Epoch {epoch+1}: d_loss={sum_d/n_batches:.3f}  g_loss={sum_g/n_batches:.3f}  "
              f"D(x)={sum_dx/n_batches:.3f}  D(G(z))={sum_dgz/n_batches:.3f}")

        # Begin: Loss log: the epoch means are appended to losses.csv in the run folder
        with open(os.path.join(run_dir, "losses.csv"), "a") as f:
            if epoch == 0:
                f.write("epoch,d_loss,g_loss,D_x,D_G_z\n")
            f.write(f"{epoch+1},{sum_d/n_batches:.6f},{sum_g/n_batches:.6f},"
                    f"{sum_dx/n_batches:.6f},{sum_dgz/n_batches:.6f}\n")
        # End: Loss log

        # Save checkpoint once per epoch
        ckpt_path = os.path.join(run_dir, f"epoch_{epoch+1:03d}.pt")
        torch.save({
            "epoch": epoch + 1,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "optimizer_g": optimizer_g.state_dict(),
            "optimizer_d": optimizer_d.state_dict(),
            "d_loss": sum_d / n_batches,
            "g_loss": sum_g / n_batches,
            "latent_dim": latent_dim,
        }, ckpt_path)

        # Generate and visualize after each epoch
        generator.eval()
        with torch.no_grad():
            noise = torch.randn(9, latent_dim, device=device)
            generated_images = generator(noise)
            grid_plot(generated_images, epoch+1, name='Generated Images', n=3, scale=True)
        generator.train()

    batch_bar.close()
    epoch_bar.close()
    return run_dir


# ### GAN, run 0: original course models
# 
# The `Generator` and `Discriminator` exactly as provided in the course notebook, retrained on the flowers dataset as a starting point. The generator is the `ConvDecoder` (one linear layer, then 3x3 transposed convolutions at a constant 128 channels, tanh output). The discriminator uses 3x3 convolutions at a constant 128 channels, without BatchNorm.
# 
# **Result (20 Nov run, outputs not saved):** by epoch 64 the generator had fully collapsed. All 9 samples were identical, saturated red/blue/magenta stripes. The discriminator overpowered the generator, and the 3x3/stride-2 transposed convolutions caused the striping.

# In[ ]:


class DiscriminatorOriginal(nn.Module):
    """
    Discriminator CNN in PyTorch for 64x64 RGB images (original course version)
    """
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class GeneratorOriginal(nn.Module):
    """
    Generator deconvolutional network with Tanh output activation in [-1, 1] (original course version)
    """
    def __init__(self, latent_dim=256, out_channels=3, filters=128):
        super().__init__()
        self.decoder = ConvDecoder(latent_dim=latent_dim, out_channels=out_channels, filters=filters, activation_out='tanh')

    def forward(self, z):
        return self.decoder(z)


# In[ ]:


## Run 0 (20 Nov): original course models, settings as in the course notebook (latent_dim=256)
# RESULT: discriminator far too strong -> full mode collapse by epoch 64
#         (all samples identical, saturated striped red/blue/magenta images).
# The original 20 Nov outputs were not saved; rerun this cell to reproduce.
latent_dim_orig = 256
generator_orig = GeneratorOriginal(latent_dim=latent_dim_orig, out_channels=3, filters=128).to(device)
discriminator_orig = DiscriminatorOriginal(in_channels=3, filters=128).to(device)

dataset_scaled = load_real_samples(scale=True)
train_gan(generator_orig, discriminator_orig, dataset_scaled, latent_dim=latent_dim_orig,
          n_epochs=20, batch_size=64, run_name="original_course_models")


# ### GAN, run 1: balancing the networks
# 
# First fix for the collapse in run 0. The generator is replaced by the DCGAN-style `Generator` (4x4 transposed convolutions and BatchNorm), and the discriminator gets BatchNorm on every layer (`DiscriminatorV1`). Settings: generator `filters=64`, `latent_dim=256`.
# 
# **Result (20 Nov run, outputs not saved):** no collapse. Colour blobs at epoch 31, petals and yellow flower centres at epoch 49. At epoch 51 horizontal streaks appeared while the discriminator briefly overpowered the generator, and the samples recovered by epoch 55.

# In[ ]:


class DiscriminatorV1(nn.Module):
    """
    Run 1 discriminator (20 Nov): 3x3 kernels, constant width of `filters` channels,
    BatchNorm after EVERY conv (including the first, which DCGAN advises against).
    Replaced in run 2 (first-layer BatchNorm removed).
    """
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# In[ ]:


## Run 1 (20 Nov): DCGAN generator (filters=64, latent_dim=256) vs DiscriminatorV1
# RESULT: collapse fixed. Epoch 31: colour blobs. Epoch 49: petals and flower centres.
#         Epoch 51: horizontal streaks (discriminator briefly too strong).
#         Epoch 55: recovered without intervention.
# The original 20 Nov outputs were not saved; rerun this cell to reproduce.
latent_dim_v1 = 256
generator_v1 = Generator(latent_dim=latent_dim_v1, out_channels=3, filters=64).to(device)
discriminator_v1 = DiscriminatorV1(in_channels=3, filters=128).to(device)

dataset_scaled = load_real_samples(scale=True)
train_gan(generator_v1, discriminator_v1, dataset_scaled, latent_dim=latent_dim_v1,
          n_epochs=60, batch_size=64, run_name="run1_balanced")


# ### GAN, run 2: latent_dim 512, same filters in both networks
# 
# Changes from run 1: `latent_dim` 256 -> 512, both networks use `filters=128`, and BatchNorm is removed from the discriminator's first layer (`DiscriminatorBaseline`, following DCGAN).
# 
# **Result:** samples stayed blurry and patchy over 20 epochs. With equal `filters` the networks are not equally large: the generator's channels grow to 8x `filters` (about 19M parameters) while the discriminator stays at `filters` throughout (about 0.45M), so the discriminator was now too weak.
# 
# *The outputs below come from the original 20-epoch run. That run used an earlier version of `train_gan` without per-epoch loss logging, so only the sample grids are shown.*

# In[ ]:


class DiscriminatorBaseline(nn.Module):
    """
    Run 2 discriminator (22 Nov): same as DiscriminatorV1 but without BatchNorm on the
    first layer. 3x3 kernels, constant width of `filters` channels (~0.45M parameters at
    filters=128), far smaller than the generator -> too weak. Replaced in run 3.
    """
    def __init__(self, in_channels=3, filters=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, filters, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(filters, filters, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(filters),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(filters * 4 * 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


# In[ ]:


# Parameter counts for every GAN configuration (shows how the balance changed per run)
count = lambda m: sum(p.numel() for p in m.parameters())
print("Run 0  GeneratorOriginal  (f=128, z=256):", f"{count(GeneratorOriginal(latent_dim=256, filters=128)):>12,}")
print("       DiscriminatorOriginal (f=128):    ", f"{count(DiscriminatorOriginal(filters=128)):>12,}")
print("Run 1  Generator          (f=64,  z=256):", f"{count(Generator(latent_dim=256, filters=64)):>12,}")
print("       DiscriminatorV1       (f=128):    ", f"{count(DiscriminatorV1(filters=128)):>12,}")
print("Run 2  Generator          (f=128, z=512):", f"{count(Generator(latent_dim=512, filters=128)):>12,}")
print("       DiscriminatorBaseline (f=128):    ", f"{count(DiscriminatorBaseline(filters=128)):>12,}")
print("Run 3  Generator          (f=128, z=512):", f"{count(Generator(latent_dim=512, filters=128)):>12,}")
print("       Discriminator, DCGAN  (f=128):    ", f"{count(Discriminator(filters=128)):>12,}")


# In[ ]:


## Run 2 (22 Nov): latent_dim=512, filters=128 in both networks, DiscriminatorBaseline
# RESULT: blurry, patchy samples with a faint repeating grid; little improvement
#         between epochs 15 and 20. Discriminator too weak (~0.45M vs ~19M parameters).
latent_dim = 512
generator_run2 = Generator(latent_dim=latent_dim, out_channels=3, filters=128).to(device)
discriminator_run2 = DiscriminatorBaseline(in_channels=3, filters=128).to(device)

dataset_scaled = load_real_samples(scale=True)
train_gan(generator_run2, discriminator_run2, dataset_scaled, latent_dim=latent_dim,
          n_epochs=20, batch_size=64, run_name="run2_equal_filters")


# ### GAN, run 3 (final): discriminator mirrors the generator
# 
# The discriminator in run 2 was too weak. `Discriminator` now mirrors the generator's channels (4x4 kernels, 128 -> 256 -> 512 -> 1024, BatchNorm), following DCGAN (Radford et al., 2016). `latent_dim=512`, `filters=128` in both networks, 100 epochs with one checkpoint per epoch.

# In[ ]:


## Run 3 (4 Dec, FINAL): latent_dim=512, both networks filters=128, mirrored channels
# RESULT: no collapse, steadily improving samples. Discriminator gradually gains the
#         upper hand from ~epoch 30 (D(x) ~0.92, D(G(z)) ~0.08) while samples keep
#         improving. Epoch 85 selected for the latent-space experiments (section 1.4).
## Build and train the GAN model (scaled to [-1, 1])
latent_dim = 512
generator = Generator(latent_dim=latent_dim, out_channels=3, filters=128).to(device)
discriminator = Discriminator(in_channels=3, filters=128).to(device)

dataset_scaled = load_real_samples(scale=True)
# Begin: Run 3 log: the run's losses.csv is copied next to this notebook for the training-dynamics plot
import shutil
run3_dir = train_gan(generator, discriminator, dataset_scaled, latent_dim=latent_dim, n_epochs=100, batch_size=64)
shutil.copy(os.path.join(run3_dir, "losses.csv"), "gan_run3_losses.csv")
# End: Run 3 log


# *Note: the samples generated by small GANs are more diverse when compared to VAEs, however some samples might look strange and do not resemble the data the model was trained on.*
# 

# ### Training dynamics (run 3)
# 
# Per-epoch mean losses and discriminator outputs. D(x) is the mean score on real images; D(G(z)) is the mean score on generated images, measured before the discriminator's update in each step. The values come from **gan_run3_losses.csv**, which the run 3 cell copies from its checkpoint folder.

# In[ ]:


# Training dynamics of run 3 (final).
# Begin: Run 3 log: the per-epoch means that the run 3 cell copied from its checkpoint folder
hist = pd.read_csv("gan_run3_losses.csv")
# End: Run 3 log

# Begin: Report figure: one report column wide (3.25 in) at 300 dpi, 7 to 8 pt fonts, legends above the panels so that they cover no curve, saved for the report
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.25, 1.7), dpi=300)
ax1.plot(hist.epoch, hist.d_loss, label="D loss", linewidth=0.8)
ax1.plot(hist.epoch, hist.g_loss, label="G loss", linewidth=0.8)
ax1.set_xlabel("Epoch", fontsize=8); ax1.set_ylabel("BCE loss", fontsize=8)

ax2.plot(hist.epoch, hist.D_x, label="D(x)", linewidth=0.8)
ax2.plot(hist.epoch, hist.D_G_z, label="D(G(z))", linewidth=0.8)
ax2.axhline(0.5, color="grey", ls="--", lw=0.8)
ax2.set_xlabel("Epoch", fontsize=8); ax2.set_ylabel("Mean D output", fontsize=8)
ax2.set_ylim(0, 1)
for ax in (ax1, ax2):
    ax.legend(fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False,
              handlelength=1.2, columnspacing=1.0, borderaxespad=0.2)
    ax.tick_params(labelsize=7.5); ax.grid(alpha=0.3)
plt.tight_layout(w_pad=0.8)
plt.savefig("Report/Figures/gan_training.png", dpi=300, bbox_inches="tight", pad_inches=0.03, facecolor="white")
plt.show()
# End: Report figure


# ---
# ## 1.4 Exploring the GAN latent space
# 
# Generator from the selected checkpoint (epoch 85 of run 3).
# 1. Random samples: z ~ N(0, I) fed to the generator.
# 2. Linear interpolation: for random pairs z1, z2 ~ N(0, I), generate z(a) = (1 - a) z1 + a z2 for a in [0, 1].

# In[ ]:


from torchvision.utils import make_grid

#  Load the chosen generator (epoch 85 of run 3, the final model) ---
# Begin: Final checkpoint: epoch 85 of the 4 Dec 2026 run 3
CKPT_PATH = r"checkpoints\run_2026-12-04_09-48-47\epoch_085.pt"
# End: Final checkpoint
ckpt = torch.load(CKPT_PATH, map_location=device)
gan_latent_dim = ckpt["latent_dim"]
gan_generator = Generator(latent_dim=gan_latent_dim, out_channels=3, filters=128).to(device)
gan_generator.load_state_dict(ckpt["generator"])
gan_generator.eval()

def show_samples(generator, latent_dim, n=8, title='', seed=0, save_path=None):
    """Sample z ~ N(0, I) and generate novel images."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n * n, latent_dim, generator=g).to(device)
    with torch.no_grad():
        imgs = (generator(z).cpu() + 1) / 2
    # Begin: Report figure: 0.6 report column wide (1.95 in) at 300 dpi, white padding, title only when given, saved when save_path is given (argument added to the def line)
    grid = make_grid(imgs.clamp(0, 1), nrow=n, padding=2, pad_value=1.0)
    plt.figure(figsize=(1.95, 1.95), dpi=300).add_axes([0, 0, 1, 1])
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis('off')
    if title:
        plt.title(title, fontsize=8)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.01, facecolor='white')
    plt.show()
    # End: Report figure

def show_interpolation(generator, latent_dim, n_steps=10, n_pairs=4, title='', seed=0, save_path=None):
    """For each pair (z1, z2) ~ N(0, I), generate z(a) = (1 - a) z1 + a z2 for a in [0, 1]."""
    g = torch.Generator().manual_seed(seed)
    z1 = torch.randn(n_pairs, latent_dim, generator=g)
    z2 = torch.randn(n_pairs, latent_dim, generator=g)
    alphas = torch.linspace(0, 1, n_steps)
    z = torch.stack([(1 - a) * z1 + a * z2 for a in alphas], dim=1)
    with torch.no_grad():
        imgs = (generator(z.reshape(-1, latent_dim).to(device)).cpu() + 1) / 2
    # Begin: Report figure: one report column wide (3.25 in) at 300 dpi, white padding, 8 pt alpha labels, title only when given, saved when save_path is given (argument added to the def line)
    grid = make_grid(imgs.clamp(0, 1), nrow=n_steps, padding=2, pad_value=1.0)
    plt.figure(figsize=(3.25, 3.25 * grid.shape[1] / grid.shape[2]), dpi=300).add_axes([0, 0, 1, 1])
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.xticks([(i + 0.5) * grid.shape[2] / n_steps for i in range(n_steps)],
               [f"{a:.2f}" for a in alphas], fontsize=8)
    plt.yticks([]); plt.xlabel(r'$\alpha$', fontsize=9, labelpad=1)
    plt.tick_params(axis='x', length=0, pad=2)
    for spine in plt.gca().spines.values():
        spine.set_visible(False)
    if title:
        plt.title(title, fontsize=8)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.01, facecolor='white')
    plt.show()
    # End: Report figure

# Begin: Report figures: no titles inside the images (the report captions name them), saved to Report/Figures
show_samples(gan_generator, gan_latent_dim, save_path='Report/Figures/gan_samples.png')
show_interpolation(gan_generator, gan_latent_dim, save_path='Report/Figures/gan_interpolation.png')
# End: Report figures

