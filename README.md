# Introduction to Deep Learning - Assignment 2

Generative Models and Sequence Modelling with PyTorch, Leiden University, 2026.

## Tasks

- **Task 1, generative models:** CAE (Convolutional Autoencoder), VAE (Variational Autoencoder) and GAN (Generative Adversarial Network) retrained on our own image set at 64x64x3, then sampling and interpolation in the latent space
- **Task 2, sequence modelling:** encoder-decoder LSTMs (Long Short-Term Memory) that learn two-digit addition and subtraction, with text and MNIST image sequences as input and output

## Repository layout

- **Image_Networks_GenerativeModels.ipynb**, **Image_Networks_RNNs.ipynb**: the two task notebooks
- **assignment_files/**: the assignment description
- **Report/ICML 2026/**: the report, LaTeX on the ICML 2026 template
- **data/**: datasets (not tracked)
- **checkpoints/**: trained models
- **plots/**: figures for the report

## Requirements

Global Python with the packages in **requirements.txt**:

```bash
python -m pip install -r requirements.txt
```

## How to run

Open a notebook and run all cells. The first code cell clears the kernel namespace, so a run always starts clean.

Each notebook is exported to a .py file for the submission:

```bash
jupyter nbconvert --to script Image_Networks_GenerativeModels.ipynb Image_Networks_RNNs.ipynb
```

## Deliverables

- report: **Report/ICML 2026/Deep Learning Assign2 Group40.pdf**, at most 10 pages
- the two notebooks and their exported **.py** files
- every file uploaded on its own on Brightspace, no .zip or .rar
