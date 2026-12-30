# Introduction to Deep Learning - Image Networks

Generative Models and Sequence Modelling with PyTorch, Leiden University, 2026. Group 40.

## Project structure

| Path | What it is |
|---|---|
| **Image_Networks_GenerativeModels.ipynb** | Task 1 notebook: CAE, VAE and GAN on Oxford 102 Flowers, sampling and latent interpolation |
| **Image_Networks_GenerativeModels.py** | export of the Task 1 notebook (deliverable) |
| **Image_Networks_RNNs.ipynb** | Task 2 notebook: data pipeline, train/test splits, image-to-text, text-to-image, stacked encoder |
| **Image_Networks_RNNs.py** | export of the Task 2 notebook (deliverable) |
| **Image_Networks_GenerativeModels_Shell.ipynb**, **Image_Networks_RNNs_Shell.ipynb** | the same two notebooks without outputs (small files to read the code) |
| **Image_Networks_GenerativeModels_old.ipynb**, **Image_Networks_RNNs_old.ipynb** | the notebooks before the branches were merged, kept for reference |
| **assignment_desc_files/** | task description, grading notes and the course's starter notebooks |
| **gan_run3_losses.csv** | per-epoch losses and discriminator outputs of the final GAN (run 3), written by its training cell and plotted by the Task 1 notebook |
| **gan_epoch085_samples.png** | samples of the final GAN at epoch 85 |
| **weights_saved/ttirnn.pt** | trained text-to-image model, loaded by the Task 2 notebook for the accuracy check |
| **history_saved/ttirnn.csv**, **history_saved/ttirnn_test.csv** | training history and test scores of that model |
| **results/** | CAE and VAE figures and the beta-sweep table of the 4 Dec 2026 run, written by the Task 1 notebook |
| **requirements.txt** | Python packages |
| **LICENSE**, **.gitignore**, **.gitattributes** | repository files |

Not tracked (see **.gitignore**): **data/** (datasets, downloaded by the notebooks) and **checkpoints/** (GAN checkpoints, one folder per run).

## Tasks

- **Task 1, generative models:** CAE (Convolutional Autoencoder), VAE (Variational Autoencoder) and GAN (Generative Adversarial Network) retrained on our own image set at 64x64x3, then sampling and interpolation in the latent space
- **Task 2, sequence modelling:** encoder-decoder LSTMs (Long Short-Term Memory) that learn two-digit addition and subtraction, with text and MNIST image sequences as input and output

## Naming conventions

- The notebooks are named **Image_Networks_** plus the topic of the course's starter notebook (**GenerativeModels**, **RNNs**); each **.py** file has the name of its notebook.
- GAN checkpoints: **checkpoints/RUN/epoch_NNN.pt**, one file per epoch, where RUN is the run name and NNN the epoch. Runs 0 to 2 have fixed run names (**original_course_models**, **run1_balanced**, **run2_equal_filters**), run 3 gets **run_YYYY-MM-DD_HH-MM-SS** (its start time); a second run with the same name gets **_1**, **_2**, ... appended. Every run folder also holds **losses.csv**, the per-epoch log of that run.
- Text-to-image model: **weights_saved/NAME.pt**, with its history in **history_saved/NAME.csv** and its test scores in **history_saved/NAME_test.csv**.
- VAE figures and the beta-sweep table are written to **results/**.

## Requirements

Global Python 3 with the packages in **requirements.txt**; a CUDA GPU is used when there is one:

```bash
python -m pip install -r requirements.txt
```

## How to run

Start Jupyter in the repository root, so the relative paths (**data/**, **checkpoints/**, **weights_saved/**) resolve:

```bash
jupyter notebook
```

Open a notebook and run all cells. The first code cell clears the kernel namespace, so a run always starts clean.

- **Image_Networks_GenerativeModels.ipynb:** the first run downloads Oxford 102 Flowers with torchvision into **data/flowers-102/** and saves the 64x64 images as **data/flowers102_64x64.npy**. The GAN cells train runs 0 to 3 and save a checkpoint per epoch in **checkpoints/**. Every GAN run writes its per-epoch losses and discriminator outputs to **losses.csv** in its checkpoint folder; the run 3 cell copies that file to **gan_run3_losses.csv**, which the training-dynamics cell plots. The last cell loads one generator of run 3 from **CKPT_PATH** (epoch 85 in the report): set it to **checkpoints/run_YYYY-MM-DD_HH-MM-SS/epoch_NNN.pt** of the run 3 folder on your machine (checkpoints are not in the repository).
- **Image_Networks_RNNs.ipynb:** the first run downloads MNIST into **data/**. Training queries take their digit images from the MNIST training set and test queries from the MNIST test set. Every model is trained in the notebook, except that the accuracy check of the text-to-image model loads **weights_saved/ttirnn.pt**, which the training cell above it overwrites when it runs.

To export the notebooks to **.py** files for the submission:

```bash
jupyter nbconvert --to script Image_Networks_GenerativeModels.ipynb Image_Networks_RNNs.ipynb
```

## Deliverables

- report: **Report/Deep Learning Image Networks Group40.pdf**, at most 10 pages
- the two notebooks and their exported **.py** files
- every file uploaded on its own on Brightspace, no .zip or .rar
