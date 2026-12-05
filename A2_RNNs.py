#!/usr/bin/env python
# coding: utf-8

# # Introduction to Deep Learning, Assignment 2, Task 2
# 
# # Introduction
# 
# The goal of this assignment is to learn how to use encoder-decoder recurrent neural networks (RNNs) in **PyTorch**. Specifically we will be dealing with a sequence-to-sequence problem and try to build recurrent models that can learn the principles behind simple arithmetic operations (**integer addition and subtraction**).
# 
# <img src="https://i.ibb.co/5Ky5pbk/Screenshot-2023-11-10-at-07-51-21.png" alt="Screenshot-2023-11-10-at-07-51-21" border="0" width="500">
# 
# When using the Lab Computers, download the Jupyter Notebook to one of the machines first.
# 
# If you want to use Google Colab, you should first copy this notebook and enable GPU runtime in 'Runtime -> Change runtime type -> Hardware acceleration -> GPU'.
# 

# ### Notation used in the pipeline analysis and in Tasks 2.1 and 2.4
# 
# - $N = 20{,}000$: number of queries; $V = 13$: size of the vocabulary (digits 0-9, **+**, **-** and the space).
# - $T_{in} = 5$, $T_{out} = 3$: length of a query and of an answer, in characters; $t$ and $\tau$ index their positions.
# - $q_t$: query character at position $t$; $k(q_t)$: its index in **unique_characters**; $x_t \in \{0,1\}^V$: its one-hot vector.
# - $H$: hidden size of the LSTM (Long Short-Term Memory) layers, 256 unless stated otherwise; $h_t$, $c_t$: hidden and cell state of the encoder; $s_\tau$: hidden state of the decoder.
# - $W$, $w_0$: weight matrix and bias of the output layer; $o_\tau$: logits; $p_\tau$: predicted probabilities; $B$: batch size.
# - $y_\tau$, $\hat{y}_\tau$: true and predicted answer character at position $\tau$; $\mathbb{1}[\cdot]$: 1 if the condition holds, otherwise 0.
# - $f$: share of all queries used for training; $n$: number of test queries.
# - $a$, $b$: first and second operand; $v$, $\hat{v}$: true and predicted answer value; $e = \hat{v} - v$: numeric error.
# - $L$: number of stacked LSTM layers in the encoder; $h^{(l)}_t$: hidden state of layer $l$; $d_{in}$: input size of an LSTM layer.
# - $u$, $\hat{u}$, $\bar{u}$: a probed number, its prediction by a linear probe and its mean; $R^2$: coefficient of determination.

# # Function definitions for creating the datasets
# 
# First we need to create our datasets that are going to be used for training our models.
# 
# In order to create image queries of simple arithmetic operations such as '15+13' or '42-10' we need to create images of '+' and '-' signs using the ***opencv*** library. We will use these operand signs together with the MNIST dataset to represent the digits.
# 

# In[1]:


get_ipython().run_line_magic('reset', '-f')


# In[2]:


import random
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
import copy
import csv
from torch.utils.data import random_split
from tqdm.auto import trange
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# In[3]:


# Create plus/minus operand signs
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality matches the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)      # Randomized y coordinates

    for i in range(number_of_images): # Generate line coordinates
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '*':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '/':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)

    return blank_images


# In[4]:


def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    Returns a string of len()=max_len, containing the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)

def create_data(highest_integer, num_addends=2, operands=['+', '-']):
    """
    Creates the following data for all pairs of integers up to [1:highest integer][+/-][1:highest_integer]:

    @return:
    X_text: '51+21' -> text query of an arithmetic operation (5)
    X_img : Stack of MNIST images corresponding to the query (5 x 28 x 28) -> sequence of 5 images of size 28x28
    y_text: '72 ' -> answer of the arithmetic text query
    y_img : Stack of MNIST images corresponding to the answer (3 x 28 x 28) -> sequence of 3 images of size 28x28
    """
    num_indices = [np.where(MNIST_labels == i)[0] for i in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text = []
    X_img = []
    y_text = []
    y_img = []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # Create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.


# # Creating our data
# 
# The dataset consists of 20000 samples (additions and subtractions between all 2-digit integers) and they have two kinds of inputs and label modalities:
# 
#   **X_text**: strings containing queries of length 5: ['  1+1  ', '11-18', ...]
# 
#   **X_image**: a stack of images representing a single query, dimensions: [5, 28, 28]
# 
#   **y_text**: strings containing answers of length 3: ['  2', '156']
# 
#   **y_image**: a stack of images that represents the answer to a query, dimensions: [3, 28, 28]
# 

# In[5]:


# Ali begin: GPU determinism: cuDNN uses only deterministic algorithms, so a rerun on the same machine and library versions repeats the results
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# Ali end: GPU determinism
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)


# In[6]:


# Illustrate the generated query/answer pairs

unique_characters = '0123456789+- '       # All unique characters used in the queries (13 in total: digits 0-9, operands +, -, and space ' ')
highest_integer = 99                      # Highest value of integers contained in the queries

max_int_length = len(str(highest_integer))# Maximum number of characters in an integer
max_query_length = max_int_length * 2 + 1 # Maximum length of the query string (e.g. '22+10')
max_answer_length = 3                     # Maximum length of the answer string (e.g. '-98')

# Load MNIST dataset via torchvision
mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
MNIST_data = mnist_train.data.numpy()
MNIST_labels = mnist_train.targets.numpy()

# Create the data
X_text, X_img, y_text, y_img = create_data(highest_integer)
print("Data shapes:")
print(f"X_text: {X_text.shape}, X_img: {X_img.shape}, y_text: {y_text.shape}, y_img: {y_img.shape}")

## Display sample query/answer pairs
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1, 2, i + 1)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(3):
    display_sample(np.random.randint(0, len(X_text)))


# ## Test images from the MNIST test set
# 
# **create_data** takes every digit image from the 60,000 MNIST training images, so a test query could show an image that a training query also shows. The next cell draws the images of the test queries again, from the 10,000 MNIST test images, for the same 20% test split (**random_state=42**) that every model uses.
# 
# The training queries keep their images, and the random state is restored afterwards, so the later cells draw the same random numbers as before.

# In[7]:


# Ali begin: Test-split images: the test queries get digit images drawn from the MNIST test set instead of the training set
np_state = np.random.get_state()   # restored below, so the later cells draw the same random numbers
mnist_test = torchvision.datasets.MNIST(root='./data', train=False, download=True)
MNIST_data, MNIST_labels = mnist_test.data.numpy(), mnist_test.targets.numpy()
X_text_ts, X_img_ts, y_text_ts, y_img_ts = create_data(highest_integer)
assert (X_text_ts == X_text).all() and (y_text_ts == y_text).all()   # same queries, only other images
_, test_idx_img = train_test_split(np.arange(len(X_text)), test_size=0.2, random_state=42)   # the test split of every model
X_img[test_idx_img], y_img[test_idx_img] = X_img_ts[test_idx_img], y_img_ts[test_idx_img]
del X_text_ts, X_img_ts, y_text_ts, y_img_ts
MNIST_data, MNIST_labels = mnist_train.data.numpy(), mnist_train.targets.numpy()
np.random.set_state(np_state)
print(f"{len(test_idx_img)} test queries use MNIST test images")
# Ali end: Test-split images


# ## Helper functions
# 
# The functions below will help with input/output of the data (one-hot encoding and decoding).
# 

# In[8]:


# One-hot encoding/decoding the text queries/answers so that they can be processed using RNNs

def encode_labels(labels, max_len=3):
    n = len(labels)
    length = len(labels[0])
    char_map = dict(zip(unique_characters, range(len(unique_characters))))
    one_hot = np.zeros([n, length, len(unique_characters)], dtype=np.float32)
    for i, label in enumerate(labels):
        for j, char in enumerate(label):
            one_hot[i, j, char_map[char]] = 1.0
    return torch.tensor(one_hot, dtype=torch.float32)

def decode_labels(logits_or_onehot):
    if isinstance(logits_or_onehot, torch.Tensor):
        pred = torch.argmax(logits_or_onehot, dim=2).cpu().numpy()
    else:
        pred = np.argmax(logits_or_onehot, axis=2)
    predicted = [''.join([unique_characters[i] for i in seq]) for seq in pred]
    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

print(f"X_text_onehot shape: {X_text_onehot.shape}, y_text_onehot shape: {y_text_onehot.shape}")


# In[9]:


# Image-to-text data, split with the same indices as the text model
idx = np.arange(len(X_img))
train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=42)
fit_idx, val_idx = train_test_split(train_idx, test_size=0.2, random_state=42)

X_img_t = torch.tensor(X_img, dtype=torch.float32)       # (N, 5, 28, 28)
y_idx = torch.argmax(y_text_onehot, dim=2)               # (N, 3) class indices

Xi_fit, Xi_val, Xi_test = X_img_t[fit_idx], X_img_t[val_idx], X_img_t[test_idx]
yi_fit, yi_val, yi_test = y_idx[fit_idx], y_idx[val_idx], y_idx[test_idx]
print(Xi_fit.shape, Xi_val.shape, Xi_test.shape)
print(yi_fit.shape, yi_val.shape, yi_test.shape)

# the test split must match the text model's split exactly
_, X_test_text_check = train_test_split(X_text_onehot, test_size=0.2, random_state=42)
assert torch.equal(X_test_text_check, X_text_onehot[test_idx])


# ---
# ---
# 
# ## I. Text-to-Text RNN Model
# 
# The following code showcases how Recurrent Neural Networks (RNNs) are built using **PyTorch**. The architecture consists of:
# 
# 1. **Encoder LSTM:** Encodes the input sequence into a context vector (last hidden state).
# 2. **Decoder Context Repeat:** Repeats the context vector across the $T=3$ output time steps.
# 3. **Decoder LSTM:** Processes the repeated sequence into hidden states at each output time step.
# 4. **Linear Output Layer:** Projects the hidden state at each time step to class logits over the 13 unique characters.
# 
# <img src="https://i.ibb.co/NY7FFTc/Screenshot-2023-11-10-at-09-27-25.png" alt="Screenshot-2023-11-10-at-09-27-25" border="0" width="500">
# 

# In[10]:


class Text2TextRNN(nn.Module):
    """
    Sequence-to-sequence RNN model for arithmetic queries in PyTorch
    """
    def __init__(self, vocab_size=len(unique_characters), hidden_size=256, max_target_len=max_answer_length):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.max_target_len = max_target_len

        # Encoder: reads query sequence of length 5
        self.encoder = nn.LSTM(input_size=vocab_size, hidden_size=hidden_size, batch_first=True)

        # Decoder: receives context vector repeated for 3 output steps
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)

        # Output projection to character vocabulary logits
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (Batch, seq_len=5, vocab_size=13)
        _, (h_n, _) = self.encoder(x) # h_n: (1, Batch, hidden_size)

        # Format context vector as (Batch, 1, hidden_size) and repeat 3 times
        context = h_n.permute(1, 0, 2)
        decoder_input = context.repeat(1, self.max_target_len, 1) # (Batch, 3, hidden_size)

        # Decode
        decoder_out, _ = self.decoder(decoder_input) # (Batch, 3, hidden_size)
        logits = self.fc(decoder_out)                # (Batch, 3, vocab_size)
        return logits


# ### Pipeline analysis
# 
# #### Introduction
# 
# **create_data** builds every query 'a+b' and 'a-b' with $a, b \in \{0, \dots, 99\}$, so $N = 100 \cdot 100 \cdot 2 = 20{,}000$. Queries are padded on the right with spaces to $T_{in} = 5$ characters ('3-17 ') and answers to $T_{out} = 3$ characters ('6  '). **encode_labels** turns every character into a one-hot vector and **decode_labels** goes back by taking the arg max at every position.

# #### One-hot encoding
# 
# For the query character $q_t$, the one-hot vector has a single 1, at the index of that character:
# 
# $$x_{t,j} = \mathbb{1}\big[\,j = k(q_t)\,\big], \qquad j = 0, \dots, V-1$$
# 
# A query becomes a $5 \times 13$ matrix, and a batch a tensor of shape $(B, 5, 13)$.

# #### Text2TextRNN
# 
# The encoder LSTM reads the five one-hot vectors, and only its last hidden state $h_5$ is kept, as the context. The decoder LSTM gets that same context at each of the three output positions, and a linear layer maps every decoder state to $V$ logits:
# 
# $$h_t, c_t = \mathrm{LSTM}_{enc}(x_t, h_{t-1}, c_{t-1}), \qquad t = 1, \dots, 5$$
# 
# $$s_\tau = \mathrm{LSTM}_{dec}(h_5, s_{\tau-1}), \qquad o_\tau = W s_\tau + w_0, \qquad p_\tau = \mathrm{softmax}(o_\tau), \qquad \tau = 1, 2, 3$$

# Training minimizes the cross-entropy of the true characters, averaged over the batch and the three positions:
# 
# $$\mathcal{L} = -\frac{1}{3B} \sum_{i=1}^{B} \sum_{\tau=1}^{3} \log p^{(i)}_\tau\big[y^{(i)}_\tau\big]$$

# #### -##-Example:-##-
# 
# '81+24' has the character indices $(8, 1, 10, 2, 4)$: a digit keeps its own value, **+** is 10, **-** is 11 and the space is 12. So $x_1$ has its 1 at index 8 and $x_3$ at index 10. The answer '105' gives the targets $y = (1, 0, 5)$. If the model gives $p_1[1] = 0.9$, $p_2[0] = 0.5$ and $p_3[5] = 0.8$, the loss of this query is $-(\ln 0.9 + \ln 0.5 + \ln 0.8)/3 = (0.105 + 0.693 + 0.223)/3 = 0.341$.

# #### Shapes and parameters
# 
# The cell below prints the one-hot rows of '81+24', a few facts about the generated data, and the shape of every tensor inside **Text2TextRNN** for a batch of $B = 4$ queries.

# In[11]:


# Ali begin: Pipeline analysis: one-hot rows of one query, facts about the data and the tensor shapes inside Text2TextRNN
from collections import Counter

def show_one_hot(query='81+24'):
    ### One row per character: the one-hot vector and the index of its 1
    rows = encode_labels([query])[0]
    print(f"One-hot rows of '{query}' (columns: {' '.join(unique_characters)}):")
    for char, row in zip(query, rows):
        print(f"  {char!r}: {''.join(str(int(v)) for v in row)}  -> index {int(row.argmax())}")
    print(f"decode_labels gives back '{decode_labels(rows[None])[0]}'")

def show_data_facts():
    ### Number of queries, lengths before padding, and the range and kinds of answers
    values = np.array([int(s) for s in y_text])
    print(f"\n{len(X_text)} queries, {len(set(X_text))} of them different")
    print("query lengths before padding:", dict(sorted(Counter(len(q.strip()) for q in X_text).items())))
    print("answer lengths before padding:", dict(sorted(Counter(len(s.strip()) for s in y_text).items())))
    print(f"answer values from {values.min()} to {values.max()}; negative: {(values < 0).sum()}, "
          f"one or two digits: {((values >= 0) & (values < 100)).sum()}, three digits: {(values >= 100).sum()}")

def show_text2text_shapes(batch_size=4):
    ### Shape after every step of Text2TextRNN.forward, and the parameters per part
    net = Text2TextRNN().to(device).eval()
    x = X_text_onehot[:batch_size].to(device)
    with torch.no_grad():
        enc_out, (h_n, c_n) = net.encoder(x)
        context = h_n.permute(1, 0, 2)
        dec_in = context.repeat(1, net.max_target_len, 1)
        dec_out, _ = net.decoder(dec_in)
        logits = net.fc(dec_out)
    print(f"\n{'tensor':<42}{'shape':>16}")
    for name, t in [('x: one-hot queries', x), ('encoder outputs h_1..h_5', enc_out),
                    ('h_n: last hidden state (layers, B, H)', h_n), ('c_n: last cell state', c_n),
                    ('context, batch first', context), ('decoder input: the context 3 times', dec_in),
                    ('decoder outputs s_1..s_3', dec_out), ('logits o_1..o_3', logits)]:
        print(f"{name:<42}{str(tuple(t.shape)):>16}")
    print(f"\n{'part':<12}{'parameters':>12}")
    for name, part in [('encoder', net.encoder), ('decoder', net.decoder), ('fc', net.fc), ('total', net)]:
        print(f"{name:<12}{sum(p.numel() for p in part.parameters()):>12,}")

show_one_hot()
show_data_facts()
show_text2text_shapes()
# Ali end: Pipeline analysis


# #### Observations
# 
# - All 20,000 queries are different, and most of them (16,200) use all five characters. Of the answers, 9,045 fill all three positions and 10,955 end in padding.
# - The answer is written from the left, so position 1 holds the hundreds digit ('105'), the tens digit ('85 '), the units digit ('6  ') or the minus sign ('-7 '), depending on the length of the answer. Before it can write a digit, the model has to settle how long the answer is.
# - The decoder never sees its own earlier outputs: all three characters are read from the same context $h_5$, so this single 256-dimensional vector has to hold the whole answer.
# - Most parameters sit in the decoder (526,336 of 807,181), whose input is the 256-dimensional context instead of a 13-dimensional one-hot vector.

# In[12]:


# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_text_onehot, y_text_onehot, test_size=0.2, random_state=42
)

# Convert one-hot target tensors to integer class indices for CrossEntropyLoss: (N, 3)
y_train_indices = torch.argmax(y_train, dim=2)
y_test_indices = torch.argmax(y_test, dim=2)

train_dataset = TensorDataset(X_train, y_train_indices)
test_dataset = TensorDataset(X_test, y_test_indices)

train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)

# Instantiate model, optimizer, and loss criterion
model = Text2TextRNN(vocab_size=len(unique_characters), hidden_size=256).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# Training loop
epochs = 10
for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)

        optimizer.zero_grad()
        logits = model(batch_x) # (Batch, 3, 13)
        # Flatten batch and sequence dimensions for cross entropy
        loss = criterion(logits.view(-1, len(unique_characters)), batch_y.view(-1))
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch_x)

    # Evaluate sequence accuracy on test set
    model.eval()
    correct_sequences = 0
    total_sequences = 0
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            logits = model(batch_x)
            preds = torch.argmax(logits, dim=2) # (Batch, 3)
            correct_sequences += (preds == batch_y).all(dim=1).sum().item()
            total_sequences += len(batch_x)

    seq_acc = correct_sequences / total_sequences
    print(f"Epoch {epoch+1}/{epochs} - Train Loss: {total_loss/len(train_dataset):.4f} - Test Seq Accuracy: {seq_acc*100:.2f}%")

# Inspect predictions on sample queries
model.eval()
with torch.no_grad():
    sample_inputs = X_test[:10].to(device)
    sample_logits = model(sample_inputs)
    decoded_inputs = decode_labels(sample_inputs)
    decoded_preds = decode_labels(sample_logits)
    decoded_trues = decode_labels(y_test[:10])

    print("\nSample Predictions:")
    for query, pred, true in zip(decoded_inputs, decoded_preds, decoded_trues):
        status = "✓" if pred == true else "✗"
        print(f"Query: '{query}' | Predicted: '{pred}' | True: '{true}' [{status}]")


# ### Task 2.1: Generalization vs. memorization
# 
# #### Introduction
# 
# We train **Text2TextRNN** on a share $f$ of all queries and test it on the other $1 - f$, which it never sees during training, for $f = 50\%$, $25\%$ and $10\%$. A model that only memorizes its training queries does well on them and badly on the test queries; a model that has picked up the rules of adding and subtracting does well on both.

# For $n$ test queries, the two accuracies count right characters and fully right answers:
# 
# $$\text{character accuracy} = \frac{1}{3n} \sum_{i=1}^{n} \sum_{\tau=1}^{3} \mathbb{1}\big[\hat{y}^{(i)}_\tau = y^{(i)}_\tau\big]$$
# 
# $$\text{sequence accuracy} = \frac{1}{n} \sum_{i=1}^{n} \prod_{\tau=1}^{3} \mathbb{1}\big[\hat{y}^{(i)}_\tau = y^{(i)}_\tau\big]$$

# #### -##-Example:-##-
# 
# Two test queries: '81+24' is answered '105' (3 of 3 characters right) and '50-57' is answered '-8 ' instead of '-7 ' (2 of 3 right). Character accuracy $= (3 + 2)/6 = 83.3\%$; sequence accuracy $= (1 + 0)/2 = 50\%$.

# #### Setup
# 
# - For every $f$ we use three seeds (0, 1, 2). A seed fixes the random split into training and test queries and the initial weights.
# - 20% of the training queries are kept apart for validation. After every epoch we compute the validation sequence accuracy and keep the weights of the epoch where it is highest (on a tie, the one with the lower validation loss); the test queries are only used at the end.
# - We do not pick the epoch with the lowest validation loss. With 10% of the queries, the validation loss starts to rise after 1,300 to 3,400 steps (epochs 52 to 135), because the model grows confident about its wrong answers, while the validation accuracy holds or still rises. In a first run with that rule, two of the three two-layer runs of Task 2.4 kept the weights of epochs 61 and 52, which answered only 30-35% of their own training queries. Each run below also prints the epoch that rule would have picked.
# - Adam with learning rate $10^{-3}$, batch size 64 and 10,000 gradient steps for every split (the setup of Task 2.2), so a smaller training set is seen for more epochs, not for fewer updates.
# - We also score the final model on its own training queries: a large gap between training and test accuracy is the sign of memorization.

# In[13]:


# Ali begin: Split experiment helpers: query splits, training for a fixed number of steps, loss and accuracies
import math
import time
import pandas as pd

SPLIT_TRAIN_FRACTIONS = [0.5, 0.25, 0.1]   # share f of all queries used for training
SPLIT_SEEDS = [0, 1, 2]                    # each seed gives another split and other initial weights
SPLIT_VAL_FRACTION = 0.2                   # part of the training queries kept for picking the best epoch
SPLIT_STEPS = 10_000                       # gradient steps per run, the same for every split
SPLIT_BATCH = 64
SPLIT_LR = 1e-3

split_targets = torch.argmax(y_text_onehot, dim=2)   # (N, 3) class index of every answer character

def make_query_split(train_fraction, seed):
    ### Indices of the fitting, validation and test queries
    train_part, test_part = train_test_split(np.arange(len(X_text)), train_size=train_fraction, random_state=seed)
    fit_part, val_part = train_test_split(train_part, test_size=SPLIT_VAL_FRACTION, random_state=seed)
    return fit_part, val_part, test_part

def seq2seq_scores(net, X, y, batch_size=2048):
    ### Mean cross-entropy per character, character accuracy, sequence accuracy and the predicted indices
    net.eval()
    loss_sum, preds = 0.0, []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            logits = net(X[i:i + batch_size].to(device))
            yb = y[i:i + batch_size].to(device)
            loss_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1), reduction='sum').item()
            preds.append(logits.argmax(dim=2).cpu())
    pred = torch.cat(preds)
    right = pred == y.cpu()
    return loss_sum / y.numel(), right.float().mean().item(), right.all(dim=1).float().mean().item(), pred

def train_seq2seq(net, X_fit, y_fit, X_val, y_val, seed, steps=SPLIT_STEPS, batch_size=SPLIT_BATCH, lr=SPLIT_LR):
    ### Adam for a fixed number of steps; ends with the weights of the epoch with the highest validation sequence accuracy
    opt = optim.Adam(net.parameters(), lr=lr)
    X_fit, y_fit = X_fit.to(device), y_fit.to(device)
    order = torch.Generator().manual_seed(seed)
    n_epochs = math.ceil(steps / math.ceil(len(X_fit) / batch_size))
    hist = {'step': [], 'train_loss': [], 'val_loss': [], 'val_char': [], 'val_seq': []}
    best_key, best_state, best_epoch, step = (-1.0, 0.0), None, 0, 0
    for epoch in range(1, n_epochs + 1):
        net.train()
        loss_sum, seen = torch.zeros((), device=device), 0
        for idx in torch.randperm(len(X_fit), generator=order).split(batch_size):
            if step == steps:
                break
            idx = idx.to(device)
            logits = net(X_fit[idx])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y_fit[idx].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)
            seen += len(idx)
            step += 1
        val_loss, val_char, val_seq, _ = seq2seq_scores(net, X_val, y_val)
        for key, value in zip(hist, [step, loss_sum.item() / seen, val_loss, val_char, val_seq]):
            hist[key].append(value)
        if (val_seq, -val_loss) > best_key:   ### ties: the lower validation loss wins
            best_key, best_state, best_epoch = (val_seq, -val_loss), copy.deepcopy(net.state_dict()), epoch
    net.load_state_dict(best_state)
    return net, hist, best_epoch

def run_split(make_net, train_fraction, seed):
    ### One run: split, train, then score on the fitting queries and on the test queries
    fit_idx_, val_idx_, test_idx_ = make_query_split(train_fraction, seed)
    torch.manual_seed(seed)
    net = make_net().to(device)
    net, hist, best_epoch = train_seq2seq(net, X_text_onehot[fit_idx_], split_targets[fit_idx_],
                                          X_text_onehot[val_idx_], split_targets[val_idx_], seed)
    _, fit_char, fit_seq, _ = seq2seq_scores(net, X_text_onehot[fit_idx_], split_targets[fit_idx_])
    test_loss, test_char, test_seq, test_pred = seq2seq_scores(net, X_text_onehot[test_idx_], split_targets[test_idx_])
    return dict(fraction=train_fraction, seed=seed, net=net, hist=hist, best_epoch=best_epoch,
                loss_epoch=int(np.argmin(hist['val_loss'])) + 1,
                fit_idx=fit_idx_, test_idx=test_idx_, test_pred=test_pred, fit_char=fit_char, fit_seq=fit_seq,
                test_loss=test_loss, test_char=test_char, test_seq=test_seq)

def run_all_splits(make_net, label):
    ### Every split with every seed; one printed line per run
    results = []
    for fraction in SPLIT_TRAIN_FRACTIONS:
        for seed in SPLIT_SEEDS:
            start = time.time()
            r = run_split(make_net, fraction, seed)
            results.append(r)
            print(f"{label} | train {fraction:.0%} | seed {seed} | best epoch {r['best_epoch']}/{len(r['hist']['step'])}"
                  f" (lowest val loss at {r['loss_epoch']})"
                  f" | train seq acc {r['fit_seq']:.1%} | test char acc {r['test_char']:.1%}"
                  f" | test seq acc {r['test_seq']:.1%} | {time.time() - start:.0f} s")
    return results

def summarize_runs(results, label):
    ### Mean and standard deviation over the seeds, one row per split
    rows = []
    for fraction in SPLIT_TRAIN_FRACTIONS:
        rs = [r for r in results if r['fraction'] == fraction]
        sizes = [len(part) for part in make_query_split(fraction, 0)]
        stat = lambda key: (f"{np.mean([r[key] for r in rs]) * 100:.1f} ± "
                            f"{np.std([r[key] for r in rs], ddof=1) * 100:.1f}")
        rows.append({'model': label, 'train/test': f"{fraction:.0%}/{1 - fraction:.0%}",
                     'fit / val / test queries': ' / '.join(str(s) for s in sizes),
                     'train seq acc (%)': stat('fit_seq'), 'test char acc (%)': stat('test_char'),
                     'test seq acc (%)': stat('test_seq')})
    return pd.DataFrame(rows)
# Ali end: Split experiment helpers


# #### Runs
# 
# Nine runs of the one-layer model: three splits, three seeds each.

# In[14]:


# Ali begin: Split runs: Text2TextRNN on the 50/50, 25/75 and 10/90 splits, three seeds each
split_results = run_all_splits(lambda: Text2TextRNN(), '1 layer')
# Ali end: Split runs


# #### Results
# 
# Mean ± standard deviation over the three seeds.

# In[15]:


# Ali begin: Split summary: accuracies per split
display(summarize_runs(split_results, '1 layer'))
# Ali end: Split summary


# The curves show the training loss, the validation loss and the validation sequence accuracy after every epoch, against the number of gradient steps (line: mean over the seeds, band: lowest to highest seed).

# In[16]:


# Ali begin: Split curves: training loss, validation loss and validation sequence accuracy per split
def plot_split_curves(result_sets, title):
    ### result_sets: {label: results}; one color per split, one line style per label
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = dict(zip(SPLIT_TRAIN_FRACTIONS, ['tab:blue', 'tab:orange', 'tab:green']))
    for (label, results), style in zip(result_sets.items(), ['-', '--', ':']):
        for fraction in SPLIT_TRAIN_FRACTIONS:
            rs = [r for r in results if r['fraction'] == fraction]
            steps = rs[0]['hist']['step']
            for ax, key in zip(axes, ['train_loss', 'val_loss', 'val_seq']):
                values = np.array([r['hist'][key] for r in rs])
                ax.plot(steps, values.mean(0), style, color=colors[fraction], label=f"{label}, train {fraction:.0%}")
                ax.fill_between(steps, values.min(0), values.max(0), color=colors[fraction], alpha=0.15)
    for ax, name in zip(axes, ['training loss (cross-entropy per character)', 'validation loss',
                               'validation sequence accuracy']):
        ax.set_title(name)
        ax.set_xlabel('gradient step')
    axes[0].set_yscale('log')
    axes[1].set_yscale('log')
    axes[2].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    plt.show()

plot_split_curves({'1 layer': split_results}, 'Text2TextRNN on three train/test splits')
# Ali end: Split curves


# #### Failure modes
# 
# Every test query gets three labels: its operator, the kind of answer (negative, one or two digits, three digits), and whether the units column needs a carry (addition: $a \bmod 10 + b \bmod 10 \ge 10$) or a borrow (subtraction: the units digit of the larger operand is smaller than that of the smaller operand). Every wrong answer also gets one error type, checked in this order:
# 
# 1. **malformed**: not a number padded on the right, e.g. '1 3' or '05 ';
# 2. **wrong sign**: a number, but with the wrong sign;
# 3. **off by 1**, **off by 2-9**, **off by 10 or more**: the right sign, and $|e| = |\hat{v} - v|$ in that range.

# #### -##-Example:-##-
# 
# '47+38' needs a carry ($7 + 8 = 15 \ge 10$), and its answer $v = 85$ has two digits; the prediction '84 ' is **off by 1** ($e = -1$), '75 ' is **off by 10 or more** ($e = -10$) and '8 5' is **malformed**. '32-15' needs a borrow ($2 < 5$); the prediction '-17' has the **wrong sign**.

# The first table gives the test sequence accuracy (%) per label, the second the share of all test queries (%) that end in each error type; its last row is the sequence error rate. Both pool the three seeds.

# In[17]:


# Ali begin: Failure-mode labels: operands, operator, answer kind, carry or borrow, and the error type of a wrong answer
import re

def parse_query(query):
    ### '81+24' -> (81, '+', 24)
    op = '+' if '+' in query else '-'
    a, b = (int(part) for part in query.strip().split(op))
    return a, op, b

query_parts = [parse_query(q) for q in X_text]
query_a = np.array([a for a, _, _ in query_parts])
query_b = np.array([b for _, _, b in query_parts])
query_plus = np.array([op == '+' for _, op, _ in query_parts])
query_value = np.where(query_plus, query_a + query_b, query_a - query_b)
query_carry = np.where(query_plus, query_a % 10 + query_b % 10 >= 10,
                       np.maximum(query_a, query_b) % 10 < np.minimum(query_a, query_b) % 10)
query_kind = np.where(query_value < 0, 'negative', np.where(query_value >= 100, 'three digits', 'one or two digits'))
assert all(int(s) == v for s, v in zip(y_text, query_value)), 'parsed values differ from the generated answers'

ERROR_TYPES = ['malformed', 'wrong sign', 'off by 1', 'off by 2-9', 'off by 10 or more']
WELL_FORMED = re.compile(r'(-?[1-9][0-9]*|0) *')

def error_type(pred, value):
    ### Error type of a wrong answer string, checked in the order of ERROR_TYPES
    if not WELL_FORMED.fullmatch(pred):
        return 'malformed'
    guess = int(pred)
    if (guess < 0) != (value < 0):
        return 'wrong sign'
    gap = abs(guess - value)
    return 'off by 1' if gap == 1 else 'off by 2-9' if gap <= 9 else 'off by 10 or more'

def label_test_queries(result):
    ### One row per test query of one run: labels, prediction, right or wrong, error type
    idx = result['test_idx']
    preds = [''.join(unique_characters[k] for k in row) for row in result['test_pred'].tolist()]
    right = np.array([p == y_text[i] for p, i in zip(preds, idx)])
    return pd.DataFrame({
        'fraction': result['fraction'], 'seed': result['seed'], 'query': X_text[idx], 'true': y_text[idx],
        'pred': preds, 'right': right, 'value': query_value[idx], 'operator': np.where(query_plus[idx], '+', '-'),
        'answer kind': query_kind[idx], 'carry or borrow': np.where(query_carry[idx], 'yes', 'no'),
        'error type': [None if ok else error_type(p, query_value[i]) for p, i, ok in zip(preds, idx, right)]})

def split_columns(table):
    ### Columns named 'train 50%', ... in the order of SPLIT_TRAIN_FRACTIONS
    table = table[SPLIT_TRAIN_FRACTIONS]
    table.columns = [f'train {f:.0%}' for f in SPLIT_TRAIN_FRACTIONS]
    return table

def accuracy_by_group(labels):
    ### Test sequence accuracy (%) per label value and split, all seeds together
    parts = []
    for column in ['operator', 'answer kind', 'carry or borrow']:
        part = labels.groupby([column, 'fraction'])['right'].mean().unstack('fraction') * 100
        part.index = pd.MultiIndex.from_product([[column], part.index], names=['label', 'value'])
        parts.append(part)
    return split_columns(pd.concat(parts)).round(1)

def error_rates(labels):
    ### Share of all test queries (%) per error type and split; the last row is the sequence error rate
    wrong = labels[~labels['right']]
    table = (wrong.groupby(['error type', 'fraction']).size().unstack('fraction')
             .reindex(index=ERROR_TYPES, columns=SPLIT_TRAIN_FRACTIONS).fillna(0))
    table = table / labels.groupby('fraction').size() * 100
    table.loc['all errors'] = table.sum()
    return split_columns(table).round(2)

split_labels = pd.concat([label_test_queries(r) for r in split_results])
display(accuracy_by_group(split_labels))
display(error_rates(split_labels))
# Ali end: Failure-mode labels


# Left: the test sequence error against the true answer value $v$ (bins of 10, all seeds). The dotted lines mark $v = 0$, where the sign changes, and $v = 100$, where the answer gets a third digit. Right: the same errors split by error type.

# In[18]:


# Ali begin: Failure-mode plots: error rate against the answer value, and the error types per split
from itertools import zip_longest
from matplotlib.lines import Line2D

def plot_error_profile(label_sets):
    ### label_sets: {label: labels}; error rate per answer-value bin, and stacked error types per split
    fig, (ax_value, ax_types) = plt.subplots(1, 2, figsize=(6.75, 2.2), dpi=300, gridspec_kw={'width_ratios': [4, 3]})
    colors = dict(zip(SPLIT_TRAIN_FRACTIONS, ['tab:blue', 'tab:orange', 'tab:green']))
    styles = dict(zip(label_sets, ['-', '--', ':']))
    bins = np.arange(-100, 210, 10)
    for label, labels in label_sets.items():
        for fraction in SPLIT_TRAIN_FRACTIONS:
            part = labels[labels['fraction'] == fraction]
            which = np.digitize(part['value'], bins) - 1
            error = pd.Series(~part['right'].values).groupby(which).mean() * 100
            ax_value.plot(bins[error.index.values] + 5, error.values, styles[label], color=colors[fraction], linewidth=1)
    for edge in (0, 100):
        ax_value.axvline(edge, color='gray', linestyle=':', linewidth=0.8)
    ax_value.set_xlabel('true answer value v (bins of 10)', fontsize=8)
    ax_value.set_ylabel('test sequence error (%)', fontsize=7)
    ax_value.tick_params(labelsize=7)
    ### one legend entry per model (line style) and per training share (color), models in the first row
    model_keys = [Line2D([], [], color='black', linestyle=styles[label], linewidth=1, label=label) for label in label_sets]
    share_keys = [Line2D([], [], color=colors[fraction], linewidth=1, label=f'train {fraction:.0%}')
                  for fraction in SPLIT_TRAIN_FRACTIONS]
    keys = [key for pair in zip_longest(model_keys, share_keys) for key in pair if key is not None]
    ax_value.legend(handles=keys, fontsize=7, ncol=3, handlelength=2, columnspacing=1, frameon=False,
                    loc='upper center', bbox_to_anchor=(0.5, -0.29))

    bars = [(label, fraction) for label in label_sets for fraction in SPLIT_TRAIN_FRACTIONS]
    rates = {label: error_rates(labels) for label, labels in label_sets.items()}
    n = len(SPLIT_TRAIN_FRACTIONS)
    x = np.array([k * (n + 0.5) + j for k in range(len(label_sets)) for j in range(n)])   ### a gap between models
    bottom = np.zeros(len(bars))
    for kind, color in zip(ERROR_TYPES, plt.cm.tab10.colors[3:8]):
        heights = np.array([rates[label].loc[kind, f'train {fraction:.0%}'] for label, fraction in bars])
        ax_types.bar(x, heights, bottom=bottom, color=color, label=kind)
        bottom += heights
    ax_types.set_xticks(x, [f'{fraction * 100:.0f}' for _, fraction in bars], fontsize=7)
    ax_types.tick_params(axis='y', labelsize=7)
    ax_types.set_xlabel('training share (%)', fontsize=8)
    ax_types.set_ylim(0, bottom.max() * 1.15)
    ax_types.set_xlim(x.min() - 1.5, x.max() + 1.5)   ### room for the longest model name inside the frame
    for k, label in enumerate(label_sets):   ### model name centred above its group of bars
        ax_types.text(k * (n + 0.5) + (n - 1) / 2, bottom[k * n:(k + 1) * n].max() + bottom.max() * 0.02, label,
                      ha='center', va='bottom', fontsize=7)
    ax_types.set_ylabel('share of test queries (%)', fontsize=7)
    ax_types.legend(fontsize=7, ncol=3, handlelength=1, columnspacing=1, frameon=False,
                    loc='upper center', bbox_to_anchor=(0.5, -0.29))
    fig.tight_layout()
    plt.show()

plot_error_profile({'1 layer': split_labels})
# Ali end: Failure-mode plots


# The query grid of seed 0: every cell is one query $(a, b)$; gray: a training or validation query, white: a test query answered right, red: a test query answered wrong.

# In[19]:


# Ali begin: Query grid: training queries and right and wrong test answers over all (a, b) pairs
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

def plot_query_grid(runs, title):
    ### runs: {column title: result}; top row a+b, bottom row a-b
    cmap = ListedColormap(['#d0d0d0', '#ffffff', '#d62728'])
    fig, axes = plt.subplots(2, len(runs), figsize=(4.2 * len(runs), 8.6), squeeze=False)
    for col, (name, result) in enumerate(runs.items()):
        status = np.zeros(len(X_text), dtype=int)
        status[result['test_idx']] = np.where(label_test_queries(result)['right'], 1, 2)
        for row, plus in enumerate([True, False]):
            grid = np.zeros((100, 100), dtype=int)
            mask = query_plus == plus
            grid[query_a[mask], query_b[mask]] = status[mask]
            ax = axes[row, col]
            ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, origin='lower', interpolation='nearest')
            ax.set_title(f"{name}: a {'+' if plus else '-'} b", fontsize=10)
            ax.set_xlabel('b')
            ax.set_ylabel('a')
    fig.legend(handles=[Patch(facecolor='#d0d0d0', label='training or validation query'),
                        Patch(facecolor='#ffffff', edgecolor='black', label='test, right'),
                        Patch(facecolor='#d62728', label='test, wrong')], loc='lower center', ncol=3)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()

plot_query_grid({f'train {r["fraction"]:.0%}': r for r in split_results if r['seed'] == 0}, 'One-layer model, seed 0')
# Ali end: Query grid


# A few wrong answers of the 10% split (seed 0), at most two per error type:

# In[20]:


# Ali begin: Failure examples: at most two wrong answers per error type, train 10%, seed 0
example_labels = split_labels[(split_labels['fraction'] == 0.1) & (split_labels['seed'] == 0) & ~split_labels['right']]
display(example_labels.groupby('error type', sort=False).head(2)
        .sort_values('error type', key=lambda s: s.map(ERROR_TYPES.index))
        [['query', 'true', 'pred', 'error type', 'answer kind', 'carry or borrow']].reset_index(drop=True))
# Ali end: Failure examples


# #### Observations
# 
# - **Generalization falls with the share of training queries.** Test sequence accuracy is 96.5 ± 0.6% with 50% of the queries, 87.8 ± 1.6% with 25% and 27.8 ± 3.7% with 10%; character accuracy falls less (98.8%, 95.6%, 70.8%), because most wrong answers still have two right characters.
# - **With 10% the model memorizes.** Its training loss keeps falling to about $10^{-3}$, while the validation loss rises after 3,100 to 3,400 steps and the validation sequence accuracy stays near 27%. The kept weights answer all of their own training queries right but only 27.8% of the unseen ones. With 50% and 25% the gap between training and test accuracy is 3 and 12 points.
# - **Most errors are near misses.** Answers that are off by 1 are the largest group at every split (1.7, 7.4 and 37.6% of the test queries); malformed answers and wrong signs together stay below 1.3% even with 10%. The model learns the format and the sign early, and the exact digits last.
# - **Where the errors are.** The error peaks for answers between 0 and 9 (23.9% with 50% of the data, 50.4% with 25%, against 4.0% and 11.4% for answers between 20 and 89), where the sign and the length of the answer both depend on a small difference between $a$ and $b$; in the query grid this is the red diagonal $a \approx b$ of the subtractions. It also rises at the low end of the range, which few queries produce (18.8% with 50% and 58.4% with 25% for answers from -100 to -91), and with 25% at the high end too (23.7% for answers from 190 to 198). Subtraction is harder than addition (82.6% against 93.0% with 25%).
# - **Carries do not matter.** Queries with a carry or borrow are answered as well as those without (97.3% against 96.0% with 50%; 88.4% against 87.3% with 25%), so the model does not add column by column as a person would: the errors follow the value of the answer, not the digits of the operands.

# ---
# ---
# 
# ## II. Image-to-Text RNN Model
# 
# In this task, your model receives a sequence of MNIST images ($5 \times 28 \times 28$) representing the arithmetic query and predicts the result as a text string (length 3).
# 
# **Hints:**
# - Construct an encoder that processes each image in the sequence using a CNN feature extractor (or linear layer) followed by an `nn.LSTM`.
# - The decoder can follow the same architecture as the Text-to-Text model to produce character logits.
# 

# In[21]:


## Your code: Implement and evaluate the Image-to-Text RNN model
class I2TRNN(nn.Module):
    """Image-to-text: CNN on each of the 5 images -> LSTM encoder -> LSTM decoder -> characters."""
    def __init__(self, feat_dim=128, hidden_size=256, vocab_size=len(unique_characters),
                 max_target_len=max_answer_length):
        super().__init__()
        self.max_target_len = max_target_len
        # shared CNN: one 28x28 image -> feature vector
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 16 x 14 x 14
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32 x 7 x 7
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, feat_dim), nn.ReLU(),
        )
        self.encoder = nn.LSTM(feat_dim, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        # x: (B, 5, 28, 28)
        B, T = x.shape[0], x.shape[1]
        feats = self.cnn(x.reshape(B * T, 1, 28, 28)).reshape(B, T, -1)    # (B, 5, feat_dim)
        _, (h_n, _) = self.encoder(feats)                                  # (1, B, hidden)
        context = h_n.permute(1, 0, 2).repeat(1, self.max_target_len, 1)   # (B, 3, hidden)
        out, _ = self.decoder(context)
        return self.fc(out)                                                # (B, 3, 13)


# In[22]:


i2t_check = I2TRNN().to(device)
with torch.no_grad():
    print(i2t_check(Xi_fit[:4].to(device)).shape)      # expect (4, 3, 13)
print(sum(p.numel() for p in i2t_check.parameters()), "parameters")


# In[23]:


I2T_EPOCHS = 50
I2T_BATCH = 64
I2T_LR = 1e-3

def i2t_evaluate(model, X, y, batch_size=256):
    """Mean loss per character, character accuracy and sequence accuracy on (X, y)."""
    model.eval()
    loss_sum, char_ok, seq_ok = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in DataLoader(TensorDataset(X, y), batch_size=batch_size):
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss_sum += F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                        yb.reshape(-1), reduction='sum').item()
            pred = logits.argmax(dim=2)
            char_ok += (pred == yb).sum().item()
            seq_ok += (pred == yb).all(dim=1).sum().item()
    n_chars = len(X) * y.shape[1]
    return loss_sum / n_chars, char_ok / n_chars, seq_ok / len(X)

torch.manual_seed(0)
i2t_model = I2TRNN().to(device)
i2t_opt = optim.Adam(i2t_model.parameters(), lr=I2T_LR)
i2t_loader = DataLoader(TensorDataset(Xi_fit, yi_fit), batch_size=I2T_BATCH, shuffle=True)

i2t_hist = {"train_loss": [], "val_loss": [], "val_char": [], "val_seq": []}
best_val, best_epoch, best_state = float('inf'), 0, None

for epoch in range(I2T_EPOCHS):
    i2t_model.train()
    total = 0.0
    for xb, yb in i2t_loader:
        xb, yb = xb.to(device), yb.to(device)
        i2t_opt.zero_grad()
        logits = i2t_model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
        loss.backward()
        i2t_opt.step()
        total += loss.item() * len(xb)
    val_loss, val_char, val_seq = i2t_evaluate(i2t_model, Xi_val, yi_val)
    i2t_hist["train_loss"].append(total / len(Xi_fit))
    i2t_hist["val_loss"].append(val_loss)
    i2t_hist["val_char"].append(val_char)
    i2t_hist["val_seq"].append(val_seq)
    if val_loss < best_val:
        best_val, best_epoch = val_loss, epoch + 1
        best_state = copy.deepcopy(i2t_model.state_dict())
    print(f"Epoch {epoch+1}/{I2T_EPOCHS} - train loss {i2t_hist['train_loss'][-1]:.4f}"
          f" | val loss {val_loss:.4f}, char acc {val_char*100:.1f}%, seq acc {val_seq*100:.1f}%")

i2t_model.load_state_dict(best_state)
print(f"\nBest epoch: {best_epoch} (validation loss {best_val:.4f})")


# In[24]:


test_loss, test_char, test_seq = i2t_evaluate(i2t_model, Xi_test, yi_test)
print(f"Test: loss {test_loss:.4f} | char acc {test_char*100:.1f}% | seq acc {test_seq*100:.1f}%")

i2t_model.eval()
with torch.no_grad():
    i2t_pred = torch.cat([i2t_model(xb.to(device)).argmax(dim=2).cpu()
                          for (xb,) in DataLoader(TensorDataset(Xi_test), batch_size=256)])
pos_acc = (i2t_pred == yi_test).float().mean(dim=0)
print("Accuracy per answer position:", [f"{a*100:.1f}%" for a in pos_acc])


# In[25]:


Xt_fit, Xt_val, Xt_test = X_text_onehot[fit_idx], X_text_onehot[val_idx], X_text_onehot[test_idx]

def i2t_fit(model, Xtr, ytr, Xva, yva, epochs=I2T_EPOCHS, batch=I2T_BATCH, lr=I2T_LR):
    """Adam training; keeps the weights of the epoch with the lowest validation loss."""
    opt = optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch, shuffle=True)
    hist = {"train_loss": [], "val_loss": [], "val_char": [], "val_seq": []}
    best_val, best_epoch, best_state = float('inf'), 0, None
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), yb.reshape(-1))
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        vl, vc, vs = i2t_evaluate(model, Xva, yva)
        hist["train_loss"].append(total / len(Xtr))
        hist["val_loss"].append(vl)
        hist["val_char"].append(vc)
        hist["val_seq"].append(vs)
        if vl < best_val:
            best_val, best_epoch, best_state = vl, epoch + 1, copy.deepcopy(model.state_dict())
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - train loss {hist['train_loss'][-1]:.4f}"
                  f" | val loss {vl:.4f}, char acc {vc*100:.1f}%, seq acc {vs*100:.1f}%")
    model.load_state_dict(best_state)
    return model, hist, best_epoch


# In[26]:


torch.manual_seed(0)
t2t_model = Text2TextRNN().to(device)
t2t_model, t2t_hist, t2t_best = i2t_fit(t2t_model, Xt_fit, yi_fit, Xt_val, yi_val)
print(f"Best epoch: {t2t_best}")
print(sum(p.numel() for p in t2t_model.parameters()), "parameters")

t_loss, t_char, t_seq = i2t_evaluate(t2t_model, Xt_test, yi_test)
print(f"Text-to-text test: loss {t_loss:.4f} | char acc {t_char*100:.1f}% | seq acc {t_seq*100:.1f}%")


# In[27]:


def predict_all(model, X, batch_size=256):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(xb.to(device)).argmax(dim=2).cpu()
                          for (xb,) in DataLoader(TensorDataset(X), batch_size=batch_size)])

pred_img = predict_all(i2t_model, Xi_test)
pred_txt = predict_all(t2t_model, Xt_test)
ok_img = (pred_img == yi_test).all(dim=1).numpy()
ok_txt = (pred_txt == yi_test).all(dim=1).numpy()

queries = [str(X_text[i]) for i in test_idx]
answers = [str(y_text[i]) for i in test_idx]

def answer_type(a):
    if a[0] == '-':
        return 'negative'
    return 'three-digit' if a[2] != ' ' else 'one or two digits'

groups = {
    'operator +': np.array(['+' in q for q in queries]),
    'operator -': np.array(['-' in q for q in queries]),
}
for t in ['negative', 'one or two digits', 'three-digit']:
    groups[f'answer: {t}'] = np.array([answer_type(a) == t for a in answers])

print(f"{'group':<26}{'n':>6}{'text seq acc':>14}{'image seq acc':>15}")
for name, mask in groups.items():
    print(f"{name:<26}{mask.sum():>6}{ok_txt[mask].mean()*100:>13.1f}%{ok_img[mask].mean()*100:>14.1f}%")

def top_confusions(pred, k=8):
    errs = Counter()
    for t, p in zip(yi_test.reshape(-1).tolist(), pred.reshape(-1).tolist()):
        if t != p:
            errs[(unique_characters[t], unique_characters[p])] += 1
    return errs.most_common(k)

print("\nImage model, most frequent (true -> predicted) character errors:")
for (t, p), n in top_confusions(pred_img):
    print(f"  {t!r} -> {p!r}: {n}")
print("\nText model, most frequent (true -> predicted) character errors:")
for (t, p), n in top_confusions(pred_txt):
    print(f"  {t!r} -> {p!r}: {n}")


# ### Three seeds
# 
# Both models are trained again with seeds 1 and 2; the two runs above are seed 0. The cell prints the test accuracies per seed, the mean and standard deviation of the sequence accuracy over the three seeds, and the gap between the two models per seed.

# In[28]:


# Ali begin: Seed runs: both Task 2.2 models trained again with seeds 1 and 2, next to the seed 0 runs above
def seed_runs(seeds=(1, 2)):
    ### Test (char, seq) accuracies per model and seed; seed 0 comes from the runs above
    accs = {'image-to-text': [(test_char, test_seq)], 'text-to-text': [(t_char, t_seq)]}
    data = {'image-to-text': (I2TRNN, Xi_fit, Xi_val, Xi_test), 'text-to-text': (Text2TextRNN, Xt_fit, Xt_val, Xt_test)}
    for seed in seeds:
        for name, (make, X_fit, X_val, X_tst) in data.items():
            torch.manual_seed(seed)
            model, _, best = i2t_fit(make().to(device), X_fit, yi_fit, X_val, yi_val)
            _, char_acc, seq_acc = i2t_evaluate(model, X_tst, yi_test)
            accs[name].append((char_acc, seq_acc))
            print(f"{name} | seed {seed} | best epoch {best} | test char acc {char_acc:.1%} | test seq acc {seq_acc:.1%}")
    return accs

seed_accs = seed_runs()
for name, accs in seed_accs.items():
    seq = np.array([s for _, s in accs]) * 100
    print(f"{name}: test seq acc per seed {', '.join(f'{v:.1f}' for v in seq)} % | mean {seq.mean():.1f} %, std {seq.std(ddof=1):.1f} pp")
gap = [(t - i) * 100 for (_, i), (_, t) in zip(seed_accs['image-to-text'], seed_accs['text-to-text'])]
print('text-to-text minus image-to-text, test seq acc per seed:', ', '.join(f'{g:+.1f}' for g in gap), 'pp')
# Ali end: Seed runs


# ---
# ---
# 
# ## III. Text-to-Image RNN Model
# 
# In this task, your model receives a text query string ($5 \times 13$) as input and generates a sequence of 3 images ($3 \times 28 \times 28$) corresponding to the answer digits.
# 
# **Hints:**
# - Use a text LSTM encoder to produce a context vector.
# - The decoder can use `nn.LSTM` followed by deconvolutional layers (`nn.ConvTranspose2d`) to upscale feature maps into $28 \times 28$ images for each time step.
# 

# In[29]:


## Your code: Implement and evaluate the Text-to-Image RNN model
class TTIRNN(nn.Module):
    def __init__(self, encoder_input= 13,encoder_hidden_size=256, decoder_input= 64, decoder_hidden_size=512, dropout=0.1, encoder_batchfirst= True, decoder_batchfirst= True, linear_out = 64*7*7 ):
        super().__init__()
        self.encoder = nn.LSTM(encoder_input, encoder_hidden_size, batch_first=encoder_batchfirst)
        self.bridge1 = nn.Linear(encoder_hidden_size, decoder_hidden_size)
        self.bridge2 = nn.Linear(encoder_hidden_size, decoder_hidden_size)
        self.decoder = nn.LSTM(decoder_input, decoder_hidden_size, batch_first=decoder_batchfirst)

        self.attention = nn.Linear(encoder_hidden_size, decoder_hidden_size)
        self.combine = nn.Linear(decoder_hidden_size+encoder_hidden_size, decoder_hidden_size)
        self.dropout = nn.Dropout(dropout)

        self.translate = nn.Linear(decoder_hidden_size, linear_out)
        self.conv1 = nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1)
        self.conv2 = nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1)


    def forward(self, x):
        B = x.size(0)
        n_digits = 3
        ch = self.conv1.in_channels
        start = int((self.translate.out_features // ch) ** 0.5)

        enc_out, (h, c) = self.encoder(x)
        h0 = torch.tanh(self.bridge1(h))
        c0 = self.bridge2(c)

        dec_in = torch.zeros(B, n_digits, self.decoder.input_size, device=x.device)
        out, _ = self.decoder(dec_in, (h0, c0))

        keys = self.attention(enc_out)
        scores = torch.bmm(out, keys.transpose(1, 2))
        weights = torch.softmax(scores, dim=-1)
        self.last_attn = weights
        context = torch.bmm(weights, enc_out)
        out = torch.tanh(self.combine(torch.cat([out, context], dim=-1)))
        out = self.dropout(out)

        out = out.reshape(B * n_digits, -1)
        out = torch.relu(self.translate(out))
        out = out.view(-1, ch, start, start)

        out = torch.relu(self.conv1(out))
        img = torch.sigmoid(self.conv2(out))

        size = img.size(-1)
        return img.view(B, n_digits, size, size)


# In[30]:


model = TTIRNN().to(device)
x = torch.zeros(4, 5, 13).to(device)
print(model(x).shape)
print(model.last_attn.shape)


# In[31]:


def train_model(**kwargs):
    """Training for the text-to-image model.
    loss_fn : pixel loss between generated and real images (default BCELoss).
    err_fn  : per-sample error used for logging and picking the best model (lower is better).
    """
    #unpacking the arguments
    model          = kwargs["model"]
    train_dataset  = kwargs["train_dataset"]
    seed           = kwargs.get("seed", 528)
    epoches        = kwargs.get("epoches", 15)
    lr             = kwargs.get("lr", 0.001)
    optimizer_cls  = kwargs.get("optimizer_cls", torch.optim.Adam)
    optimizer_kwargs = kwargs.get("optimizer_kwargs", {})
    loss_FM        = kwargs.get("loss_fn", nn.BCELoss())
    err_fn         = kwargs.get("err_fn", lambda p, t: (p - t).abs().flatten(1).mean(1))
    val_ratio      = kwargs.get("val_ratio", 0.2)
    batch_size     = kwargs.get("batch_size", 64)
    save_path      = kwargs.get("save_path", "ttirnn.pt")
    dev            = kwargs.get("device", device)


    os.makedirs("weights_saved", exist_ok=True)
    os.makedirs("history_saved", exist_ok=True)
    csv_path = "history_saved/" + os.path.splitext(save_path)[0] + ".csv"
    save_path = "weights_saved/" + save_path

    history = {"train_loss": [], "train_err": [], "val_loss": [], "val_err": []}
    best_val = float("inf")


    model.to(dev)
    optimizer = optimizer_cls(model.parameters(), lr=lr, **optimizer_kwargs)

    n_val = int(len(train_dataset) * val_ratio)
    train_split, val_split = random_split(train_dataset, [len(train_dataset) - n_val, n_val],
                                          generator=torch.Generator().manual_seed(seed))
    train_loader = DataLoader(train_split, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_split, batch_size=batch_size, shuffle=False)

    train_bar = tqdm(total=len(train_loader), desc="train")
    val_bar   = tqdm(total=len(val_loader),   desc="val")

    for epoch in trange(epoches, desc="Training"):
        train_loss_total, train_err_total = 0.0, 0.0
        val_loss_total, val_err_total = 0.0, 0.0

        # training
        model.train()
        train_bar.reset()
        train_bar.set_description(f"epoch {epoch} train")
        for x, y in train_loader:
            x, y = x.to(dev).float(), y.to(dev).float()
            out = model(x)
            loss = loss_FM(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            err_v = err_fn(out.detach(), y).mean().item()
            train_loss_total += loss.item()
            train_err_total += err_v
            train_bar.set_postfix(loss=f"{loss.item():.4f}", err=f"{err_v:.4f}")
            train_bar.update(1)

        history["train_loss"].append(train_loss_total / len(train_loader))
        history["train_err"].append(train_err_total / len(train_loader))
        tqdm.write(f"epoch {epoch} train | loss {history['train_loss'][-1]:.4f} | "
                   f"err {history['train_err'][-1]:.4f}")

        # validation
        model.eval()
        with torch.no_grad():
            val_bar.reset()
            val_bar.set_description(f"epoch {epoch} val")
            for x, y in val_loader:
                x, y = x.to(dev).float(), y.to(dev).float()
                out = model(x)
                loss = loss_FM(out, y)
                err_v = err_fn(out, y).mean().item()
                val_loss_total += loss.item()
                val_err_total += err_v
                val_bar.set_postfix(loss=f"{loss.item():.4f}", err=f"{err_v:.4f}")
                val_bar.update(1)

        history["val_loss"].append(val_loss_total / len(val_loader))
        history["val_err"].append(val_err_total / len(val_loader))
        tqdm.write(f"epoch {epoch} val   | loss {history['val_loss'][-1]:.4f} | "
                   f"err {history['val_err'][-1]:.4f}")

        # save best model
        current = history["val_err"][-1]
        if current < best_val:
            best_val = current
            torch.save(model.state_dict(), save_path)
            tqdm.write(f"new best val err {best_val:.4f}, saved")

        # write history to csv
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["epoch"] + list(history.keys()))
            for e in range(len(history["train_loss"])):
                writer.writerow([e] + [history[k][e] for k in history])

    train_bar.close()
    val_bar.close()
    return history, best_val


# In[32]:


def evaluate_model(**kwargs):
    """Evaluate the text-to-image model on the test set.
    loss_fn : pixel loss between generated and real images (default BCELoss).
    err_fn  : per-sample error (default: mean absolute pixel difference)."""
    test_model   = kwargs["model"]
    test_dataset = kwargs["test_dataset"]
    load_path    = kwargs.get("load_path", "weights_saved/ttirnn.pt")
    batch_size   = kwargs.get("batch_size", 64)
    loss_FM      = kwargs.get("loss_fn", nn.BCELoss())
    err_fn       = kwargs.get("err_fn", lambda p, t: (p - t).abs().flatten(1).mean(1))
    dev          = kwargs.get("device", device)

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    test_model.load_state_dict(torch.load(load_path, map_location=dev))
    test_model.to(dev)
    test_model.eval()

    test_loss_total = 0.0
    test_err_total = 0.0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(dev).float(), y.to(dev).float()
            out = test_model(x)
            test_loss_total += loss_FM(out, y).item()
            test_err_total += err_fn(out, y).mean().item()

    result = {
        "loss": test_loss_total / len(test_loader),
        "err": test_err_total / len(test_loader),
    }
    print(f"test | loss {result['loss']:.4f} | err {result['err']:.4f}")

    # save the test result next to the training history: history_saved/<weights name>_test.csv
    os.makedirs("history_saved", exist_ok=True)
    name = os.path.splitext(os.path.basename(load_path))[0]
    with open(f"history_saved/{name}_test.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(result.keys())
        writer.writerow(result.values())
    return result


# In[33]:


X_train, X_test, y_train, y_test = train_test_split(
    X_text_onehot, torch.tensor(y_img, dtype=torch.float32),
    test_size=0.2, random_state=42
)

tti_train_data = TensorDataset(X_train, y_train)
tti_test_data  = TensorDataset(X_test, y_test)

history, best = train_model(model=TTIRNN(), train_dataset=tti_train_data, epoches=50)
result = evaluate_model(model=TTIRNN(), test_dataset=tti_test_data)


# # Accuracy of the Text-to-Image model
# 
# A CNN from Assignment 1 is trained to read single answer images (12 classes: digits 0-9, '-' and blank). It is then used to read the generated images, which gives a digit accuracy and a sequence accuracy (all 3 characters correct). The reader's accuracy on the real test images is the upper limit.

# In[34]:


# Same split as above (random_state=42), now also keeping the answer text for the accuracy check
X_train, X_test, y_train, y_test, yt_train, yt_test = train_test_split(
    X_text_onehot, torch.tensor(y_img, dtype=torch.float32), y_text,
    test_size=0.2, random_state=42
)


# ## Classifier classes from Assignment 1

# In[35]:


class NeuralNetwork(nn.Module):
    def __init__(self, x=0.0, y=0.0, input=28*28, first_hidden=512, second_hidden=512,
                 first_activation=nn.ReLU, second_activation=nn.ReLU, num_classes = 10, layers=None):
        super().__init__()
        self.input = input
        self.flatten = nn.Flatten()
        self.num_classes = num_classes
        if layers is not None:                       # option 2: pass nn.Sequential
            self.linear_stack = layers
        else:
            self.linear_stack = nn.Sequential(
                nn.Linear(input, first_hidden),
                first_activation(),
                nn.Dropout(x),
                nn.Linear(first_hidden, second_hidden),
                second_activation(),
                nn.Dropout(y),
                nn.Linear(second_hidden, num_classes),
            )
        self.check_shapes(self.linear_stack)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_stack(x)
        return logits

    def check_shapes(self, stack):
        """Push a dummy input through the stack; fail early if the sizes don't fit."""
        device = next(stack.parameters()).device
        try:
            with torch.no_grad():
                out = stack(torch.zeros(2, self.input, device=device))
        except RuntimeError as e:
            raise ValueError(f"The layer sizes don't fit together: {e}") from None
        if out.shape[1] !=  self.num_classes:
            raise ValueError(f"The last layer must output {self.num_classes} classes, it outputs {out.shape[1]}")


# In[36]:


class ConvoFeatures(nn.Module):
    def __init__(self, in_channel=3, out_channel=32, second_out_channel=64, kernel_size=3,
                 stride=1, padding=0, dilation=1, groups=1, padding_mode="zeros",
                 first_drop=0, second_drop=0, layers=None):
        super().__init__()
        if layers is not None:                       # option 2: pass nn.Sequential
            self.conv_stack = layers
        else:
            self.conv_stack = nn.Sequential(
                nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=kernel_size,
                          stride=stride, padding=padding, dilation=dilation, groups=groups,
                          padding_mode=padding_mode),
                nn.ReLU(),
                nn.Dropout2d(first_drop),
                nn.MaxPool2d(2),
                nn.Conv2d(in_channels=out_channel, out_channels=second_out_channel,
                          kernel_size=kernel_size, stride=stride, padding=padding,
                          dilation=dilation, groups=groups, padding_mode=padding_mode),
                nn.ReLU(),
                nn.Dropout2d(second_drop),
                nn.MaxPool2d(2),
            )

    def forward(self, x):
        feature_map = self.conv_stack(x)
        return feature_map


class CNN(nn.Module):
    def __init__(self, image_size=32, in_channel=3, conv_kwargs=None, conv_layers=None, **mlp_kwargs):
        super().__init__()
        self.image_size = image_size
        self.in_channel = in_channel
        self.features = ConvoFeatures(in_channel=in_channel, layers=conv_layers, **(conv_kwargs or {}))
        n_features = self.count_features(self.features.conv_stack)
        self.classifier = NeuralNetwork(input=n_features, **mlp_kwargs)

    def forward(self, x):
        return self.classifier(self.features(x))

    def count_features(self, stack):
        """Run a dummy image through the conv stack and return the flattened size."""
        device = next(stack.parameters()).device
        dummy = torch.zeros(2, self.in_channel, self.image_size, self.image_size, device=device)
        try:
            with torch.no_grad():
                return stack(dummy).flatten(1).shape[1]
        except RuntimeError as e:
            raise ValueError(f"The conv layers don't fit a {self.image_size}x{self.image_size} "
                             f"image with {self.in_channel} channels: {e}") from None


# ## Train the digit reader

# In[37]:


chars = "0123456789- "
char_idx = {ch: i for i, ch in enumerate(chars)}

imgs = y_train.reshape(-1, 1, 28, 28)
labels = torch.tensor([char_idx[ch] for s in yt_train for ch in s])
clf_loader = DataLoader(TensorDataset(imgs, labels), batch_size=128, shuffle=True)

clf = CNN(image_size=28, in_channel=1, num_classes=12, x=0.2, y=0.2).to(device)
opt = torch.optim.Adam(clf.parameters(), lr=1e-3)

for epoch in range(5):
    clf.train()
    for xb, yb in clf_loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = F.cross_entropy(clf(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {epoch} | loss {loss.item():.4f}")


# ## Digit and sequence accuracy

# In[38]:


def read_images(imgs):
    clf.eval()
    with torch.no_grad():
        idx = torch.cat([clf(imgs[i:i + 1024].reshape(-1, 1, 28, 28).to(device)).argmax(1).cpu()
                         for i in range(0, len(imgs), 1024)])
    preds = [chars[i] for i in idx]
    return ["".join(preds[i:i + 3]) for i in range(0, len(preds), 3)]

def accuracy(pred, true):
    digit = np.mean([p == t for ps, ts in zip(pred, true) for p, t in zip(ps, ts)])
    seq = np.mean([ps == ts for ps, ts in zip(pred, true)])
    return digit, seq

model = TTIRNN().to(device)
model.load_state_dict(torch.load("weights_saved/ttirnn.pt"))
model.eval()
with torch.no_grad():
    gen = torch.cat([model(X_test[i:i + 256].to(device)).cpu()
                     for i in range(0, len(X_test), 256)])

d, s = accuracy(read_images(y_test), yt_test)
print(f"reader on REAL images  | digit acc {d:.3f} | sequence acc {s:.3f}")
d, s = accuracy(read_images(gen), yt_test)
print(f"reader on GENERATED    | digit acc {d:.3f} | sequence acc {s:.3f}")


# ## Generated vs real examples

# In[39]:


# Generated (left) vs real (right) answer images, with what the reader sees
queries = decode_labels(X_test[:5])
gen_text = read_images(gen[:5])
# Ali begin: Report size: the five examples in one grid, two query pairs per row, one report column wide, 7 pt titles
fig, axes = plt.subplots(3, 5, figsize=(3.25, 1.45), dpi=300, gridspec_kw={'width_ratios': [1, 1, 0.15, 1, 1]})
for ax in axes.flat:
    ax.axis("off")
for i in range(5):
    row, pair = divmod(i, 2)   ### two query pairs per row, an empty narrow column between them
    ax_gen, ax_real = axes[row, 3 * pair], axes[row, 3 * pair + 1]
    ax_gen.set_title(f"generated: '{gen_text[i]}'", fontsize=7)
    ax_gen.imshow(np.hstack(gen[i].numpy()), cmap="gray")
    ax_real.set_title(f"real: '{yt_test[i]}'", fontsize=7)
    ax_real.imshow(np.hstack(y_test[i].numpy()), cmap="gray")
    print(f"Query {i + 1}: '{queries[i]}'")
plt.tight_layout(pad=0.2, w_pad=0.2, h_pad=0.2)
plt.show()
# Ali end: Report size


# ## Try your own query
# 
# Type a query like `12+34` or `7-58`; the model draws the answer, the reader reads it back and it is compared with the true answer. Press Enter on an empty line to stop.

# In[40]:


# The classifier is not right 100% of the time so some times it might miss classify, leading to a wrong verdict about the
# correctness of the answer generated

def generate_answer(query):
    """Draw the answer to one query, e.g. '12+34' or '7-58'."""
    q = query.replace(" ", "")
    if not re.fullmatch(r"\d{1,2}[+-]\d{1,2}", q):
        raise ValueError("Use two numbers of 0-99 with + or -, e.g. 12+34")
    q = q.ljust(max_query_length)

    model.eval()
    with torch.no_grad():
        img = model(encode_labels([q]).to(device)).cpu()

    read = read_images(img)[0]
    true = to_padded_chars(eval(q), max_len=max_answer_length, pad_right=True)
    ok = "1" if read == true else "0"

    plt.figure(figsize=(4, 2))
    plt.axis("off")
    plt.title(f"'{q.strip()}' → read '{read.strip()}' | true '{true.strip()}' {ok}")
    plt.imshow(np.hstack(img[0].numpy()), cmap="gray")
    plt.show()

def ask_query():
    """Keep asking for queries; press Enter on an empty line to stop."""
    while True:
        q = input("Query (e.g. 12+34, empty to stop): ").strip()
        if not q:
            break
        try:
            generate_answer(q)
        except ValueError as e:
            print(e)


# In[41]:


#ask_query()
# Ali begin: Fixed queries: draws the answer for a set list of queries, no typing needed
for q in ["3+4", "12+34", "58+67", "99+99", "50-50", "7-58", "10-99"]:
    generate_answer(q)
# Ali end: Fixed queries


# ---
# ---
# 
# ## IV. Multi-Layer Architectures (Task 2.4)
# 
# ### Introduction
# 
# We stack $L = 2$ LSTM layers in the encoder (**num_layers=2** in **nn.LSTM**). The second layer reads the hidden states of the first, and the decoder gets the last hidden state of the top layer as the context (cell states left out):
# 
# $$h^{(1)}_t = \mathrm{LSTM}^{(1)}\big(x_t, h^{(1)}_{t-1}\big), \qquad h^{(2)}_t = \mathrm{LSTM}^{(2)}\big(h^{(1)}_t, h^{(2)}_{t-1}\big), \qquad \text{context} = h^{(2)}_5$$
# 
# The decoder and the output layer stay as in **Text2TextRNN**, so a change in accuracy comes from the encoder alone.

# An LSTM layer with input size $d_{in}$ and hidden size $H$ has four gates, each with an input matrix, a recurrent matrix and (in PyTorch) two bias vectors:
# 
# $$\#\text{parameters} = 4\,\big(d_{in} H + H^2 + 2H\big)$$

# #### -##-Example:-##-
# 
# The first encoder layer reads one-hot vectors: $4(13 \cdot 256 + 256^2 + 2 \cdot 256) = 277{,}504$ parameters. The second layer reads the 256-dimensional states of the first: $4(256 \cdot 256 + 256^2 + 2 \cdot 256) = 526{,}336$ parameters. The model grows from 807,181 to 1,333,517 parameters. A one-layer model with $H = 330$ has $4(13 \cdot 330 + 330^2 + 2 \cdot 330) = 455{,}400$ parameters in the encoder, $4(330 \cdot 330 + 330^2 + 2 \cdot 330) = 873{,}840$ in the decoder and $330 \cdot 13 + 13 = 4{,}303$ in the output layer: 1,333,543 in total, 26 more than the two-layer model.

# ### Setup
# 
# The same splits, seeds and training as in Task 2.1. The two-layer model is built after the one-layer layers it inherits, so with the same seed its decoder and output layer start from the same weights as in the one-layer run, and each two-layer run can be compared with the one-layer run on exactly the same queries.
# 
# The second layer also adds 526,336 parameters. To tell the effect of depth from the effect of size, a third model keeps one layer but widens it to $H = 330$, which gives about as many parameters as the two-layer model.

# In[42]:


# Ali begin: Stacked encoder: Text2TextRNN with num_layers LSTM layers in the encoder; the decoder gets the top layer's last hidden state
class Text2TextRNNStacked(Text2TextRNN):
    def __init__(self, num_layers=2, **kwargs):
        super().__init__(**kwargs)
        ### Replaces the one-layer encoder after the parent has built all its layers
        self.encoder = nn.LSTM(input_size=self.vocab_size, hidden_size=self.hidden_size,
                               num_layers=num_layers, batch_first=True)

    def forward(self, x):
        _, (h_n, _) = self.encoder(x)                                     ### (L, B, H)
        context = h_n[-1].unsqueeze(1).repeat(1, self.max_target_len, 1)  ### top layer, repeated: (B, 3, H)
        decoder_out, _ = self.decoder(context)
        return self.fc(decoder_out)

stacked_check = Text2TextRNNStacked(num_layers=2)
print("output shape:", tuple(stacked_check(X_text_onehot[:4]).shape))
print(f"parameters: one layer {sum(p.numel() for p in Text2TextRNN().parameters()):,}, "
      f"two layers {sum(p.numel() for p in stacked_check.parameters()):,}, "
      f"one layer with H = 330 {sum(p.numel() for p in Text2TextRNN(hidden_size=330).parameters()):,}")
# Ali end: Stacked encoder


# In[43]:


# Ali begin: Stacked runs: the two-layer encoder on the same splits and seeds as in Task 2.1
stacked_results = run_all_splits(lambda: Text2TextRNNStacked(num_layers=2), '2 layers')
# Ali end: Stacked runs


# In[44]:


# Ali begin: Size control: one layer with H = 330, about as many parameters as the two-layer model, same splits and seeds
wide_results = run_all_splits(lambda: Text2TextRNN(hidden_size=330), '1 layer, H = 330')
# Ali end: Size control


# ### Results
# 
# Mean ± standard deviation over the three seeds, then the change in test sequence accuracy per seed against the one-layer model with $H = 256$ (in percentage points), and the curves of the three encoders.

# In[45]:


# Ali begin: Depth comparison: accuracies of the three encoders, the paired change per seed, and the curves
depth_sets = {'1 layer': split_results, '2 layers': stacked_results, '1 layer, H = 330': wide_results}
depth_table = pd.concat([summarize_runs(results, label) for label, results in depth_sets.items()])
depth_order = {f"{f:.0%}/{1 - f:.0%}": i for i, f in enumerate(SPLIT_TRAIN_FRACTIONS)}
display(depth_table.sort_values('train/test', key=lambda s: s.map(depth_order), kind='stable').reset_index(drop=True))
for label in ['2 layers', '1 layer, H = 330']:
    for fraction in SPLIT_TRAIN_FRACTIONS:
        pairs = [(one, other) for one, other in zip(split_results, depth_sets[label]) if one['fraction'] == fraction]
        assert all(one['seed'] == other['seed'] and other['fraction'] == fraction for one, other in pairs)
        print(f"{label} minus 1 layer, train {fraction:.0%}, test seq acc per seed: "
              + ', '.join(f"{(other['test_seq'] - one['test_seq']) * 100:+.1f}" for one, other in pairs) + ' pp')
plot_split_curves(depth_sets, 'One layer, H = 256 (solid), two layers (dashed) and one layer, H = 330 (dotted)')
# Ali end: Depth comparison


# ### Failure modes
# 
# The labels of Task 2.1 for the three encoders (all seeds): test sequence accuracy (%) per label, the share of test queries (%) per error type, the error profile, and the query grids of the 10% split.

# In[46]:


# Ali begin: Depth failure modes: accuracy per label and error types of the three encoders
depth_labels = {label: pd.concat([label_test_queries(r) for r in results]) for label, results in depth_sets.items()}
display(pd.concat({label: accuracy_by_group(labels) for label, labels in depth_labels.items()}, axis=1))
display(pd.concat({label: error_rates(labels) for label, labels in depth_labels.items()}, axis=1))
plot_error_profile(depth_labels)
plot_query_grid({f'{label}, train 10%': r for label, results in depth_sets.items()
                 for r in results if r['fraction'] == 0.1 and r['seed'] == 0}, 'Train 10%, seed 0')
# Ali end: Depth failure modes


# ### Representation probe
# 
# To see what the context vector stores, we fit a ridge regression (a linear map with a small L2 penalty) from the context $h^{(L)}_5$ of the fitting queries to a number $u$: the first operand $a$, the second operand $b$ or the answer $v$. Its score on the test queries,
# 
# $$R^2 = 1 - \frac{\sum_i (u_i - \hat{u}_i)^2}{\sum_i (u_i - \bar{u})^2},$$
# 
# is 1 when a linear map reads $u$ from the context exactly, and near 0 when it cannot read it at all. Untrained networks built with the same seeds are the reference: their context is a random function of the query.

# #### -##-Example:-##-
# 
# Three queries with $u = (10, 20, 30)$ and probe outputs $\hat{u} = (12, 20, 28)$: $\sum_i (u_i - \hat{u}_i)^2 = 4 + 0 + 4 = 8$ and $\sum_i (u_i - \bar{u})^2 = 100 + 0 + 100 = 200$, so $R^2 = 1 - 8/200 = 0.96$.

# In[47]:


# Ali begin: Representation probe: test R^2 of ridge regressions from the encoder context to a, b and the answer value
from sklearn.linear_model import Ridge

def context_vectors(net, X, batch_size=4096):
    ### Last hidden state of the top encoder layer, (N, H)
    net.eval()
    with torch.no_grad():
        return torch.cat([net.encoder(X[i:i + batch_size].to(device))[1][0][-1].cpu()
                          for i in range(0, len(X), batch_size)]).numpy()

def probe_scores(net, fit_idx_, test_idx_):
    ### R^2 on the test queries for each probed number
    h_fit, h_test = context_vectors(net, X_text_onehot[fit_idx_]), context_vectors(net, X_text_onehot[test_idx_])
    return {name: Ridge(alpha=1.0).fit(h_fit, u[fit_idx_]).score(h_test, u[test_idx_])
            for name, u in [('a', query_a), ('b', query_b), ('answer v', query_value)]}

probe_rows = []
for label, results, make_net in [('1 layer', split_results, lambda: Text2TextRNN()),
                                 ('2 layers', stacked_results, lambda: Text2TextRNNStacked(num_layers=2)),
                                 ('1 layer, H = 330', wide_results, lambda: Text2TextRNN(hidden_size=330))]:
    for r in results:
        torch.manual_seed(r['seed'])
        untrained = make_net().to(device)
        for state, net in [('untrained', untrained), ('trained', r['net'])]:
            probe_rows.append({'train': f"{r['fraction']:.0%}", 'encoder': label, 'weights': state,
                               **probe_scores(net, r['fit_idx'], r['test_idx'])})
probe_order = pd.MultiIndex.from_product([[f'{f:.0%}' for f in SPLIT_TRAIN_FRACTIONS], ['1 layer', '2 layers', '1 layer, H = 330'],
                                          ['untrained', 'trained']], names=['train', 'encoder', 'weights'])
probe_table = (pd.DataFrame(probe_rows).groupby(['train', 'encoder', 'weights'])[['a', 'b', 'answer v']]
               .mean().reindex(probe_order).round(3))
display(probe_table)
# Ali end: Representation probe


# ### Observations
# 
# - **With 50% and 25% of the queries, depth helps every seed.** The two-layer encoder raises the test sequence accuracy from 96.5 to 98.7% with 50% (+1.6 to +2.9 points per seed) and from 87.8 to 93.9% with 25% (+5.4 to +7.2 points), and it answers all of its training queries right.
# - **The gain comes from depth, not from the extra parameters.** The one-layer encoder with $H = 330$ has as many parameters (1,333,543 against 1,333,517) but reaches only 97.0% and 88.6%, at most 1.4 points per seed above the one-layer encoder with $H = 256$.
# - **Depth shrinks the failure modes of the one-layer model, and no new kind of error appears.** Off-by-1 answers fall from 1.65 to 0.84% (50%) and from 7.40 to 3.88% (25%) of the test queries, answers off by 10 or more from 1.63 to 0.34% and from 3.30 to 1.55%, and malformed answers and wrong signs stay below 0.1%. Subtraction gains most (82.6 to 92.0% with 25%, against 83.3% with $H = 330$), and the error for answers between 0 and 9 drops from 23.9 to 7.2% (50%) and from 50.4 to 22.8% (25%), against 20.1% and 50.0% with $H = 330$.
# - **With 10% no encoder generalizes.** Two layers reach 30.8 ± 1.3% against 27.8 ± 3.7% for one layer (+6.5, 0.0 and +2.4 points per seed), and $H = 330$ reaches 25.7 ± 2.8%. All three get 69-74% of the test queries wrong, more than half of those off by 1. The low mean of $H = 330$ comes from seed 1, which reaches its best validation accuracy early (epoch 131 of 400, with 92.9% of its training queries right) and stays 8.7 points below one layer; its other two seeds are within 1.7 points. Depth still helps a little here (+3.0 points on average), but with this split the lack of examples limits every encoder.
# - **All trained encoders store the operands and the answer almost linearly.** A linear probe reads $a$, $b$ and $v$ from the trained context with $R^2$ between 0.945 and 0.998, against 0.04 to 0.62 for untrained networks, and all three hold the answer best. The two-layer context holds the answer slightly more linearly than one layer with $H = 256$ (0.988-0.998 against 0.984-0.996) and the operands less (0.945-0.984 against 0.965-0.992). A linearly readable answer is not what sets the two-layer model apart, though: the context of $H = 330$ holds $v$ at least as linearly (0.990-0.998) and still gets almost twice as many test queries wrong with 25% (11.4 against 6.1%). Even with 10% of the data, $R^2$ for $v$ is 0.984-0.990, which leaves a typical error of 0.10-0.13 standard deviations of $v$ (6 to 8): the context knows roughly how large the answer is, but not its exact digits, which matches the many off-by-1 and off-by-2-9 answers.
