# Contrastive Learning for MNIST

A contrastive learning implementation that learns joint embeddings for MNIST images and their corresponding text labels (digit names).

## Overview

This project implements a contrastive learning framework that:
- Encodes MNIST images using a CNN
- Encodes digit labels (0-9) using an embedding layer
- Learns to align image and text representations in a shared embedding space
- Uses NT-Xent (Normalized Temperature-scaled Cross Entropy) loss

## Project Structure

```
contrastive-mnist/
├── src/
│   ├── model.py                  # Model architecture
│   ├── train.py                  # Training script
│   ├── visualize_features.py     # Feature space visualization
│   └── visualize_parameters.py   # Parameter visualization
├── data/                         # MNIST dataset (auto-downloaded)
├── models/                       # Saved models and embeddings
├── visualizations/               # Generated visualizations
└── requirements.txt              # Dependencies
```

## Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

```bash
cd src
python src/mnist/train.py
```

This will:
- Download MNIST dataset automatically
- Train the contrastive model for 20 epochs
- Save the trained model to `models/contrastive_model.pth`
- Extract and save embeddings to `models/embeddings.npz`

### 2. Visualize Feature Space

```bash
cd src
python src/mnist/visualize_features.py
```

This generates visualizations using:
- **t-SNE**: Non-linear dimensionality reduction
- **UMAP**: Uniform Manifold Approximation and Projection
- **PCA**: Linear dimensionality reduction

Outputs:
- Individual visualizations for image and text embeddings
- Side-by-side comparison plots
- All saved to `visualizations/`

### 3. Visualize Model Parameters

```bash
cd src
python src/mnist/visualize_parameters.py
```

This generates:
- Weight distribution histograms
- Convolutional filter visualizations
- Embedding weight heatmaps
- Layer-wise statistics
- All saved to `visualizations/parameters/`

## Multimodal Data Generation (Audio + 3D Mesh)

In addition to image–text contrastive learning, this project supports *multimodal extensions* by generating:

- **Audio MNIST** — spoken digit recordings with augmentations  
- **3D Mesh MNIST** — voxelized + meshed digit shapes with geometric augmentations  

Both datasets align with MNIST digits (0–9) and are intended for learning a *shared multimodal embedding space*.

---

### 4. Generate Audio MNIST Dataset (gTTS + augmentations)

The script synthesizes spoken digits using **gTTS**, then applies augmentations to produce many unique samples per digit.

### Run:

```bash
cd src
python generate_audio_mnist.py
```

### 5. Generate 3D Mesh MNIST Dataset (Voxel + Marching Cubes)

This script converts MNIST digit images into 3D voxel grids, applies random geometric augmentations, and extracts watertight meshes using marching cubes.

### Run:

```bash
cd src
python generate_mesh_mnist.py
```

## Model Architecture

### Image Encoder
- 3 Convolutional layers (32, 64, 128 filters)
- Max pooling after each conv layer
- 2 Fully connected layers
- Output: 128-dimensional L2-normalized embedding

### Text Encoder
- Embedding layer (10 tokens for digits 0-9)
- 2 Fully connected layers
- Output: 128-dimensional L2-normalized embedding

### Loss Function
- NT-Xent (Normalized Temperature-scaled Cross Entropy)
- Bidirectional contrastive loss (image-to-text and text-to-image)
- Temperature parameter: 0.07

## Hyperparameters

- **Batch size**: 256
- **Embedding dimension**: 128
- **Learning rate**: 1e-3
- **Epochs**: 20
- **Temperature**: 0.07
- **Optimizer**: Adam

## Expected Results

After training, you should see:
- Clear clustering of digits in the embedding space
- Alignment between image and text embeddings
- Distinct separation between different digit classes
- Smooth transitions between similar digits (e.g., 3 and 8)

## Visualizations

The project generates multiple types of visualizations:

1. **Feature Space** (`visualizations/`):
   - t-SNE plots showing 2D projections
   - UMAP plots with neighborhood preservation
   - PCA plots showing principal components
   - Comparison plots for image vs text embeddings

2. **Parameters** (`visualizations/parameters/`):
   - Weight distributions for each layer
   - Convolutional filter visualizations
   - Embedding weight heatmaps
   - Statistical summaries across layers

## Requirements

- Python 3.8+
- PyTorch 2.0+
- torchvision
- numpy
- matplotlib
- scikit-learn
- umap-learn
- seaborn
- tqdm
- tensorboard
- scikit-image
- gTTS
- librosa
- soundfile
- trimesh
- scipy
- open3d

## References:
- CLIP: https://arxiv.org/abs/2103.00020
- StableRep: Phttps://arxiv.org/pdf/2306.00984
- SimCLR: https://arxiv.org/pdf/2002.05709

## License

MIT
