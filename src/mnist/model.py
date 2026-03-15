import torch
import torch.nn as nn
import torch.nn.functional as F


class ImageEncoder(nn.Module):
    """CNN-based encoder for MNIST images"""
    def __init__(self, embedding_dim=128):
        super(ImageEncoder, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout(0.25)
        
        # After 3 pooling layers: 28x28 -> 14x14 -> 7x7 -> 3x3
        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, embedding_dim)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.dropout(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.normalize(x, dim=1)  # L2 normalization


class TextEncoder(nn.Module):
    """Simple encoder for text representations of digits"""
    def __init__(self, vocab_size=10, embedding_dim=128):
        super(TextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, 64)
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, embedding_dim)
        
    def forward(self, x):
        x = self.embedding(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return F.normalize(x, dim=1)  # L2 normalization


class ContrastiveModel(nn.Module):
    """Contrastive learning model combining image and text encoders"""
    def __init__(self, embedding_dim=128, temperature=0.07):
        super(ContrastiveModel, self).__init__()
        self.image_encoder = ImageEncoder(embedding_dim)
        self.text_encoder = TextEncoder(vocab_size=10, embedding_dim=embedding_dim)
        self.temperature = temperature
        
    def forward(self, images, labels):
        image_embeddings = self.image_encoder(images)
        text_embeddings = self.text_encoder(labels)
        return image_embeddings, text_embeddings
    
    def contrastive_loss(self, image_embeddings, text_embeddings):
        """
        NT-Xent (Normalized Temperature-scaled Cross Entropy) loss
        for image-text contrastive learning
        """
        batch_size = image_embeddings.shape[0]
        
        # Compute similarity matrix
        logits = torch.matmul(image_embeddings, text_embeddings.T) / self.temperature
        
        # Labels are just the diagonal (positive pairs)
        labels = torch.arange(batch_size).to(logits.device)
        
        # Cross entropy loss in both directions
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.T, labels)
        
        return (loss_i2t + loss_t2i) / 2
