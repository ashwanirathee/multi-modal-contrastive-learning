import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
import os
from model import ContrastiveModel


def train_epoch(model, train_loader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}')
    
    for batch_idx, (images, labels) in enumerate(progress_bar):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        image_embeddings, text_embeddings = model(images, labels)
        
        # Compute loss
        loss = model.contrastive_loss(image_embeddings, text_embeddings)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(train_loader)


def extract_embeddings(model, data_loader, device):
    """Extract embeddings for visualization"""
    model.eval()
    all_image_embeddings = []
    all_text_embeddings = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc='Extracting embeddings'):
            images, labels = images.to(device), labels.to(device)
            
            image_embeddings, text_embeddings = model(images, labels)
            
            all_image_embeddings.append(image_embeddings.cpu().numpy())
            all_text_embeddings.append(text_embeddings.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    return (np.vstack(all_image_embeddings), 
            np.vstack(all_text_embeddings), 
            np.concatenate(all_labels))


def main():
    # Hyperparameters
    batch_size = 256
    embedding_dim = 128
    learning_rate = 1e-3
    num_epochs = 20
    temperature = 0.07
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Load MNIST dataset
    train_dataset = datasets.MNIST(
        root='../data', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_dataset = datasets.MNIST(
        root='../data', 
        train=False, 
        download=True, 
        transform=transform
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=2
    )
    
    # Initialize model
    model = ContrastiveModel(
        embedding_dim=embedding_dim, 
        temperature=temperature
    ).to(device)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print(f'\nStarting training for {num_epochs} epochs...\n')
    for epoch in range(1, num_epochs + 1):
        avg_loss = train_epoch(model, train_loader, optimizer, device, epoch)
        print(f'Epoch {epoch}/{num_epochs} - Average Loss: {avg_loss:.4f}')
    
    # Save model
    os.makedirs('../models', exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'embedding_dim': embedding_dim,
        'temperature': temperature,
    }, '../models/contrastive_model.pth')
    print('\nModel saved to ../models/contrastive_model.pth')
    
    # Extract embeddings for visualization
    print('\nExtracting embeddings from test set...')
    image_embeddings, text_embeddings, labels = extract_embeddings(
        model, test_loader, device
    )
    
    # Save embeddings
    np.savez(
        '../models/embeddings.npz',
        image_embeddings=image_embeddings,
        text_embeddings=text_embeddings,
        labels=labels
    )
    print('Embeddings saved to ../models/embeddings.npz')
    print('\nTraining complete!')


if __name__ == '__main__':
    main()
