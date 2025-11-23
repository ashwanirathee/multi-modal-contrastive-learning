import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from model import ContrastiveModel
import os


def plot_weight_distribution(weights, layer_name, save_path):
    """Plot histogram of weight values"""
    plt.figure(figsize=(10, 6))
    plt.hist(weights.flatten(), bins=100, alpha=0.7, edgecolor='black')
    plt.title(f'Weight Distribution: {layer_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Weight Value', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {save_path}')
    plt.close()


def plot_weight_heatmap(weights, layer_name, save_path):
    """Plot heatmap of 2D weight matrices"""
    if len(weights.shape) == 2:
        plt.figure(figsize=(12, 10))
        sns.heatmap(weights, cmap='RdBu_r', center=0, cbar_kws={'label': 'Weight Value'})
        plt.title(f'Weight Heatmap: {layer_name}', fontsize=14, fontweight='bold')
        plt.xlabel('Output Dimension', fontsize=12)
        plt.ylabel('Input Dimension', fontsize=12)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f'Saved: {save_path}')
        plt.close()


def plot_conv_filters(weights, layer_name, save_path):
    """Visualize convolutional filters"""
    num_filters = min(64, weights.shape[0])  # Show up to 64 filters
    grid_size = int(np.ceil(np.sqrt(num_filters)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(15, 15))
    fig.suptitle(f'Convolutional Filters: {layer_name}', fontsize=16, fontweight='bold')
    
    for idx in range(grid_size * grid_size):
        row = idx // grid_size
        col = idx % grid_size
        ax = axes[row, col] if grid_size > 1 else axes
        
        if idx < num_filters:
            # Get filter (for first input channel if multiple)
            if weights.shape[1] == 1:
                filter_img = weights[idx, 0]
            else:
                filter_img = weights[idx, 0]  # Show first channel
            
            im = ax.imshow(filter_img, cmap='viridis')
            ax.set_title(f'Filter {idx}', fontsize=8)
            ax.axis('off')
        else:
            ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {save_path}')
    plt.close()


def plot_embedding_weights(weights, layer_name, save_path):
    """Visualize embedding layer weights"""
    plt.figure(figsize=(14, 8))
    sns.heatmap(weights, cmap='coolwarm', center=0, cbar_kws={'label': 'Weight Value'})
    plt.title(f'Embedding Weights: {layer_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Embedding Dimension', fontsize=12)
    plt.ylabel('Token ID (Digit)', fontsize=12)
    plt.yticks(np.arange(10) + 0.5, range(10))
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {save_path}')
    plt.close()


def plot_weight_statistics(model, save_path):
    """Plot statistics of all layers"""
    layer_names = []
    means = []
    stds = []
    mins = []
    maxs = []
    
    for name, param in model.named_parameters():
        if 'weight' in name:
            layer_names.append(name.replace('.weight', ''))
            weights = param.detach().cpu().numpy()
            means.append(np.mean(weights))
            stds.append(np.std(weights))
            mins.append(np.min(weights))
            maxs.append(np.max(weights))
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Weight Statistics Across All Layers', fontsize=16, fontweight='bold')
    
    x_pos = np.arange(len(layer_names))
    
    # Mean
    axes[0, 0].bar(x_pos, means, color='steelblue', alpha=0.7)
    axes[0, 0].set_title('Mean Weight Values', fontsize=12, fontweight='bold')
    axes[0, 0].set_xticks(x_pos)
    axes[0, 0].set_xticklabels(layer_names, rotation=45, ha='right', fontsize=8)
    axes[0, 0].set_ylabel('Mean', fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='r', linestyle='--', linewidth=1)
    
    # Std
    axes[0, 1].bar(x_pos, stds, color='coral', alpha=0.7)
    axes[0, 1].set_title('Standard Deviation', fontsize=12, fontweight='bold')
    axes[0, 1].set_xticks(x_pos)
    axes[0, 1].set_xticklabels(layer_names, rotation=45, ha='right', fontsize=8)
    axes[0, 1].set_ylabel('Std Dev', fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Min
    axes[1, 0].bar(x_pos, mins, color='lightgreen', alpha=0.7)
    axes[1, 0].set_title('Minimum Weight Values', fontsize=12, fontweight='bold')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(layer_names, rotation=45, ha='right', fontsize=8)
    axes[1, 0].set_ylabel('Min', fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Max
    axes[1, 1].bar(x_pos, maxs, color='plum', alpha=0.7)
    axes[1, 1].set_title('Maximum Weight Values', fontsize=12, fontweight='bold')
    axes[1, 1].set_xticks(x_pos)
    axes[1, 1].set_xticklabels(layer_names, rotation=45, ha='right', fontsize=8)
    axes[1, 1].set_ylabel('Max', fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {save_path}')
    plt.close()


def main():
    # Load model
    print('Loading trained model...')
    checkpoint = torch.load('../models/contrastive_model.pth', map_location='cpu')
    
    model = ContrastiveModel(
        embedding_dim=checkpoint['embedding_dim'],
        temperature=checkpoint['temperature']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded successfully!")
    print(f"Embedding dimension: {checkpoint['embedding_dim']}")
    print(f"Temperature: {checkpoint['temperature']}")
    
    # Create visualization directory
    vis_dir = '../visualizations/parameters'
    os.makedirs(vis_dir, exist_ok=True)
    
    print('\n' + '='*60)
    print('VISUALIZING MODEL PARAMETERS')
    print('='*60)
    
    # Plot overall statistics
    print('\nGenerating weight statistics...')
    plot_weight_statistics(model, os.path.join(vis_dir, 'weight_statistics.png'))
    
    # Visualize each layer
    for name, param in model.named_parameters():
        if 'weight' in name:
            weights = param.detach().cpu().numpy()
            layer_name = name.replace('.weight', '')
            safe_name = layer_name.replace('.', '_')
            
            print(f'\nProcessing layer: {layer_name}')
            print(f'  Shape: {weights.shape}')
            print(f'  Mean: {np.mean(weights):.6f}, Std: {np.std(weights):.6f}')
            
            # Weight distribution
            dist_path = os.path.join(vis_dir, f'{safe_name}_distribution.png')
            plot_weight_distribution(weights, layer_name, dist_path)
            
            # Special handling for different layer types
            if 'conv' in name and len(weights.shape) == 4:
                # Convolutional layers
                filters_path = os.path.join(vis_dir, f'{safe_name}_filters.png')
                plot_conv_filters(weights, layer_name, filters_path)
            
            elif 'embedding' in name and len(weights.shape) == 2:
                # Embedding layers
                emb_path = os.path.join(vis_dir, f'{safe_name}_heatmap.png')
                plot_embedding_weights(weights, layer_name, emb_path)
            
            elif len(weights.shape) == 2 and weights.shape[0] <= 512 and weights.shape[1] <= 512:
                # Fully connected layers (if not too large)
                heatmap_path = os.path.join(vis_dir, f'{safe_name}_heatmap.png')
                plot_weight_heatmap(weights, layer_name, heatmap_path)
    
    print('\n' + '='*60)
    print('PARAMETER VISUALIZATION COMPLETE!')
    print('='*60)
    print(f'\nAll visualizations saved to: {os.path.abspath(vis_dir)}')


if __name__ == '__main__':
    main()
