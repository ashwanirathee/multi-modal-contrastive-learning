import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap
import seaborn as sns
import os


def plot_embeddings_2d(embeddings, labels, method_name, save_path, title_prefix=""):
    """Plot 2D embeddings with color-coded labels"""
    plt.figure(figsize=(12, 10))
    
    # Create scatter plot
    scatter = plt.scatter(
        embeddings[:, 0], 
        embeddings[:, 1], 
        c=labels, 
        cmap='tab10', 
        alpha=0.6,
        s=20,
        edgecolors='none'
    )
    
    plt.colorbar(scatter, label='Digit', ticks=range(10))
    plt.title(f'{title_prefix}{method_name} Visualization of MNIST Embeddings', 
              fontsize=16, fontweight='bold')
    plt.xlabel(f'{method_name} Component 1', fontsize=12)
    plt.ylabel(f'{method_name} Component 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved: {save_path}')
    plt.close()


def visualize_with_tsne(embeddings, labels, save_dir, title_prefix="", perplexity=30):
    """Visualize embeddings using t-SNE"""
    print(f'\nApplying t-SNE (perplexity={perplexity})...')
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_iter=1000)
    embeddings_2d = tsne.fit_transform(embeddings)
    
    save_path = os.path.join(save_dir, f'{title_prefix.lower().replace(" ", "_")}tsne.png')
    plot_embeddings_2d(embeddings_2d, labels, 't-SNE', save_path, title_prefix)
    
    return embeddings_2d


def visualize_with_umap(embeddings, labels, save_dir, title_prefix="", n_neighbors=15):
    """Visualize embeddings using UMAP"""
    print(f'\nApplying UMAP (n_neighbors={n_neighbors})...')
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
    embeddings_2d = reducer.fit_transform(embeddings)
    
    save_path = os.path.join(save_dir, f'{title_prefix.lower().replace(" ", "_")}umap.png')
    plot_embeddings_2d(embeddings_2d, labels, 'UMAP', save_path, title_prefix)
    
    return embeddings_2d

def plot_comparison(image_emb_2d, text_emb_2d, pointcloud_emb_2d, labels, method_name, save_path):
    """Plot side-by-side comparison of image and text embeddings"""
    fig, axes = plt.subplots(1, 3, figsize=(30, 8))

    # Image embeddings
    scatter1 = axes[0].scatter(
        image_emb_2d[:, 0], 
        image_emb_2d[:, 1], 
        c=labels, 
        cmap='tab10', 
        alpha=0.6,
        s=20,
        edgecolors='none'
    )
    axes[0].set_title(f'Image Embeddings ({method_name})', fontsize=14, fontweight='bold')
    axes[0].set_xlabel(f'{method_name} Component 1', fontsize=11)
    axes[0].set_ylabel(f'{method_name} Component 2', fontsize=11)
    axes[0].grid(True, alpha=0.3)
    plt.colorbar(scatter1, ax=axes[0], label='Digit', ticks=range(10))
    
    # Text embeddings
    scatter2 = axes[1].scatter(
        text_emb_2d[:, 0], 
        text_emb_2d[:, 1], 
        c=labels, 
        cmap='tab10', 
        alpha=0.6,
        s=20,
        edgecolors='none'
    )
    axes[1].set_title(f'Text Embeddings ({method_name})', fontsize=14, fontweight='bold')
    axes[1].set_xlabel(f'{method_name} Component 1', fontsize=11)
    axes[1].set_ylabel(f'{method_name} Component 2', fontsize=11)
    axes[1].grid(True, alpha=0.3)
    plt.colorbar(scatter2, ax=axes[1], label='Digit', ticks=range(10))
    
    # Point Cloud embeddings
    scatter3 = axes[2].scatter(
        pointcloud_emb_2d[:, 0], 
        pointcloud_emb_2d[:, 1], 
        c=labels, 
        cmap='tab10', 
        alpha=0.6,
        s=20,
        edgecolors='none'
    )
    axes[2].set_title(f'Point Cloud Embeddings ({method_name})', fontsize=14, fontweight='bold')
    axes[2].set_xlabel(f'{method_name} Component 1', fontsize=11)
    axes[2].set_ylabel(f'{method_name} Component 2', fontsize=11)
    axes[2].grid(True, alpha=0.3)
    plt.colorbar(scatter3, ax=axes[2], label='Digit', ticks=range(10))

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f'Saved comparison: {save_path}')
    plt.close()


def main():
    # Load embeddings
    print('Loading embeddings...')
    data = np.load('models/embeddings.npz')
    image_embeddings = data['image_embeddings']
    text_embeddings = data['text_embeddings']
    pointcloud_embeddings = data['point_embeddings']
        
    labels = data['labels']
    
    print(f'Image embeddings shape: {image_embeddings.shape}')
    print(f'Text embeddings shape: {text_embeddings.shape}')
    print(f'Pointcloud embeddings shape: {pointcloud_embeddings.shape}')
    print(f'Labels shape: {labels.shape}')
    
    # Create visualization directory
    vis_dir = 'visualizations'
    os.makedirs(vis_dir, exist_ok=True)
    
    # Visualize image embeddings with all methods
    print('\n' + '='*60)
    print('VISUALIZING IMAGE EMBEDDINGS')
    print('='*60)
    
    img_tsne = visualize_with_tsne(image_embeddings, labels, vis_dir, "Image ")
    img_umap = visualize_with_umap(image_embeddings, labels, vis_dir, "Image ")

    # Visualize text embeddings with all methods
    print('\n' + '='*60)
    print('VISUALIZING TEXT EMBEDDINGS')
    print('='*60)
    
    text_tsne = visualize_with_tsne(text_embeddings, labels, vis_dir, "Text ")
    text_umap = visualize_with_umap(text_embeddings, labels, vis_dir, "Text ")

    # Visualize point cloud embeddings with all methods
    print('\n' + '='*60)
    print('VISUALIZING POINT CLOUD EMBEDDINGS')
    print('='*60)

    pointcloud_tsne = visualize_with_tsne(pointcloud_embeddings, labels, vis_dir, "Point Cloud ")
    pointcloud_umap = visualize_with_umap(pointcloud_embeddings, labels, vis_dir, "Point Cloud ")

    # Create comparison plots
    print('\n' + '='*60)
    print('CREATING COMPARISON PLOTS')
    print('='*60)
    
    plot_comparison(img_tsne, text_tsne, pointcloud_tsne, labels, 't-SNE', 
                   os.path.join(vis_dir, 'comparison_tsne.png'))
    plot_comparison(img_umap, text_umap, pointcloud_umap, labels, 'UMAP', 
                   os.path.join(vis_dir, 'comparison_umap.png'))

    print('\n' + '='*60)
    print('FEATURE SPACE VISUALIZATION COMPLETE!')
    print('='*60)
    print(f'\nAll visualizations saved to: {os.path.abspath(vis_dir)}')


if __name__ == '__main__':
    main()
