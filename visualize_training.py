"""
Visualization Script for BERT Training Metrics
Generates plots for project report from training_log.json
"""

import json
import matplotlib.pyplot as plt
import os

def load_training_log(log_path="training_log.json"):
    """Load the training log JSON file."""
    with open(log_path, 'r') as f:
        return json.load(f)

def plot_loss_curves(log_data, save_path="plots"):
    """Generate and save loss curves (train vs validation)."""
    os.makedirs(save_path, exist_ok=True)
    
    epochs = [e["epoch"] for e in log_data["epochs"]]
    train_losses = [e["train_loss"] for e in log_data["epochs"]]
    val_losses = [e["val_loss"] for e in log_data["epochs"]]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=6)
    plt.plot(epochs, val_losses, 'r-s', label='Validation Loss', linewidth=2, markersize=6)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('Training and Validation Loss Over Time', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_path}/loss_curves.png", dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}/loss_curves.png")
    plt.close()

def plot_learning_rate(log_data, save_path="plots"):
    """Generate and save learning rate schedule plot."""
    os.makedirs(save_path, exist_ok=True)
    
    epochs = [e["epoch"] for e in log_data["epochs"]]
    lrs = [e["learning_rate"] for e in log_data["epochs"]]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, lrs, 'g-o', linewidth=2, markersize=6)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{save_path}/learning_rate.png", dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}/learning_rate.png")
    plt.close()

def plot_loss_comparison(log_data, save_path="plots"):
    """Generate side-by-side comparison of train and val loss."""
    os.makedirs(save_path, exist_ok=True)
    
    epochs = [e["epoch"] for e in log_data["epochs"]]
    train_losses = [e["train_loss"] for e in log_data["epochs"]]
    val_losses = [e["val_loss"] for e in log_data["epochs"]]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Training Loss
    ax1.plot(epochs, train_losses, 'b-o', linewidth=2, markersize=6)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('Training Loss', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Validation Loss
    ax2.plot(epochs, val_losses, 'r-s', linewidth=2, markersize=6)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('Validation Loss', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{save_path}/loss_comparison.png", dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {save_path}/loss_comparison.png")
    plt.close()

def generate_summary_stats(log_data):
    """Print summary statistics for the report."""
    config = log_data["config"]
    epochs_data = log_data["epochs"]
    
    print("\n" + "="*60)
    print("TRAINING SUMMARY STATISTICS")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  • Model: ModernBERT (Micro)")
    print(f"  • Hidden Size: {config['hidden_size']}")
    print(f"  • Layers: {config['num_layers']}")
    print(f"  • Attention Heads: {config['num_heads']}")
    print(f"  • Max Sequence Length: {config['max_seq_len']}")
    print(f"  • Batch Size: {config['batch_size']}")
    print(f"  • Learning Rate: {config['learning_rate']}")
    print(f"  • Device: {config['device']}")
    print(f"  • Training Date: {config['timestamp']}")
    
    print(f"\nTraining Results:")
    print(f"  • Total Epochs: {len(epochs_data)}")
    print(f"  • Initial Train Loss: {epochs_data[0]['train_loss']:.4f}")
    print(f"  • Final Train Loss: {epochs_data[-1]['train_loss']:.4f}")
    print(f"  • Initial Val Loss: {epochs_data[0]['val_loss']:.4f}")
    print(f"  • Final Val Loss: {epochs_data[-1]['val_loss']:.4f}")
    
    best_epoch = min(epochs_data, key=lambda x: x['val_loss'])
    print(f"\nBest Model:")
    print(f"  • Epoch: {best_epoch['epoch']}")
    print(f"  • Validation Loss: {best_epoch['val_loss']:.4f}")
    print(f"  • Training Loss: {best_epoch['train_loss']:.4f}")
    
    improvement = ((epochs_data[0]['val_loss'] - epochs_data[-1]['val_loss']) / epochs_data[0]['val_loss']) * 100
    print(f"\nImprovement:")
    print(f"  • Val Loss Reduction: {improvement:.2f}%")
    print("="*60 + "\n")

def main():
    """Main function to generate all visualizations."""
    print("Loading training log...")
    log_data = load_training_log()
    
    print("\nGenerating visualizations...")
    plot_loss_curves(log_data)
    plot_learning_rate(log_data)
    plot_loss_comparison(log_data)
    
    generate_summary_stats(log_data)
    
    print("\n✓ All visualizations generated successfully!")
    print("  Check the 'plots' folder for PNG files to include in your report.")

if __name__ == "__main__":
    main()
