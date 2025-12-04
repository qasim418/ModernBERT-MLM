"""
Training Visualization Script for ModernBERT
Generates publication-ready graphs for your ML report
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def load_training_log(log_path="training_log.json"):
    """Load training log from JSON file"""
    with open(log_path, 'r') as f:
        return json.load(f)

def plot_loss_curves(training_log, save_path="results/loss_curves.png"):
    """Plot training and validation loss curves"""
    epochs = [e['epoch'] for e in training_log['epochs']]
    train_loss = [e['train_loss'] for e in training_log['epochs']]
    val_loss = [e['val_loss'] for e in training_log['epochs']]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, 'b-', label='Training Loss', linewidth=2)
    plt.plot(epochs, val_loss, 'r-', label='Validation Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('ModernBERT Training & Validation Loss', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Loss curves saved to {save_path}")

def plot_accuracy_curves(training_log, save_path="results/accuracy_curves.png"):
    """Plot training and validation accuracy curves"""
    epochs = [e['epoch'] for e in training_log['epochs']]
    train_acc = [e['train_acc'] * 100 for e in training_log['epochs']]
    val_acc = [e['val_acc'] * 100 for e in training_log['epochs']]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_acc, 'b-', label='Training Accuracy', linewidth=2)
    plt.plot(epochs, val_acc, 'r-', label='Validation Accuracy', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title('ModernBERT MLM Accuracy', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Accuracy curves saved to {save_path}")

def plot_learning_rate(training_log, save_path="results/learning_rate.png"):
    """Plot learning rate schedule"""
    epochs = [e['epoch'] for e in training_log['epochs']]
    lr = [e['learning_rate'] for e in training_log['epochs']]
    
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, lr, 'g-', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Learning Rate', fontsize=12)
    plt.title('OneCycleLR Learning Rate Schedule', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Learning rate curve saved to {save_path}")

def plot_combined_dashboard(training_log, save_path="results/training_dashboard.png"):
    """Create a combined dashboard with all metrics"""
    epochs = [e['epoch'] for e in training_log['epochs']]
    train_loss = [e['train_loss'] for e in training_log['epochs']]
    val_loss = [e['val_loss'] for e in training_log['epochs']]
    train_acc = [e['train_acc'] * 100 for e in training_log['epochs']]
    val_acc = [e['val_acc'] * 100 for e in training_log['epochs']]
    lr = [e['learning_rate'] for e in training_log['epochs']]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('ModernBERT Training Dashboard', fontsize=16, fontweight='bold')
    
    # Loss curves
    axes[0, 0].plot(epochs, train_loss, 'b-', label='Train', linewidth=2)
    axes[0, 0].plot(epochs, val_loss, 'r-', label='Validation', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Loss Curves')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[0, 1].plot(epochs, train_acc, 'b-', label='Train', linewidth=2)
    axes[0, 1].plot(epochs, val_acc, 'r-', label='Validation', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].set_title('MLM Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1, 0].plot(epochs, lr, 'g-', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    axes[1, 0].grid(True, alpha=0.3)
    
    # Training summary table
    config = training_log['config']
    summary_text = f"""
    Training Configuration:
    ─────────────────────────
    Batch Size: {config.get('batch_size', 'N/A')}
    Learning Rate: {config.get('learning_rate', 'N/A')}
    Epochs: {len(epochs)} / {config.get('epochs', 'N/A')}
    Hidden Size: {config.get('hidden_size', 'N/A')}
    Num Layers: {config.get('num_layers', 'N/A')}
    Num Heads: {config.get('num_heads', 'N/A')}
    Max Seq Len: {config.get('max_seq_len', 'N/A')}
    
    Final Results:
    ─────────────────────────
    Best Val Accuracy: {max(val_acc):.2f}%
    Final Train Loss: {train_loss[-1]:.4f}
    Final Val Loss: {val_loss[-1]:.4f}
    """
    axes[1, 1].text(0.1, 0.5, summary_text, transform=axes[1, 1].transAxes,
                    fontsize=11, verticalalignment='center', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.3))
    axes[1, 1].axis('off')
    axes[1, 1].set_title('Training Summary')
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Training dashboard saved to {save_path}")

def plot_train_val_gap(training_log, save_path="results/generalization_gap.png"):
    """Plot the gap between training and validation metrics (overfitting analysis)"""
    epochs = [e['epoch'] for e in training_log['epochs']]
    train_acc = [e['train_acc'] * 100 for e in training_log['epochs']]
    val_acc = [e['val_acc'] * 100 for e in training_log['epochs']]
    gap = [t - v for t, v in zip(train_acc, val_acc)]
    
    fig, ax1 = plt.subplots(figsize=(10, 6))
    
    ax1.fill_between(epochs, gap, alpha=0.3, color='orange', label='Generalization Gap')
    ax1.plot(epochs, gap, 'orange', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Train - Val Accuracy Gap (%)', fontsize=12, color='orange')
    ax1.tick_params(axis='y', labelcolor='orange')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    
    ax2 = ax1.twinx()
    ax2.plot(epochs, val_acc, 'b-', linewidth=2, label='Val Accuracy')
    ax2.set_ylabel('Validation Accuracy (%)', fontsize=12, color='blue')
    ax2.tick_params(axis='y', labelcolor='blue')
    
    plt.title('Generalization Gap Analysis (Overfitting Detection)', fontsize=14)
    fig.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Generalization gap analysis saved to {save_path}")

def generate_report_table(training_log, save_path="results/metrics_table.txt"):
    """Generate a text table of metrics for copy-paste into reports"""
    epochs_data = training_log['epochs']
    
    table = "=" * 80 + "\n"
    table += "ModernBERT Training Results\n"
    table += "=" * 80 + "\n\n"
    
    # Config
    config = training_log['config']
    table += "Configuration:\n"
    table += "-" * 40 + "\n"
    for key, value in config.items():
        table += f"  {key}: {value}\n"
    table += "\n"
    
    # Epoch-by-epoch results
    table += "Epoch Results:\n"
    table += "-" * 80 + "\n"
    table += f"{'Epoch':>6} | {'Train Loss':>12} | {'Train Acc':>10} | {'Val Loss':>12} | {'Val Acc':>10} | {'LR':>12}\n"
    table += "-" * 80 + "\n"
    
    for e in epochs_data:
        table += f"{e['epoch']:>6} | {e['train_loss']:>12.4f} | {e['train_acc']*100:>9.2f}% | {e['val_loss']:>12.4f} | {e['val_acc']*100:>9.2f}% | {e['learning_rate']:>12.2e}\n"
    
    table += "-" * 80 + "\n\n"
    
    # Summary statistics
    val_accs = [e['val_acc'] * 100 for e in epochs_data]
    train_losses = [e['train_loss'] for e in epochs_data]
    val_losses = [e['val_loss'] for e in epochs_data]
    
    table += "Summary Statistics:\n"
    table += "-" * 40 + "\n"
    table += f"  Best Validation Accuracy: {max(val_accs):.2f}%\n"
    table += f"  Final Validation Accuracy: {val_accs[-1]:.2f}%\n"
    table += f"  Best Epoch: {val_accs.index(max(val_accs)) + 1}\n"
    table += f"  Final Train Loss: {train_losses[-1]:.4f}\n"
    table += f"  Final Val Loss: {val_losses[-1]:.4f}\n"
    table += f"  Total Epochs: {len(epochs_data)}\n"
    table += "=" * 80 + "\n"
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, 'w') as f:
        f.write(table)
    
    print(f"✓ Metrics table saved to {save_path}")
    print("\n" + table)

def main():
    """Generate all visualizations"""
    print("=" * 50)
    print("ModernBERT Training Visualization")
    print("=" * 50 + "\n")
    
    # Load training log
    try:
        training_log = load_training_log("training_log.json")
        print(f"✓ Loaded training log with {len(training_log['epochs'])} epochs\n")
    except FileNotFoundError:
        print("ERROR: training_log.json not found!")
        print("Please run training first or provide the correct path.")
        return
    
    # Generate all plots
    print("Generating visualizations...\n")
    
    plot_loss_curves(training_log)
    plot_accuracy_curves(training_log)
    plot_learning_rate(training_log)
    plot_combined_dashboard(training_log)
    plot_train_val_gap(training_log)
    generate_report_table(training_log)
    
    print("\n" + "=" * 50)
    print("All visualizations saved to 'results/' folder!")
    print("=" * 50)
    print("\nFiles generated:")
    print("  📊 results/loss_curves.png")
    print("  📊 results/accuracy_curves.png")
    print("  📊 results/learning_rate.png")
    print("  📊 results/training_dashboard.png")
    print("  📊 results/generalization_gap.png")
    print("  📄 results/metrics_table.txt")

if __name__ == "__main__":
    main()
