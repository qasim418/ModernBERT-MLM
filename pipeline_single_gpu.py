import os
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import BertTokenizer, DataCollatorForLanguageModeling
from datasets import load_dataset
from tqdm import tqdm
import json
from datetime import datetime
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
import time

from model import BERTConfig, BERTForMaskedLM 

# Configuration Settings (Hyperparameters) - Optimized for A100 80GB
BATCH_SIZE = 128        # Reduced for faster iteration (still fast on A100)
EPOCHS = 50             # Total epochs
LEARNING_RATE = 2e-4    # Adjusted for batch size
MAX_SEQ_LEN = 512       # Must match the tokenized data length
CHECKPOINT_PATH = "training_checkpoint.pth"  # Path to save/load checkpoint
GRADIENT_ACCUMULATION_STEPS = 1  # No accumulation for faster training

def save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_acc, training_log):
    """Save training checkpoint"""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "training_log": training_log
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    print(f"  -> Checkpoint saved at {CHECKPOINT_PATH}")

def load_checkpoint(model, optimizer, scheduler, scaler, device):
    """Load training checkpoint if it exists"""
    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint["best_val_acc"]
        training_log = checkpoint["training_log"]
        print(f"Checkpoint loaded! Resuming from epoch {start_epoch}...")
        print(f"Best validation accuracy so far: {best_val_acc:.2%}\n")
        return start_epoch, best_val_acc, training_log
    else:
        print("No checkpoint found. Starting training from scratch...\n")
        return 0, 0.0, None

def train():
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Starting Training on Single GPU...")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1e9:.1f}GB)")
    else:
        print("WARNING: No GPU found! Training will be slow on CPU.")
    print()

    print(f"Batch Size: {BATCH_SIZE} | Effective Batch Size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"Gradient Accumulation Steps: {GRADIENT_ACCUMULATION_STEPS}")
    print()

    # DATA PREPROCESSING 
    print("Loading dataset from local parquet files...")
    
    data_files = {
        "train": [
            "wikitext2/tokenized/train_tokenized.parquet",
            "bookcorpus/tokenized/train_tokenized_subset.parquet" 
        ],
        "validation": "wikitext2/tokenized/validation_tokenized.parquet",
        "test": "wikitext2/tokenized/test_tokenized.parquet"
    }
    tokenized_datasets = load_dataset("parquet", data_files=data_files)

    # Remove the 'text' column as the model only needs numerical IDs
    if "text" in tokenized_datasets["train"].column_names:
        tokenized_datasets = tokenized_datasets.remove_columns(["text"])

    # Load tokenizer
    tokenizer = BertTokenizer("tokenizer/vocab.txt") 
    
    # DYNAMIC DATA COLLATOR
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    
    # DataLoaders (optimized for Colab A100)
    train_loader = DataLoader(
        tokenized_datasets["train"], 
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=2,       # Reduced for Colab stability
        pin_memory=True,
        persistent_workers=True  # Keep workers alive between epochs
    )

    val_loader = DataLoader(
        tokenized_datasets["validation"],
        batch_size=BATCH_SIZE * 2,  # Larger batch for validation
        shuffle=False,
        collate_fn=data_collator,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    # MODEL INITIALIZATION
    print("Initializing ModernBERT (40M params)...")
    
    config = BERTConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=384,    # Scaled down for ~40M params
        num_layers=12,      # 12 Layers
        num_heads=6,        # 6 Attention Heads
        max_seq_len=MAX_SEQ_LEN,
        rope=True,          # Enable Rotary Embeddings
        dropout=0.1         # Lower dropout for smaller model
    )
    
    # Create model and move to GPU
    model = BERTForMaskedLM(config).to(device)
    
    # Note: torch.compile disabled due to CUDA graph issues with attention
    # A100 is already very fast without it
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"ModernBERT Model Initialized.")
    print(f"Total Parameters: {total_params / 1e6:.1f}M")
    print()

    # Optimizer and Scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-6)
    total_steps = len(train_loader) * EPOCHS
    scaler = GradScaler()
    
    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos',
        final_div_factor=1000.0
    )
    
    # Initialize TensorBoard writer
    log_dir = f"runs/modernbert_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    writer = SummaryWriter(log_dir=log_dir)
    print(f"TensorBoard logs will be saved to: {log_dir}")
    print("Run 'tensorboard --logdir=runs' to visualize training\n")
    
    # Log model architecture and hyperparameters
    writer.add_text("Model/Architecture", f"""
    ModernBERT Configuration:
    - Hidden Size: {config.hidden_size}
    - Num Layers: {config.num_layers}
    - Num Heads: {config.num_heads}
    - Max Seq Length: {MAX_SEQ_LEN}
    - Vocab Size: {config.vocab_size}
    - Total Parameters: {total_params / 1e6:.1f}M
    - RoPE: {config.rope}
    - Dropout: {config.dropout}
    """)
    
    writer.add_text("Training/Hyperparameters", f"""
    Training Configuration:
    - Batch Size: {BATCH_SIZE}
    - Learning Rate: {LEARNING_RATE}
    - Epochs: {EPOCHS}
    - Optimizer: AdamW (betas=0.9, 0.98)
    - Scheduler: OneCycleLR (cosine annealing)
    - Mixed Precision: FP16
    - Early Stopping Patience: 10
    """)
    
    # Load checkpoint if available
    start_epoch, best_val_acc, checkpoint_log = load_checkpoint(model, optimizer, scheduler, scaler, device)
    
    # Initialize logging dictionary
    if checkpoint_log is not None:
        training_log = checkpoint_log
    else:
        training_log = {
            "config": {
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "learning_rate": LEARNING_RATE,
                "max_seq_len": MAX_SEQ_LEN,
                "hidden_size": config.hidden_size,
                "num_layers": config.num_layers,
                "num_heads": config.num_heads,
                "device": str(device),
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            },
            "epochs": []
        }
    
    patience_counter = 0
    PATIENCE = 10
    loss_fct = torch.nn.CrossEntropyLoss()
    global_step = start_epoch * len(train_loader)  # Track global step for TensorBoard
    
    # Training timing
    training_start_time = time.time()
    
    for epoch in range(start_epoch, EPOCHS):
        epoch_start_time = time.time()
        
        # TRAINING PHASE
        model.train()
        total_train_loss = 0
        total_correct = 0
        total_masked = 0
        
        loop = tqdm(train_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        for batch_idx, batch in enumerate(loop):
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            attention_mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)

            with autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(input_ids, attention_mask=attention_mask)
                loss = loss_fct(outputs.view(-1, config.vocab_size), labels.view(-1))

            # Calculate Accuracy
            predictions = torch.argmax(outputs, dim=-1)
            mask = labels != -100
            correct = (predictions == labels) & mask
            total_correct += correct.sum().item()
            total_masked += mask.sum().item()

            # Backward pass
            optimizer.zero_grad(set_to_none=True)  # Faster than zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
            
            # TensorBoard: Log batch-level metrics every 100 steps
            if global_step % 100 == 0:
                writer.add_scalar("Train/BatchLoss", loss.item(), global_step)
                writer.add_scalar("Train/LearningRate", scheduler.get_last_lr()[0], global_step)
                
                # Log gradient norm for training stability analysis
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                writer.add_scalar("Train/GradientNorm", total_norm, global_step)
            
            global_step += 1

            # Log GPU memory on first batch of first epoch
            if epoch == start_epoch and batch_idx == 0:
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated(0) / 1e9
                total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
                print(f"\n=== GPU Memory Usage (A100 80GB) ===")
                print(f"  Allocated: {allocated:.2f}GB / {total_mem:.2f}GB")
                print(f"  Batch Size: {BATCH_SIZE}")
                print("=" * 40 + "\n")
                
                # TensorBoard: Log GPU memory
                writer.add_scalar("System/GPU_Memory_GB", allocated, global_step)
                writer.add_scalar("System/GPU_Memory_Percent", (allocated / total_mem) * 100, global_step)

        avg_train_loss = total_train_loss / len(train_loader)
        train_accuracy = total_correct / total_masked if total_masked > 0 else 0
        
        # VALIDATION PHASE
        model.eval()
        total_val_loss = 0
        total_val_correct = 0
        total_val_masked = 0
        
        val_loop = tqdm(val_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]")
        
        with torch.no_grad():
            for batch in val_loop:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                
                with autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(input_ids, attention_mask=attention_mask)
                    loss = loss_fct(outputs.view(-1, config.vocab_size), labels.view(-1))
                
                predictions = torch.argmax(outputs, dim=-1)
                mask = labels != -100
                correct = (predictions == labels) & mask
                total_val_correct += correct.sum().item()
                total_val_masked += mask.sum().item()
                
                total_val_loss += loss.item()
                val_loop.set_postfix(loss=loss.item())
        
        avg_val_loss = total_val_loss / len(val_loader)
        val_accuracy = total_val_correct / total_val_masked if total_val_masked > 0 else 0
        
        # Calculate epoch time
        epoch_time = time.time() - epoch_start_time
        total_training_time = time.time() - training_start_time
        
        # TensorBoard: Log epoch-level metrics
        writer.add_scalar("Epoch/TrainLoss", avg_train_loss, epoch + 1)
        writer.add_scalar("Epoch/ValLoss", avg_val_loss, epoch + 1)
        writer.add_scalar("Epoch/TrainAccuracy", train_accuracy * 100, epoch + 1)
        writer.add_scalar("Epoch/ValAccuracy", val_accuracy * 100, epoch + 1)
        writer.add_scalar("Epoch/LearningRate", scheduler.get_last_lr()[0], epoch + 1)
        writer.add_scalar("Epoch/Time_seconds", epoch_time, epoch + 1)
        
        # TensorBoard: Compare train vs val (for overfitting analysis)
        writer.add_scalars("Compare/Loss", {
            "Train": avg_train_loss,
            "Validation": avg_val_loss
        }, epoch + 1)
        
        writer.add_scalars("Compare/Accuracy", {
            "Train": train_accuracy * 100,
            "Validation": val_accuracy * 100
        }, epoch + 1)
        
        # TensorBoard: Generalization gap
        writer.add_scalar("Analysis/GeneralizationGap", (train_accuracy - val_accuracy) * 100, epoch + 1)
        writer.add_scalar("Analysis/LossGap", avg_val_loss - avg_train_loss, epoch + 1)
        
        # Log epoch metrics
        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "train_acc": train_accuracy,
            "val_loss": avg_val_loss,
            "val_acc": val_accuracy,
            "learning_rate": scheduler.get_last_lr()[0],
            "epoch_time_seconds": epoch_time,
            "total_time_seconds": total_training_time
        }
        training_log["epochs"].append(epoch_log)
        
        print(f"Epoch {epoch+1} Complete! Train Loss: {avg_train_loss:.4f} (Acc: {train_accuracy:.2%}) | Val Loss: {avg_val_loss:.4f} (Acc: {val_accuracy:.2%}) | Time: {epoch_time:.1f}s")
        
        # Save best model
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            patience_counter = 0
            torch.save(model.state_dict(), "best_modernbert.pth")
            print(f"  -> New best model saved! (Val Acc: {val_accuracy:.2%})")
            # Also save checkpoint for resuming
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_acc, training_log)
        else:
            patience_counter += 1
            print(f"  -> No improvement. Patience: {patience_counter}/{PATIENCE}")
            # Save checkpoint even without improvement (for safety)
            save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_acc, training_log)

        if patience_counter >= PATIENCE:
            print(f"\nEarly Stopping Triggered...")
            print(f"Best Val Accuracy: {best_val_acc:.2%}")
            break

    print("Training Complete!")
    torch.save(model.state_dict(), "modernbert_final.pth")
    
    # Calculate final training time
    final_training_time = time.time() - training_start_time
    hours = int(final_training_time // 3600)
    minutes = int((final_training_time % 3600) // 60)
    seconds = int(final_training_time % 60)
    print(f"Total Training Time: {hours}h {minutes}m {seconds}s")
    
    # TensorBoard: Log final summary
    writer.add_hparams(
        {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "epochs_trained": len(training_log["epochs"]),
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
        },
        {
            "hparam/best_val_accuracy": best_val_acc * 100,
            "hparam/final_train_loss": avg_train_loss,
            "hparam/final_val_loss": avg_val_loss,
            "hparam/training_time_hours": final_training_time / 3600,
        }
    )
    
    # Add training summary to log
    training_log["summary"] = {
        "best_val_accuracy": best_val_acc,
        "final_train_loss": avg_train_loss,
        "final_val_loss": avg_val_loss,
        "total_epochs_trained": len(training_log["epochs"]),
        "total_training_time_seconds": final_training_time,
        "total_training_time_formatted": f"{hours}h {minutes}m {seconds}s"
    }
    
    with open("training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)
    print("Training log saved to training_log.json")
    
    # Close TensorBoard writer
    writer.close()
    print(f"\nTensorBoard logs saved to: {log_dir}")
    print("To view: tensorboard --logdir=runs")

if __name__ == "__main__":
    train()
