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

from model import BERTConfig, BERTForMaskedLM 

# Configuration Settings (Hyperparameters) - Optimized for A100 80GB
BATCH_SIZE = 256        # Large batch for A100 80GB (can go up to 512 if needed)
EPOCHS = 50             # Total epochs
LEARNING_RATE = 3e-4    # Higher LR for larger batch (scaled from 1e-4)
MAX_SEQ_LEN = 512       # Must match the tokenized data length
CHECKPOINT_PATH = "training_checkpoint.pth"  # Path to save/load checkpoint
GRADIENT_ACCUMULATION_STEPS = 2  # Effective batch size = 256 * 2 = 512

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
    
    # DataLoaders (optimized for A100)
    train_loader = DataLoader(
        tokenized_datasets["train"], 
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=8,       # More workers for faster data loading
        pin_memory=True,
        prefetch_factor=4    # Prefetch more batches
    )

    val_loader = DataLoader(
        tokenized_datasets["validation"],
        batch_size=BATCH_SIZE * 2,  # Can use larger batch for validation (no gradients)
        shuffle=False,
        collate_fn=data_collator,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=4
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
    
    # Compile model for faster training (PyTorch 2.0+)
    if hasattr(torch, 'compile'):
        print("Compiling model with torch.compile for faster training...")
        model = torch.compile(model, mode="reduce-overhead")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"ModernBERT Model Initialized.")
    print(f"Total Parameters: {total_params / 1e6:.1f}M")
    print()

    # Optimizer and Scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-6)
    total_steps = (len(train_loader) // GRADIENT_ACCUMULATION_STEPS) * EPOCHS
    scaler = GradScaler()
    
    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy='cos',
        final_div_factor=1000.0
    )
    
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
    
    for epoch in range(start_epoch, EPOCHS):
        # TRAINING PHASE
        model.train()
        total_train_loss = 0
        total_correct = 0
        total_masked = 0
        
        loop = tqdm(train_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        
        optimizer.zero_grad()  # Zero gradients at start of epoch
        
        for batch_idx, batch in enumerate(loop):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            with autocast(device_type="cuda", dtype=torch.bfloat16):  # bfloat16 is better on A100
                outputs = model(input_ids, attention_mask=attention_mask)
                loss = loss_fct(outputs.view(-1, config.vocab_size), labels.view(-1))
                loss = loss / GRADIENT_ACCUMULATION_STEPS  # Scale loss for accumulation

            # Calculate Accuracy
            predictions = torch.argmax(outputs, dim=-1)
            mask = labels != -100
            correct = (predictions == labels) & mask
            total_correct += correct.sum().item()
            total_masked += mask.sum().item()

            # Backward pass (accumulate gradients)
            scaler.scale(loss).backward()
            
            # Step optimizer every GRADIENT_ACCUMULATION_STEPS
            if (batch_idx + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad()

            total_train_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS  # Unscale for logging
            loop.set_postfix(loss=loss.item() * GRADIENT_ACCUMULATION_STEPS)

            # Log GPU memory on first batch of first epoch
            if epoch == start_epoch and batch_idx == 0:
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated(0) / 1e9
                total_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
                print(f"\n=== GPU Memory Usage (A100 80GB Optimized) ===")
                print(f"  Allocated: {allocated:.2f}GB / {total_mem:.2f}GB")
                print(f"  Batch Size: {BATCH_SIZE} | Effective Batch: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
                print("=" * 50 + "\n")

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
        
        # Log epoch metrics
        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "train_acc": train_accuracy,
            "val_loss": avg_val_loss,
            "val_acc": val_accuracy,
            "learning_rate": scheduler.get_last_lr()[0]
        }
        training_log["epochs"].append(epoch_log)
        
        print(f"Epoch {epoch+1} Complete! Train Loss: {avg_train_loss:.4f} (Acc: {train_accuracy:.2%}) | Val Loss: {avg_val_loss:.4f} (Acc: {val_accuracy:.2%})")
        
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
    
    with open("training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)
    print("Training log saved to training_log.json")

if __name__ == "__main__":
    train()
