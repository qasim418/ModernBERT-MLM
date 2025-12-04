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

# Configuration Settings (Hyperparameters)
BATCH_SIZE = 64         # 16 per GPU with 4 x 24GB A30 GPUs (safe)
EPOCHS = 50             # Initial training run, can extend if validation improves
LEARNING_RATE = 1e-4   # Lower learning rate for larger model stability
MAX_SEQ_LEN = 512      # Must match the tokenized data length
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_GPUS = torch.cuda.device_count()

def train():
    print(f"Starting Training on {DEVICE}...")
    print(f"Number of GPUs available: {NUM_GPUS}")
    
    if NUM_GPUS > 1:
        for i in range(NUM_GPUS):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f}GB)")
    print()

    #DATA PREPROCESSING 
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

    # ==========================================================================
    # FILE CONNECTION: vocab.txt
    # The Tokenizer acts as the dictionary.
    # OPTION A: Use Juhith's custom vocab file (Uncomment line below)
    tokenizer = BertTokenizer("tokenizer/vocab.txt") 
    # OPTION B: Use standard BERT vocab (Fallback)
    # tokenizer = BertTokenizer.from_pretrained("bert-base-uncased") 
    # ==========================================================================
    
    # DYNAMIC DATA COLLATOR
    # This handles the "Dynamic Masking" (15% random masking) automatically per batch
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    
    # The DataLoader feeds the pipeline efficiently
    train_loader = DataLoader(
        tokenized_datasets["train"], 
        shuffle=True, 
        batch_size=BATCH_SIZE, 
        collate_fn=data_collator,
        num_workers=4,
        pin_memory=True
    )

    # Validation DataLoader
    val_loader = DataLoader(
        tokenized_datasets["validation"],
        shuffle=False,
        batch_size=BATCH_SIZE,
        collate_fn=data_collator,
        num_workers=4,
        pin_memory=True
    )

    #MODEL INITIALIZATION
    print("Initializing ModernBERT (40M params)...")
    
    # Define the Blueprint Config
    config = BERTConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=384,    # Scaled down for ~40M params
        num_layers=12,      # 12 Layers
        num_heads=6,        # 6 Attention Heads
        max_seq_len=MAX_SEQ_LEN,
        rope=True,          # Enable Rotary Embeddings (uses rope.py)
        dropout=0.1         # Lower dropout for smaller model
    )
    

    # INSTANTIATING THE ENGINE
    # This line builds the actual robot using Farhan's 'model.py'.
    model = BERTForMaskedLM(config).to(DEVICE)
    
    # Enable DataParallel for multi-GPU training
    if NUM_GPUS > 1:
        # Explicitly specify all GPU device IDs
        model = torch.nn.DataParallel(model, device_ids=list(range(NUM_GPUS)))
        print(f"ModernBERT Model Initialized on {NUM_GPUS} GPUs with DataParallel.")
        print(f"Device IDs: {list(range(NUM_GPUS))}")
        print(f"Batch size {BATCH_SIZE} will be split as {BATCH_SIZE // NUM_GPUS} per GPU.")
    else:
        print("ModernBERT Model Initialized.")

    # --- 3. TRAINING LOOP (The Factory Floor) ---
    # Get model parameters for optimizer (handle DataParallel)
    model_for_optim = model.module if isinstance(model, torch.nn.DataParallel) else model
    optimizer = AdamW(model_for_optim.parameters(), lr=LEARNING_RATE)
    
    # Learning Rate Scheduler
    # OneCycleLR automatically handles warmup and decay of LR
    total_steps = len(train_loader) * EPOCHS

    scaler = GradScaler(device=DEVICE)
    
    scheduler = OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,       # Max LR to reach
        total_steps=total_steps,    # Total training steps
        pct_start=0.1,              # 10% of steps used for Warmup
        anneal_strategy='cos',      # Cosine annealing
        final_div_factor=1000.0     # Min LR = Initial LR / 1000
    )
    
    # Initialize logging dictionary
    training_log = {
        "config": {
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "max_seq_len": MAX_SEQ_LEN,
            "hidden_size": config.hidden_size,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "device": DEVICE,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        },
        "epochs": []
    }
    
    # Switch to save best model on validation accuracy
    best_val_acc = 0.0
    patience_counter = 0
    PATIENCE = 10
    
    for epoch in range(EPOCHS):
        # TRAINING PHASE
        model.train()
        loop = tqdm(train_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        total_train_loss = 0
        total_correct = 0
        total_masked = 0
        
        for batch_idx, batch in enumerate(loop):
            # Push data to GPU (all data goes to GPU 0, DataParallel distributes internally)
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            with autocast(device_type=DEVICE, dtype=torch.float16):
                # FORWARD PASS
                # DataParallel automatically splits batch across GPUs
                outputs = model(input_ids, attention_mask=attention_mask)
                
                # CALCULATE LOSS
                # Compare model prediction vs actual labels
                loss_fct = torch.nn.CrossEntropyLoss()
                loss = loss_fct(outputs.view(-1, config.vocab_size), labels.view(-1))

            # CALCULATE ACCURACY
            predictions = torch.argmax(outputs, dim=-1)
            mask = labels != -100 # Only check masked tokens
            correct = (predictions == labels) & mask
            total_correct += correct.sum().item()
            total_masked += mask.sum().item()

            # BACKWARD PASS (Update weights)
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            # Log GPU memory AFTER first batch (when GPUs are actually being used)
            if epoch == 0 and batch_idx == 0 and NUM_GPUS > 1:
                torch.cuda.synchronize()  # Wait for all GPU operations to complete
                print(f"\n=== GPU Memory Usage AFTER First Batch ===")
                all_gpus_used = True
                for i in range(NUM_GPUS):
                    allocated = torch.cuda.memory_allocated(i) / 1e9
                    total = torch.cuda.get_device_properties(i).total_memory / 1e9
                    print(f"  GPU {i}: {allocated:.2f}GB / {total:.2f}GB")
                    if allocated < 0.1 and i > 0:
                        all_gpus_used = False
                if all_gpus_used:
                    print("  ✓ All GPUs are being utilized!")
                else:
                    print("  ⚠ Warning: Some GPUs may not be utilized properly")
                print("=" * 45 + "\n")

            # Update progress bar
            total_train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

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
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)
                
                with autocast(device_type=DEVICE, dtype=torch.float16):
                    outputs = model(input_ids, attention_mask=attention_mask)
                    loss = loss_fct(outputs.view(-1, config.vocab_size), labels.view(-1))
                
                # Accuracy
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
        
        # Print Epoch Summary
        print(f"Epoch {epoch+1} Complete! Train Loss: {avg_train_loss:.4f} (Acc: {train_accuracy:.2%}) | Val Loss: {avg_val_loss:.4f} (Acc: {val_accuracy:.2%})")
        
        # Save best model
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            patience_counter = 0
            
            # Handle DataParallel model saving
            model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
            torch.save(model_to_save.state_dict(), "best_modernbert.pth")
            print(f"  → New best model saved! (Val Acc: {val_accuracy:.2%})")
            
        else:
            patience_counter += 1
            print(f"  → No improvement. Patience: {patience_counter}/{PATIENCE}")

        # Trigger Early Stopping
        if patience_counter >= PATIENCE:
            print(f"\nEarly Stopping Triggered...")
            print(f"Best Val Accuracy: {best_val_acc:.2%}")
            break

    print("Training Complete!")
    
    # Save the final trained model
    model_to_save = model.module if isinstance(model, torch.nn.DataParallel) else model
    torch.save(model_to_save.state_dict(), "modernbert_final.pth")
    
    # Save training log to JSON
    with open("training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)
    print("Training log saved to training_log.json")

if __name__ == "__main__":
    train()
