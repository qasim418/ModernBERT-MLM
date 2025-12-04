import os
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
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
BATCH_SIZE = 64         # Total batch size (will be divided across GPUs)
EPOCHS = 50             # Initial training run, can extend if validation improves
LEARNING_RATE = 1e-4    # Lower learning rate for larger model stability
MAX_SEQ_LEN = 512       # Must match the tokenized data length
CHECKPOINT_PATH = "training_checkpoint.pth"  # Path to save/load checkpoint

def setup_ddp():
    """Initialize distributed training"""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup_ddp():
    """Clean up distributed training"""
    dist.destroy_process_group()

def is_main_process():
    """Check if this is the main process (rank 0)"""
    return dist.get_rank() == 0

def save_checkpoint(model, optimizer, scheduler, epoch, best_val_acc, training_log):
    """Save training checkpoint"""
    checkpoint = {
        "model_state_dict": model.module.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "epoch": epoch,
        "best_val_acc": best_val_acc,
        "training_log": training_log
    }
    torch.save(checkpoint, CHECKPOINT_PATH)
    if is_main_process():
        print(f"  -> Checkpoint saved at {CHECKPOINT_PATH}")

def load_checkpoint(model, optimizer, scheduler, device):
    """Load training checkpoint if it exists"""
    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.module.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint["best_val_acc"]
        training_log = checkpoint["training_log"]
        if is_main_process():
            print(f"Checkpoint loaded! Resuming from epoch {start_epoch}...")
            print(f"Best validation accuracy so far: {best_val_acc:.2%}\n")
        return start_epoch, best_val_acc, training_log
    else:
        if is_main_process():
            print("No checkpoint found. Starting training from scratch...\n")
        return 0, 0.0, None

def train():
    # Setup DDP
    local_rank = setup_ddp()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    
    # Only print from main process
    if is_main_process():
        print(f"Starting Training with DistributedDataParallel...")
        print(f"World Size (Total GPUs): {world_size}")
        for i in range(world_size):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f}GB)")
        print()

    # Calculate per-GPU batch size
    per_gpu_batch_size = BATCH_SIZE // world_size
    
    if is_main_process():
        print(f"Total Batch Size: {BATCH_SIZE}")
        print(f"Per-GPU Batch Size: {per_gpu_batch_size}")
        print()

    # DATA PREPROCESSING 
    if is_main_process():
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
    
    # DistributedSampler for proper data sharding across GPUs
    train_sampler = DistributedSampler(
        tokenized_datasets["train"],
        num_replicas=world_size,
        rank=local_rank,
        shuffle=True
    )
    
    val_sampler = DistributedSampler(
        tokenized_datasets["validation"],
        num_replicas=world_size,
        rank=local_rank,
        shuffle=False
    )
    
    # DataLoaders with DistributedSampler
    train_loader = DataLoader(
        tokenized_datasets["train"], 
        batch_size=per_gpu_batch_size,
        sampler=train_sampler,
        collate_fn=data_collator,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        tokenized_datasets["validation"],
        batch_size=per_gpu_batch_size,
        sampler=val_sampler,
        collate_fn=data_collator,
        num_workers=4,
        pin_memory=True
    )

    # MODEL INITIALIZATION
    if is_main_process():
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
    
    # Create model and move to correct GPU
    model = BERTForMaskedLM(config).to(device)
    
    # Wrap model with DDP
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    
    if is_main_process():
        print(f"ModernBERT Model Initialized with DDP on {world_size} GPUs.")
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total Parameters: {total_params / 1e6:.1f}M")
        print()

    # Optimizer and Scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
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
    
    # Load checkpoint if available
    start_epoch, best_val_acc, checkpoint_log = load_checkpoint(model, optimizer, scheduler, device)
    
    # Initialize logging dictionary (only on main process)
    if is_main_process():
        if checkpoint_log is not None:
            training_log = checkpoint_log
        else:
            training_log = {
                "config": {
                    "batch_size": BATCH_SIZE,
                    "per_gpu_batch_size": per_gpu_batch_size,
                    "epochs": EPOCHS,
                    "learning_rate": LEARNING_RATE,
                    "max_seq_len": MAX_SEQ_LEN,
                    "hidden_size": config.hidden_size,
                    "num_layers": config.num_layers,
                    "num_heads": config.num_heads,
                    "world_size": world_size,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                },
                "epochs": []
            }
    else:
        training_log = None
    
    patience_counter = 0
    PATIENCE = 10
    loss_fct = torch.nn.CrossEntropyLoss()
    
    for epoch in range(start_epoch, EPOCHS):
        # Set epoch for sampler (important for shuffling)
        train_sampler.set_epoch(epoch)
        
        # TRAINING PHASE
        model.train()
        total_train_loss = 0
        total_correct = 0
        total_masked = 0
        
        if is_main_process():
            loop = tqdm(train_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        else:
            loop = train_loader
        
        for batch_idx, batch in enumerate(loop):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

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
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_train_loss += loss.item()
            
            if is_main_process():
                loop.set_postfix(loss=loss.item())

            # Log GPU memory on first batch - each process reports its own GPU
            if epoch == 0 and batch_idx == 0:
                torch.cuda.synchronize()
                allocated = torch.cuda.memory_allocated(local_rank) / 1e9
                total_mem = torch.cuda.get_device_properties(local_rank).total_memory / 1e9
                
                # Gather memory info from all GPUs
                mem_tensor = torch.tensor([allocated], device=device)
                mem_list = [torch.zeros(1, device=device) for _ in range(world_size)]
                dist.all_gather(mem_list, mem_tensor)
                
                if is_main_process():
                    print(f"\n=== GPU Memory Usage (DDP - Each GPU) ===")
                    for i, mem in enumerate(mem_list):
                        print(f"  GPU {i}: {mem.item():.2f}GB / {total_mem:.2f}GB")
                    print("  All GPUs are being utilized equally with DDP!")
                    print("=" * 45 + "\n")

        # Aggregate metrics across all GPUs
        total_train_loss_tensor = torch.tensor([total_train_loss], device=device)
        total_correct_tensor = torch.tensor([total_correct], device=device)
        total_masked_tensor = torch.tensor([total_masked], device=device)
        
        dist.all_reduce(total_train_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_correct_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_masked_tensor, op=dist.ReduceOp.SUM)
        
        avg_train_loss = total_train_loss_tensor.item() / (len(train_loader) * world_size)
        train_accuracy = total_correct_tensor.item() / total_masked_tensor.item() if total_masked_tensor.item() > 0 else 0
        
        # VALIDATION PHASE
        model.eval()
        total_val_loss = 0
        total_val_correct = 0
        total_val_masked = 0
        
        if is_main_process():
            val_loop = tqdm(val_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]")
        else:
            val_loop = val_loader
        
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
                
                if is_main_process():
                    val_loop.set_postfix(loss=loss.item())
        
        # Aggregate validation metrics
        total_val_loss_tensor = torch.tensor([total_val_loss], device=device)
        total_val_correct_tensor = torch.tensor([total_val_correct], device=device)
        total_val_masked_tensor = torch.tensor([total_val_masked], device=device)
        
        dist.all_reduce(total_val_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_val_correct_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_val_masked_tensor, op=dist.ReduceOp.SUM)
        
        avg_val_loss = total_val_loss_tensor.item() / (len(val_loader) * world_size)
        val_accuracy = total_val_correct_tensor.item() / total_val_masked_tensor.item() if total_val_masked_tensor.item() > 0 else 0
        
        if is_main_process():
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
            
            # Save best model (only from main process)
            if val_accuracy > best_val_acc:
                best_val_acc = val_accuracy
                patience_counter = 0
                torch.save(model.module.state_dict(), "best_modernbert.pth")
                print(f"  -> New best model saved! (Val Acc: {val_accuracy:.2%})")
                # Also save checkpoint for resuming
                save_checkpoint(model, optimizer, scheduler, epoch, best_val_acc, training_log)
            else:
                patience_counter += 1
                print(f"  -> No improvement. Patience: {patience_counter}/{PATIENCE}")
                # Save checkpoint even without improvement (for safety)
                save_checkpoint(model, optimizer, scheduler, epoch, best_val_acc, training_log)

        # Broadcast patience_counter to all processes
        patience_tensor = torch.tensor([patience_counter], device=device)
        dist.broadcast(patience_tensor, src=0)
        patience_counter = patience_tensor.item()

        if patience_counter >= PATIENCE:
            if is_main_process():
                print(f"\nEarly Stopping Triggered...")
                print(f"Best Val Accuracy: {best_val_acc:.2%}")
            break

    if is_main_process():
        print("Training Complete!")
        torch.save(model.module.state_dict(), "modernbert_final.pth")
        
        with open("training_log.json", "w") as f:
            json.dump(training_log, f, indent=2)
        print("Training log saved to training_log.json")
    
    cleanup_ddp()

if __name__ == "__main__":
    train()
