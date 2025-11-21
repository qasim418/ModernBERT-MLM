import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, DataCollatorForLanguageModeling
from datasets import load_dataset
from tqdm import tqdm
import json
from datetime import datetime

from model import BERTConfig, BERTForMaskedLM 

# Configuration Settings (Hyperparameters)
BATCH_SIZE = 16        # Keep small for standard GPUs. Can be turned up in Google Colab
EPOCHS = 10            # Number of times to go through the data
LEARNING_RATE = 5e-4   # How fast the model learns
MAX_SEQ_LEN = 512      # Must match the tokenized data length
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def train():
    print(f"Starting Training on {DEVICE}...")

    #DATA PREPROCESSING 
    print("Loading dataset from local parquet files...")
    data_files = {
        "train": "wikitext2/tokenized/train_tokenized.parquet",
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
    tokenizer = BertTokenizer("vocab.txt") 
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
        collate_fn=data_collator
    )

    # Validation DataLoader
    val_loader = DataLoader(
        tokenized_datasets["validation"],
        shuffle=False,
        batch_size=BATCH_SIZE,
        collate_fn=data_collator
    )

    #MODEL INITIALIZATION
    print("Initializing ModernBERT...")
    
    # Define the Blueprint Config
    config = BERTConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=256,    # Small size for "Micro-BERT"
        num_layers=4,       # Only 4 layers for speed
        num_heads=4,
        max_seq_len=MAX_SEQ_LEN,
        rope=True,          # Enable Rotary Embeddings (uses rope.py)
        dropout=0.1
    )
    

    # INSTANTIATING THE ENGINE
    # This line builds the actual robot using Farhan's 'model.py'.
    model = BERTForMaskedLM(config).to(DEVICE)
    
    print("ModernBERT Model Initialized.")

    # --- 3. TRAINING LOOP (The Factory Floor) ---
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    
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
    
    best_val_loss = float('inf')
    
    for epoch in range(EPOCHS):
        # TRAINING PHASE
        model.train()
        loop = tqdm(train_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Train]")
        total_train_loss = 0
        
        for batch in loop:
            # Push data to GPU
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)

            # FORWARD PASS
            # This runs the data through the SwiGLU and RoPE logic inside the model
            outputs = model(input_ids, attention_mask=attention_mask)
            
            # CALCULATE LOSS
            # Compare model prediction vs actual labels
            loss_fct = torch.nn.CrossEntropyLoss()
            loss = loss_fct(outputs.view(-1, config.vocab_size), labels.view(-1))

            # BACKWARD PASS (Update weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Update progress bar
            total_train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_train_loss = total_train_loss / len(train_loader)
        
        # VALIDATION PHASE
        model.eval()
        total_val_loss = 0
        val_loop = tqdm(val_loader, leave=True, desc=f"Epoch {epoch+1}/{EPOCHS} [Val]")
        
        with torch.no_grad():
            for batch in val_loop:
                input_ids = batch['input_ids'].to(DEVICE)
                attention_mask = batch['attention_mask'].to(DEVICE)
                labels = batch['labels'].to(DEVICE)
                
                outputs = model(input_ids, attention_mask=attention_mask)
                loss = loss_fct(outputs.view(-1, config.vocab_size), labels.view(-1))
                total_val_loss += loss.item()
                val_loop.set_postfix(loss=loss.item())
        
        avg_val_loss = total_val_loss / len(val_loader)
        
        # Log epoch metrics
        epoch_log = {
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "learning_rate": optimizer.param_groups[0]['lr']
        }
        training_log["epochs"].append(epoch_log)
        
        # Print Epoch Summary
        print(f"Epoch {epoch+1} Complete! Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_modernbert.pth")
            print(f"  → New best model saved! (Val Loss: {avg_val_loss:.4f})")

    print("Training Complete!")
    
    # Save the final trained brain
    torch.save(model.state_dict(), "modernbert_final.pth")
    
    # Save training log to JSON
    with open("training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)
    print("Training log saved to training_log.json")

if __name__ == "__main__":
    train()
