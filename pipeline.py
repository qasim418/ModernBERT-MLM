import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import BertTokenizer, DataCollatorForLanguageModeling
from datasets import load_dataset
from tqdm import tqdm

from model import BERTConfig, BERTForMaskedLM 

# Configuration Settings (Hyperparameters)
BATCH_SIZE = 16        # Keep small for standard GPUs. Can be turned up in Google Colab
EPOCHS = 3             # Number of times to go through the data
LEARNING_RATE = 5e-4   # How fast the model learns
MAX_SEQ_LEN = 128      # Shorter sequences = faster training
DEVICE = "A100 GPU" if torch.cuda.is_available() else "cpu"

def train():
    print(f"Starting Training on {DEVICE}...")

    #DATA PREPROCESSING 
    print("Loading dataset...")
    dataset = load_dataset("wikitext", "wikitext-2-v1", split="train[:1%]") 

    # ==========================================================================
    # FILE CONNECTION: vocab.txt
    # The Tokenizer acts as the dictionary.
    # OPTION A: Use Juhith's custom vocab file (Uncomment line below)
    # tokenizer = BertTokenizer("vocab.txt") 
    # OPTION B: Use standard BERT vocab (Fallback)
    # ==========================================================================
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased") 

    # Helper function to process text into numbers
    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=MAX_SEQ_LEN)

    # Apply tokenization
    tokenized_datasets = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    
    # DYNAMIC DATA COLLATOR
    # This handles the "Dynamic Masking" (15% random masking) automatically per batch
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=True, mlm_probability=0.15)
    
    # The DataLoader feeds the pipeline efficiently
    train_loader = DataLoader(
        tokenized_datasets, 
        shuffle=True, 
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
    model.train() # Put model in training mode
    
    for epoch in range(EPOCHS):
        # Create a progress bar
        loop = tqdm(train_loader, leave=True)
        total_loss = 0
        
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
            total_loss += loss.item()
            loop.set_description(f"Epoch {epoch+1}")
            loop.set_postfix(loss=loss.item())

        # Print Epoch Summary
        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1} Complete! Average Loss: {avg_loss:.4f}")

    print("🎉 Training Complete!")
    
    # Save the final trained brain
    torch.save(model.state_dict(), "modernbert_micro.pth")

if __name__ == "__main__":
    train()