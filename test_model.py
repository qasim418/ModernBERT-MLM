import torch
import yaml
from transformers import AutoTokenizer
from model import BERTConfig, BERTForMaskedLM
import torch.nn.functional as F
import os

class TestLanguage:
    def __init__(self, tokenizer="bert-base-uncased"):
        # Load weights path from YAML
        config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")
        if config_path:
            with open(config_path, 'r') as f:
                yaml_config = yaml.safe_load(f)
            weights_path = yaml_config.get('BERT-L')
        
        # Define model config
        model_config = {
            'vocab_size': 30522,
            'hidden_size': 1024,
            'num_layers': 24,
            'num_heads': 16,
            'max_seq_len': 512,
            'intermediate_size': 768,
            'dropout': 0.0,
            'rope': True,
        }
        
        # Create BERTConfig
        self.config = BERTConfig(**model_config)
        
        # Initialize model
        self.model = BERTForMaskedLM(self.config)
        
        # Load weights
        print(f"Loading weights from {weights_path}...")
        state_dict = torch.load(weights_path, map_location='cpu')
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        print(f"Model loaded on {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}\n")
    
    def predict_masked_token(self, text, temperature=1.0, top_k=50):
        # Tokenize
        inputs = self.tokenizer(text, return_tensors='pt', padding=True, truncation=True)
        input_ids = inputs['input_ids'].to(self.device)
        attention_mask = inputs['attention_mask'].to(self.device)
        
        # Find masked positions
        mask_token_id = self.tokenizer.mask_token_id
        masked_positions = (input_ids == mask_token_id).nonzero(as_tuple=True)
        
        if len(masked_positions[0]) == 0:
            return text
        
        # Forward pass
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask=attention_mask)
        
        # Replace each mask with sampled prediction
        result_ids = input_ids.clone()
        for batch_idx, pos_idx in zip(*masked_positions):
            mask_logits = logits[batch_idx, pos_idx]
            
            # Apply temperature scaling
            mask_logits = mask_logits / temperature
            
            # Apply top-k sampling
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(mask_logits, min(top_k, mask_logits.size(-1)))
                # Set all non-top-k logits to -inf
                mask_logits = torch.full_like(mask_logits, float('-inf'))
                mask_logits.scatter_(0, top_k_indices, top_k_logits)
            
            # Sample from the distribution
            probs = F.softmax(mask_logits, dim=-1)
            predicted_id = torch.multinomial(probs, num_samples=1)
            result_ids[batch_idx, pos_idx] = predicted_id
        
        # Decode the result
        result = self.tokenizer.decode(result_ids[0], skip_special_tokens=True)
        return result
    
    def test_model(self, temperature=1.0, top_k=50):
        test_cases = [
            "The capital of France is [MASK].",
            "The [MASK] is shining brightly in the sky.",
            "She works as a [MASK] in the hospital.",
            "The cat sat on the [MASK].",
            "She [MASK] to the store yesterday.",
        ]
        
        for sentence in test_cases:
            result = self.predict_masked_token(sentence, temperature=temperature, top_k=top_k)
            print(f"Input:  {sentence}")
            print(f"Output: {result}\n")

if __name__ == "__main__":    
    test = TestLanguage()
    test.test_model()