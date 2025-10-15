from transformers import PretrainedConfig
import torch
import torch.nn as nn

class BERTConfig(PretrainedConfig):
    model_type = "bert"

    def __init__(
            self, 
            vocab_size: int = 30522, 
            hidden_size: int = 256, 
            num_layers: int = 4, 
            num_heads: int = 4, 
            max_seq_len: int = 1024, 
            intermediate_size: int = 768,
            dropout: float = 0, 
            rms_norm: bool = True,
            rope: bool = True,
            norm_eps: float = 1e-06,
            pad_token_id: int = 0,
            flash_attention: bool = True,
            **kwargs,
        ):
        super().__init__(**kwargs)

        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        if hidden_size % num_heads != 0:
            raise ValueError("Hidden size must be divisible by the number of heads.")
        self.dim_head = hidden_size // num_heads
        
        self.max_seq_len = max_seq_len
        self.intermediate_size = intermediate_size
        self.dropout = dropout
        self.rms_norm = rms_norm
        self.rope = rope
        self.norm_eps = norm_eps
        self.pad_token_id = pad_token_id
        self.flash_attention = flash_attention
        self.kwargs = kwargs

class EncoderBlock(nn.Module):
    def __init__(self, config: BERTConfig):
        super().__init__()

        self.config = config