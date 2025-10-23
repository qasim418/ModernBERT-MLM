from transformers import PretrainedConfig
import torch
import torch.nn as nn
from rope import precompute_rope, RoPE
from torch.nn.functional import scaled_dot_product_attention
from swiglu import SwiGLU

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
            rope: bool = True,
            norm_eps: float = 1e-06,
            pad_token_id: int = 0,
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
        self.rope = rope
        self.norm_eps = norm_eps
        self.pad_token_id = pad_token_id
        self.kwargs = kwargs

# Define Encoder
class EncoderBlock(nn.Module):
    def __init__(self, config: BERTConfig):
        super().__init__()

        self.config = config

        self.W_query = nn.Linear(config.hidden_size, config.dim_head, bias=False)
        self.W_key = nn.Linear(config.hidden_size, config.dim_head, bias=False)
        self.W_value = nn.Linear(config.hidden_size, config.dim_head, bias=False)
        self.W_out = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        # Precompute RoPE parameters
        cos, sin = precompute_rope(config.dim_head, max_seq_len=config.max_seq_len)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

        # Define SwiGLU parameters
        intermediate_size = int(2 * config.intermediate_size / 3)
        intermediate_size = 8 * ((intermediate_size + 8 - 1) // 8)
        self.ffn = SwiGLU(config.hidden_size, intermediate_size, config.hidden_size, bias=False)

        self.attn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.norm_eps)

    def forward(self, x, pad_mask):
        batch_size, num_tokens, hidden_size = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(batch_size, num_tokens, self.num_heads, self.head_dim) 
        values = values.view(batch_size, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(batch_size, num_tokens, self.num_heads, self.head_dim)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Apply RoPE
        if self.config.rope:
            keys = RoPE(keys, self.cos, self.sin)
            queries = RoPE(queries, self.cos, self.sin)

        # Calculate self-attention
        attn = scaled_dot_product_attention(
            queries, 
            keys, 
            values, 
            attn_mask=pad_mask,
            dropout_p=self.config.dropout,
        )
