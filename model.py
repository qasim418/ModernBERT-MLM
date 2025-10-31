from transformers import PretrainedConfig
import torch
import torch.nn as nn
from rope import precompute_rope, RoPE
from torch.nn.functional import scaled_dot_product_attention
from swiglu import SwiGLU

# Define BERTConfig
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
            mask_token_id: int = 103,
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
        self.mask_token_id = mask_token_id
        self.kwargs = kwargs

# Define Encoder
class EncoderBlock(nn.Module):
    def __init__(self, config: BERTConfig):
        super().__init__()

        self.config = config

        self.W_query = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
        self.W_key = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
        self.W_value = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
        self.W_out = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)
        self.dropout = nn.Dropout(self.config.dropout)

        # Precompute RoPE parameters
        cos, sin = precompute_rope(self.config.dim_head, max_seq_len=self.config.max_seq_len)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

        # Define SwiGLU parameters
        intermediate_size = int(2 * self.config.intermediate_size / 3)
        intermediate_size = 8 * ((intermediate_size + 8 - 1) // 8)
        self.ffn = SwiGLU(self.config.hidden_size, intermediate_size, self.config.hidden_size, bias=False)

        self.attn_norm = nn.RMSNorm(self.config.hidden_size, eps=self.config.norm_eps)
        self.ffn_norm = nn.RMSNorm(self.config.hidden_size, eps=self.config.norm_eps)

    def forward(self, x, attn_mask=None):
        batch_size, num_tokens, hidden_size = x.shape

        # Pre-normalization and residual connection
        residual = x
        x = self.attn_norm(x)

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(batch_size, num_tokens, self.config.num_heads, self.config.dim_head)
        values = values.view(batch_size, num_tokens, self.config.num_heads, self.config.dim_head)
        queries = queries.view(batch_size, num_tokens, self.config.num_heads, self.config.dim_head)

        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)

        # Apply RoPE
        if self.config.rope:
            keys = RoPE(keys, self.cos, self.sin)
            queries = RoPE(queries, self.cos, self.sin)

        # Calculate self-attention
        attn_output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=attn_mask,
            dropout_p=self.config.dropout if self.training else 0.0,
        )

        # Transpose back and reshape
        # (batch_size, num_heads, num_tokens, dim_head) -> (batch_size, num_tokens, num_heads, dim_head)
        attn_output = attn_output.transpose(1, 2).contiguous()

        # Combine heads
        # (batch_size, num_tokens, num_heads, dim_head) -> (batch_size, num_tokens, hidden_size)
        attn_output = attn_output.view(batch_size, num_tokens, hidden_size)

        # Output projection
        attn_output = self.W_out(attn_output)
        attn_output = self.dropout(attn_output)

        x = residual + attn_output

        residual = x
        x = self.ffn_norm(x)

        # Apply SwiGLU feed-forward network
        x = self.ffn(x)
        x = self.dropout(x)

        x = residual + x

        return x

# Define transformer model
class BERTModel(nn.Module):
    def __init__(self, config: BERTConfig):
        super().__init__()

        self.config = config

        self.token_embed = nn.Embedding(self.config.vocab_size, self.config.hidden_size)
        self.dropout = nn.Dropout(self.config.dropout)

        # Encoder blocks
        self.layers = nn.ModuleList([EncoderBlock(config) for _ in range(self.config.num_layers)])

        self.rms_norm = nn.RMSNorm(self.config.hidden_size, eps=self.config.norm_eps)

    def convert_attn_mask(self, attention_mask=None):
        # pad_mask shape: (batch_size, num_tokens) where True = padding
        # Need shape: (batch_size, 1, 1, num_tokens) or (batch_size, num_heads, num_tokens_q, num_tokens_k)
        # This shape is similar to attention score shape
        attn_mask = attention_mask.unsqueeze(1).unsqueeze(2)

        # Invert mask for scaled_dot_product_attention
        # In bidirectional encoders, padding needs to be masked out
        # scaled_dot_product_attention expects False/0 for positions to pad
        # So we need to invert if pad_mask is True
        attn_mask = attn_mask.to(dtype=torch.bool)

        return attn_mask

    def forward(self, x, attention_mask=None):
        # Embed tokens
        x = self.token_embed(x)
        x = self.dropout(x)

        # Prepare attention mask once
        attn_mask = None
        if attention_mask is not None:
            attn_mask = self.convert_attn_mask(attention_mask)

        # Pass through all encoder blocks
        for layer in self.layers:
            x = layer(x, attn_mask)

        x = self.rms_norm(x)
        return x

# Define MLM head for BERT
class BERTForMaskedLM(nn.Module):
    def __init__(self, config: BERTConfig):
        super().__init__()
        self.config = config

        # Encoder
        self.bert = BERTModel(config)

        # MLM prediction head
        self.mlm_head = nn.Linear(config.hidden_size, config.vocab_size)

    def forward(self, x, attention_mask=None, labels=None):
        # Get encoder output
        hidden_state = self.bert(x, attention_mask)

        # Predict tokens at all masked positions
        # (batch_size, seq_len, vocab_size)
        logits = self.mlm_head(hidden_state)

        return logits
