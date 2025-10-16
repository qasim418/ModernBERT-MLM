import torch
import torch.nn as nn

# Define SwiGLU
class SwiGLU(nn.Module):
    def __init__(self, hidden_size, intermediate_size, output_dim, bias=False):
        super().__init__()

        # Gate projection (for Swish activation)
        self.W = nn.Linear(hidden_size, intermediate_size, bias=bias)
        
        # Value projection
        self.V = nn.Linear(hidden_size, intermediate_size, bias=bias)
        
        # Output projection
        self.W_out = nn.Linear(intermediate_size, output_dim, bias=bias)