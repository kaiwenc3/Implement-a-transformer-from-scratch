import torch
import torch.nn as nn
import math
from FeedForwardNeuralNetwork import FeedForwardNeuralNetwork
from MultiHeadAttention import MultiHeadAttention

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, n_ff, dropout=0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cros_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffnn = FeedForwardNeuralNetwork(d_model, n_ff, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, target, memory, target_mask=None, memory_mask=None):
        out,_ = self.self_attn(target, target, target, target_mask)
        out,_ = self.cros_attn(out, memory, memory, memory_mask)
        out = self.ffnn(out)
        return out
