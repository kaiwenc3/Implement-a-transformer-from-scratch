import torch
import torch.nn as nn
import math
from MultiHeadAttention import MultiHeadAttention
from FeedForwardNeuralNetwork import FeedForwardNeuralNetwork

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, n_ff, dropout=0.1):
        super().__init__()

        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffnn = FeedForwardNeuralNetwork(d_model, n_ff, dropout)

    def forward(self, X, X_mask):
        out, _=self.self_attention(X, X, X, X_mask)
        out = self.ffnn(out)

        return out
