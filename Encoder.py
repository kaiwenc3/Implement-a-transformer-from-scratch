import torch
import torch.nn as nn
import math
from MultiHeadAttention import MultiHeadAttention
from FeedForwardNeuralNetwork import FeedForwardNeuralNetwork
from EncoderLayer import EncoderLayer
from PositionalEncoding import PositionalEncoding

class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, num_layers, d_ff, dropout=0.1, max_len=5000):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        # define how many encoder layers we should pass
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(num_layers)
        ])

    def forward(self, src, src_mask=None):
        out = self.embedding(src) * math.sqrt(self.embedding.embedding_dim)

        out = self.pos_encoding(out)

        for layer in self.layers:
            out = layer.forward(out, src_mask)

        return out