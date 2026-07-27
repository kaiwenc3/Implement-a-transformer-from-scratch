import torch
import torch.nn as nn
import math

class FeedForwardNeuralNetwork(nn.Module):
    def __init__(self, d_model, n_ff, dropout=0.1):
        super().__init__()

        # expand
        self.fc1 = nn.Linear(d_model, n_ff)

        # shrink
        self.fc2 = nn.Linear(n_ff, d_model)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        out = self.fc2(self.dropout(torch.relu(self.fc1(x))))
        return self.norm(out + x)
    