import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()

        pe = torch.zeros(max_len, d_model)

        self.position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1);

        self.div_term = torch.exp(torch.arange(0, d_model, 2).float()*(-math.log(10000.0)/d_model))

        # select all rows, chosen columns
        pe[:,0::2] = torch.sin(self.position*self.div_term)
        pe[:,1::2] = torch.cos(self.position*self.div_term)

        pe = pe.unsqueeze(0)

        self.register_buffer('pe', pe)

    def forward(self, X):
        # X: input, the X.shape(batch_size, seq_len, d_model)
        seq_len = X.size(1)
        return X + self.pe[:,:seq_len,:]