import torch
import torch.nn as nn # nn stands for neural network
import math
from SelfAttention import SelfAttention

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()

        # it's convient for tensor.view to cut the vector
        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads

        # linear represent the linear layer， y = xW^t + b
        # linear only work in the last dimension
        # default will produce a casual value for each entry in the vector
        # Linear default will produce a d_model * d_model two dimension weight matrix
        # and a vector has d_model as its length, which is bias stands for b
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)

        # out projection layer and full connected layer
        self.fc = nn.Linear(d_model, d_model)

        self.attention = SelfAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    '''
    In easiest self attention, q, k, v equals to X, but in cross-attention,
    k, v from original encoder, q from decoder, they have differnce source,
    so here, q stands for query source, k stands for key source, value stands for
    value source
    '''
    # q.shape = [batch_size, seq_len, d_model]
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # d_model = n_heads × d_k
        # -1 is a special number in view, it stands for inference automatically
        Q = self.W_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)


        out, attn = self.attention(Q, K, V, mask)

        # gather Q,K,V information, keep them in contiguous memory place, tranform to original dimension
        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads * self.d_k)

        # mix all information from different head
        out = self.fc(out)

        # prevent overfit
        out = self.dropout(out)

        # residual connection, help gradience propagation
        # norm layer, scale the vector  and let the traing more steady
        return self.norm(out + q), attn
