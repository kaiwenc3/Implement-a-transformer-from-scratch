import torch
import torch.nn as nn # nn stands for neural network
import math

# nn.Module is superclass, SelfAttention is subclass
class SelfAttention(nn.Module):
    # self is current created object, arg is the arg input
    def __init__(self, dropout=0.1):
        # if not write this, it will inherit Module directly,
        # if you write __init__, it will cover superclass __init__, so we need to
        # use super().__init__ to reload the __init__ from superclass
        super().__init__()
        ''' 
        During training, dropout randomly disables some neurons temporarily. 
        This forces the model not to rely too heavily on a small, 
        fixed group of neurons working together, which helps reduce overfitting.
        '''

        self.dropout = nn.Dropout(dropout)  

        # switch the score to probability distribute, start in the last dimension
        self.softmax = nn.Softmax(dim=-1) 

    def forward_propagation(self, Q, K, V, mask=None):
        '''
        X is a three dimension tensor including batch, seq_len and d_model.
        batch is the number of sequences processed together
        seq_len stands for the number of tokens in each batch, 
        d_model is what is the dimension of each token vector

        Q, query vector. Its dimension including: batch, heads, seq_len_q, d_k
        K, key vector. Its dimension including: batch, heads, seq_len_k, d_k
        Q, queue vector. Its dimension including: batch, heads, seq_len_v, d_v

        mask is tell the model which position need to be ignored
        '''

        # the last dimension of Q is query vector's dimension, representing we need to do scaling
        # for each query vector
        d_k = Q.size(-1)

        '''
        torch.matmul default only multiple last two dimension because other dimension
        only represent index of last two dimension's matrix

        batch, heads, seq_len_q, d_k * batch, heads, d_k, seq_len_k = 
        batch, heads, seq_len_q, seq_len_k 
        '''
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)

        # last dimension is along seq_len_k, softmax per token vector
        attn = self.softmax(scores)

        # every value in the token vector has 10 percent set to 0 in training process
        # then other value will be scaled, not sure the sum of value equal to 1
        attn = self.dropout(attn)

        # batch, heads, seq_len_q, seq_len_k * batch, heads, seq_len_v, d_v
        # = batch, heads, seq_len_k, d_v
        out = torch.matmul(scores, V)
        return out, attn

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()

        assert d_model % n_heads == 0
        self.d_k = d_model // n_heads
        self.n_heads = n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.fc = nn.Linear(d_model, d_model)

        self.attention = SelfAttention(dropout)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward_propagation(self, q, k, v, mask=None):
        batch_size = q.size(0)

        Q = self.W_q(q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)


        out, attn = self.attention(Q, K, V, mask)

        out = out.transpose(1, 2).contiguous().view(batch_size, -1, self.n_heads * self.d_k)
        out = self.fc(out)
        out = self.dropout(out)
        return self.norm(out + q), attn

