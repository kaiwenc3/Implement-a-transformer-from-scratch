import torch
import torch.nn as nn
import math
from PositionalEncoding import PositionalEncoding
from MultiHeadAttention import MultiHeadAttention
from FeedForwardNeuralNetwork import FeedForwardNeuralNetwork
from DecoderLayer import DecoderLayer
from Encoder import Encoder
from Decoder import Decoder

class Transformer(nn.Module):
    def __init__(self, 
                 src_vocab,
                 tgt_vocab,
                 d_model=512,
                 n_heads=8,
                 num_encoder_layers=6,
                 num_decoder_layers=6,
                 d_ff=2048,
                 dropout=0.1,
                 max_len=5000):
        super().__init__()

        self.encoder = Encoder(
            src_vocab, d_model, n_heads, num_encoder_layers, d_ff, dropout, max_len
        )

        self.decoder = Decoder(
            tgt_vocab, d_model, n_heads, num_decoder_layers, d_ff, dropout, max_len
        )
    def forward(self, src, tgt, src_mask=None, tgt_mask=None, memory_mask=None):
        # src_mask to mask pad  CROSS ATTENTION
        memory = self.encoder(src,src_mask)

        # tgt_mask is used to mask the future token. MASK ATTENTION
        out = self.decoder(tgt, memory, tgt_mask, memory_mask)

        return out
    
def generate_mask(size):
    # false: 0, true: 1
    mask = torch.triu(torch.ones(size,size), diagonal=1).bool()

    # reverse the matrix
    return mask==0

src_vocab = 10000
tgt_vocab = 10000
model = Transformer(src_vocab, tgt_vocab)

# every entry is token ID 
src = torch.randint(0, src_vocab, (32, 10))
tgt = torch.randint(0, tgt_vocab, (32, 20))

tgt_mask = generate_mask(tgt.size(1)).to(tgt.device)
out = model(src, tgt, tgt_mask=tgt_mask)

# probability of every tokens
print(out.shape)