import torch
import torch.nn as nn
import torch.nn.functional as F

vocab_size = 65 # vocab size from tokenizer.py
n_embed = 32 # Embedding dimensions
head_size = 16
context_length = 8


class Head(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)
        self.output = nn.Linear(head_size, n_embed, bias=False)

        self.register_buffer("mask", torch.tril(torch.ones(context_length, context_length))
)

    def forward(self, x):
        # x has dimension (B, T, E), output has dimension (B, T, H) 
        q = self.query(x) 
        k = self.key(x)
        v = self.value(x)

        weights = (q @ k.transpose(2, 1)).masked_fill(self.mask == 0, - torch.inf)

        weights = F.softmax(weights, dim=-1)

        out = self.output(weights @ v)
        return out
    
class MLP(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embed, 4*n_embed),
            nn.ReLU(),
            nn.Linear(4*n_embed, n_embed)
            )

    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.vocab_embedding = nn.Embedding(vocab_size, n_embed)
        self.positional_embedding = nn.Embedding(context_length, n_embed)
        self.s_a = Head()
        self.mlp = MLP()
        self.unembedding = nn.Linear(n_embed, vocab_size)

    def forward(self, x):
        # x has dimensions (B, T)
        x = self.vocab_embedding(x) + self.positional_embedding(torch.arange(context_length)) # x has dimensions (B, T, E)
        x = self.s_a(x) # x has dimensions (B, T, E)
        x = self.mlp(x) # x has dimensions (B, T, E)
        x = self.unembedding(x) # x has dimension (B, T, vocab_size)
        return x
    
