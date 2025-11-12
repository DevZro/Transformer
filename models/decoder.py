import torch
import torch.nn as nn
import torch.nn.functional as F

vocab_size = 65 # vocab size from tokenizer.py
n_embed = 64 # Embedding dimensions
n_heads = 4
context_length = 16
n_layers = 3
dropout_p = 0.1

device = 'cuda' if torch.cuda.is_available() else 'cpu'

class Head(nn.Module):
    
    def __init__(self):
        super().__init__()
        head_size = n_embed // n_heads
        self.query = nn.Linear(n_embed, head_size, bias=False)
        self.key = nn.Linear(n_embed, head_size, bias=False)
        self.value = nn.Linear(n_embed, head_size, bias=False)

        self.register_buffer("mask", torch.tril(torch.ones(context_length, context_length, device=device))
)

    def forward(self, x):
        # x has dimension (B, T, E), output has dimension (B, T, H) 
        q = self.query(x) 
        k = self.key(x)
        v = self.value(x)

        head_size = n_embed // n_heads

        weights = (q @ k.transpose(2, 1)) * (head_size**(-0.5))
        weights = (weights).masked_fill(self.mask == 0, - torch.inf)

        weights = F.softmax(weights, dim=-1)

        out = weights @ v # (B, T, T) @ (B, T, H) = (B, T, H)
        return out

class MultiHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.sa_heads = nn.ModuleList([
            Head() for _ in range(n_heads)
        ])
        self.output = nn.Linear(n_embed, n_embed, bias=False)

    def forward(self, x):
        x = torch.cat([head(x) for head in self.sa_heads], dim=-1)
        x = self.output(x)
        return x
    
class AttentionBlock(nn.Module):

    def __init__(self):
        super().__init__()
        self.layernorm = nn.LayerNorm(n_embed)
        self.head = MultiHead()
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x):
        x = x + self.dropout(self.head(self.layernorm(x)))
        return x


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
    
class MLPBlock(nn.Module):

    def __init__(self):
        super().__init__()
        self.layernorm = nn.LayerNorm(n_embed)
        self.mlp = MLP()
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x):
        x = x + self.dropout(self.mlp(self.layernorm(x)))
        return x

class Decoder(nn.Module):

    def __init__(self):
        super().__init__()
        self.vocab_embedding = nn.Embedding(vocab_size, n_embed)
        self.positional_embedding = nn.Embedding(context_length, n_embed)
        self.dropout = nn.Dropout(p=dropout_p)

        blocks = []
        for _ in range(n_layers):
            blocks.append(AttentionBlock())
            blocks.append(MLPBlock())

        self.net = nn.Sequential(*blocks)
        self.unembedding = nn.Linear(n_embed, vocab_size)

    def forward(self, x):
        # x has dimensions (B, T)
        positions = torch.arange(context_length, device=device)
        x = self.dropout(self.vocab_embedding(x) + self.positional_embedding(positions)) # x has dimensions (B, T, E)
        x = self.net(x)   
        x = self.unembedding(x) # x has dimension (B, T, vocab_size)
        return x
    
    def generate(self, x, sequence_length):
        self.eval()
        o_len = x.shape[0]
        a = torch.zeros(1, context_length, dtype=torch.long, device=device)
        a[ 0, : o_len] = x
        for i in range(sequence_length):
            idx = min(context_length, o_len + i)       
            prob = F.softmax(self(a)[0, idx - 1, :], dim=0)
            result = torch.multinomial(prob, 1)
            if (o_len + i) < context_length:
                a[0, o_len + i] = result
            else:
                temp = torch.zeros(1, context_length + 1, dtype=torch.long, device=device)
                temp[:, :-1] = a
                temp[0, -1] = result
                a = temp[:, 1:]
            x = torch.cat((x, result.to(x.device)))
        self.train()
        return x



    
