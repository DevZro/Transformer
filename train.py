import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tokenizer import tokenize, detokenize
from tokenizer import text
from models.decoder import Decoder

device = 'cuda' if torch.cuda.is_available() else 'cpu'

batch_size = 6
context_length = 16

train_data = torch.tensor(tokenize(text[:int(0.9*len(text))]))
val_data = torch.tensor(tokenize(text[int(0.9*len(text)):]))

def generate_minibatch(dataset="train"):
    data = train_data if dataset  == "train" else val_data
    xi = torch.randint(data.shape[0] - context_length, size=(batch_size,))
    X = torch.stack([data[i : i + context_length] for i in xi])
    y = torch.stack([data[i + 1 : i + context_length + 1] for i in xi])

    return X, y

@torch.no_grad
def compute_loss( model, dataset="train"):
    total = 0
    model.eval()
    for i in range(100):
        X, y = generate_minibatch(dataset)
        X, y = X.to(device), y.to(device)

        pred = model(X)
        B, T, C = pred.shape
        loss = loss_fn(pred.view(B*T, C), y.view(B*T))
        total += loss.item()
    return total/100

william = Decoder().to(device)

learning_rate = 1e-3

loss_fn = nn.CrossEntropyLoss()
optimizer = optim.AdamW(william.parameters(), lr=learning_rate)

print(f"Training Loss: {compute_loss(william)}, Validation Loss: {compute_loss(william, 'valid')}") 

with open("before.txt", "w") as file:
    file.write(detokenize(william.generate(torch.zeros(1, dtype=torch.long, device=device), 1000).tolist()))

william.train()
for step in range(50000):
    X, y = generate_minibatch("train")
    X, y = X.to(device), y.to(device)

    pred = william(X)

    B, T, C = pred.shape
    loss = loss_fn(pred.view(B*T, C), y.view(B*T))

    optimizer.zero_grad()
    loss.backward()

    optimizer.step()
    if (step % 1000) == 999:
        print(f"Training Loss: {compute_loss(william)}, Validation Loss: {compute_loss(william, 'valid')}") 
        william.train()

with open("after.txt", "w") as file:
    file.write(detokenize(william.generate(torch.zeros(1, dtype=torch.long, device=device), 1000).tolist()))