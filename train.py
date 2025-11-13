import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tokenizer import Tokenizer
from models.decoder import Decoder, context_length

device = 'cuda' if torch.cuda.is_available() else 'cpu'

batch_size = 6
num_steps = 10000

tokenizer = Tokenizer(vocab_path="utils/vocab.json")

with open("data/original/tiny_shakespeare.txt", "r", encoding="utf-8") as file:
    text = file.read()

train_data = torch.tensor(tokenizer.tokenize(text[:int(0.9*len(text))]))
val_data = torch.tensor(tokenizer.tokenize(text[int(0.9*len(text)):]))

def generate_minibatch(dataset="train"):
    data = train_data if dataset  == "train" else val_data
    xi = torch.randint(data.shape[0] - context_length, size=(batch_size,), device=device)

    X = torch.stack([data[i : i + context_length] for i in xi]).to(device)
    y = torch.stack([data[i + 1 : i + context_length + 1] for i in xi]).to(device)

    return X, y

@torch.no_grad
def compute_loss( model, dataset="train"):
    total = 0
    model.eval()
    for i in range(100):
        X, y = generate_minibatch(dataset)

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

with open("data/generated/prior.txt", "w") as file:
    file.write(tokenizer.detokenize(william.generate(torch.zeros(1, dtype=torch.long, device=device), 10000).tolist()))

william.train()
for step in range(num_steps):
    X, y = generate_minibatch("train")

    pred = william(X)

    B, T, C = pred.shape
    loss = loss_fn(pred.view(B*T, C), y.view(B*T))

    optimizer.zero_grad()
    loss.backward()

    optimizer.step()
    if (step % 1000) == 999:
        print(f"Training Loss: {compute_loss(william)}, Validation Loss: {compute_loss(william, 'valid')}") 
        william.train()

with open("data/generated/final.txt", "w") as file:
    file.write(tokenizer.detokenize(william.generate(torch.zeros(1, dtype=torch.long, device=device), 10000).tolist()))

torch.save(william.state_dict(), "models/bill.pt")