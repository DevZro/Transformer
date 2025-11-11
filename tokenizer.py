with open("tiny_shakespeare.txt", "r") as file:
    text = file.read()


vocab = sorted(list(set(text)))

itoc = {i:c for i,c in enumerate(vocab)} # index to character
ctoi = {c:i for i,c in enumerate(vocab)} # character to index

tokenize = lambda x : [ctoi[c] for c in x]
detokenize = lambda x : "".join(itoc[i] for i in x)

class Tokenizer():
    pass