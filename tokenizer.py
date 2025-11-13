import json

class Tokenizer():
    def __init__(self, vocab_path=None, text_path=None):
        if vocab_path:
            self.load_vocab(vocab_path)
        elif text_path:
            self.build_vocab(text_path)
        else:
            raise ValueError("Either vocab_path or text_path must be provided")
        
    def build_vocab(self, path):
        with open(path, "r", encoding="utf-8") as file:
            text = file.read()

        vocab = sorted(list(set(text)))

        self.itoc = {i:c for i,c in enumerate(vocab)} # index to character
        self.ctoi = {c:i for i,c in enumerate(vocab)} # character to index

        self.vocab = vocab

    def save_vocab(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)

    def load_vocab(self, path):
        with open(path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        self.vocab = vocab
        self.ctoi = {c: i for i, c in enumerate(vocab)}
        self.itoc = {i: c for i, c in enumerate(vocab)}
    
    def tokenize(self, text):
        return [self.ctoi[c] for c in text]
    
    def detokenize(self, tokens):
        return "".join(self.itoc[i] for i in tokens)
