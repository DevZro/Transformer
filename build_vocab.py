from tokenizer import Tokenizer

tokenizer = Tokenizer(text_path="data/original/tiny_shakespeare.txt")
tokenizer.save_vocab("utils/vocab.json")
print("✅ Vocab built and saved!")