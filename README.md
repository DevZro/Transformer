# Transformer

In this project, I implement a decoder style transformer from scratch using pytorch tensor and simple torch layer types. 
The transformer is built from the ground up, implementing self attention head, multi-headed attention, up to sub-blocks and then the final decoder model.
To evaluate the performance of the model class, I trained it on the tiny_shakespeare dataset, using a simple character level tokenizer. 

---

## 🚀 Features
- Fast
- Modular
- Easy to use
- Intuitive

---

## 📁 Project Structure

``` text
project/
├── data/                  # Text data and generated outputs
│   ├── generated/         # Model-generated text files
│   └── original/          # Original datasets
│       └── tiny_shakespeare.txt
│
├── models/                # Model definitions
│   └── decoder.py         # Transformer decoder implementation
│
├── utils/                 # (Utility files - currently empty)
│
├── build_vocab.py         # Script to build and save vocabulary
├── tokenizer.py           # Tokenizer class and text processing
├── train.py               # Main training script
├── requirements.txt       # Dependencies
└── README.md              # Project documentation
```
---

## 🚀 Getting Started

### 1. Build vocab

Run the build_vocab.py script. 
This script need only be run once as it generates the vocab.json file and stores it in the utils folder. 
Running the train.py file presupposes the existence of the vocab.json file in the utils folder so this step cannot be skipped.

---

### 2. Train the Model
After building the vocab, train the model by running:

```python
train.py
```

The script will:

- Load the tiny_shakespeare dataset from data/original/

- Train a decoder based model on the dataset

- Write 2 text files named prior.txt and final.txt to data/generated/

- Save the trained model in the models/ folder as bill.pt

The prior.txt and final.txt files are simple text files of 10,000 generated characters by the model before and after training respectively. The data/generated/ already contains prior.txt and final.txt files corresponding to a model I was able to train.

📌 Important: The current version of the decoder that will train is small enough to be trained on the CPU. You can get better performing models by adjusting n_embed, n_heads, context_length, n_layers, and dropout_p in models/decoder.py as well as batch_size, num_steps and learning_rate in train.py. 
🛑 Adjusting these hyperparameters may result in a model that is too large to train on a CPU so a GPU could be needed in that case.

---

## 🧠 Model Architecture
The model is based on the 2017 [Attention is all you need](https://arxiv.org/pdf/1706.03762) paper by Vaswani et al, but with implementation adjusted to take account of modern advancements.

The decoder is divided into:
- Embedding Section for token and positional embedding.

- Attention Block that implements Layer Normalization and multi-headed self attention.

- MLP Block that implements Layer Normalisation as well as feedforward.

Output from each block have some dropout added before the results as connected back via skip connections

- There is a final Unembedding Section to return the logits.

---

✅ Requirements
- Python 3.8+

- PyTorch 2.x

Install dependencies (with optional CUDA support):

```
pip install -r requirements.txt
```

---
## 🙌 Acknowledgements

- [Attention is all you need](https://arxiv.org/pdf/1706.03762) by Vaswani et al.
- Andrej Karpathy for the inspiration through his own implemtation and guide on [Youtube](https://youtu.be/kCc8FmEb1nY?si=HSrPW-bJT1uXSDH9).
---