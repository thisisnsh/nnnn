# Nishant's Neural Networks Notebook

What I create, I remember. What I consume, I forget. - Naval

## Notebooks

### Perceptron
[`01-perceptron.ipynb`](01-perceptron.ipynb)

The simplest neural network: a single linear layer with a step activation.
It looks at five numbers and says whether they are increasing. There's no
training yet, just a forward pass, to show what weights and a bias do.

### Multi-Layer Perceptron
[`02-multi-layer-perceptron.ipynb`](02-multi-layer-perceptron.ipynb)

A multi-layer perceptron (MLP): two linear layers with a ReLU activation in
between. This hidden layer is what lets a network learn more than straight-line
decision boundaries.

### Backpropagation
[`03-back-propagation.ipynb`](03-back-propagation.ipynb)

Training the MLP with backpropagation and gradient descent. It uses binary
cross-entropy loss and the AdamW optimizer on a small dataset of increasing and
non-increasing sequences, and prints the gradients as the loss goes down.

### Bigram Counting Model
[`04-bigram-counting-model.ipynb`](04-bigram-counting-model.ipynb)

A first character-level language model, with no neural network at all. It
counts how often each character follows another in Shakespeare, turns the counts
into probabilities, measures negative log-likelihood on train and validation
text, and samples new text.

### Bigram Perceptron
[`05-bigram-perceptron.ipynb`](05-bigram-perceptron.ipynb)

The same bigram language model, now learned by a neural network: one linear
layer over one-hot encoded characters, trained with cross-entropy loss. It
ends up at about the same loss as counting (2.49 vs 2.48 on validation), which
shows that the two approaches learn the same thing.

### N-gram Multi-Layer Perceptron
[`06-ngram-multi-layer-perceptron.ipynb`](06-ngram-multi-layer-perceptron.ipynb)

An n-gram language model that predicts the next character from the previous
eight. It introduces character embeddings and mini-batch training, with an MLP
over the concatenated embeddings.

### Recurrent Neural Network
[`07-recurrent-neural-network.ipynb`](07-recurrent-neural-network.ipynb)

A recurrent neural network (RNN) written from scratch. A hidden state carries
context from one character to the next, so the model isn't limited to a fixed
window. This is the first notebook with a reusable training loop and text
generation.

### Long Short-Term Memory
[`08-long-short-term-memory.ipynb`](08-long-short-term-memory.ipynb)

A long short-term memory (LSTM) network written from scratch. Input, forget and
output gates control a separate cell state, which helps the model remember
things for longer than a plain RNN.

### Gated Recurrent Unit
[`09-gated-recurrent-unit.ipynb`](09-gated-recurrent-unit.ipynb)

A gated recurrent unit (GRU) written from scratch: a lighter alternative to the
LSTM with just a reset gate and an update gate, and no separate cell state.

### Bag of Words
[`10-bag-of-words.ipynb`](10-bag-of-words.ipynb)

A bag-of-words model that predicts the next character from the average of all
earlier ones. It uses a causal mask so the model can't see the future, which
is the step just before attention.

### Self-Attention
[`11-self-attention.ipynb`](11-self-attention.ipynb)

Self-attention from scratch: queries, keys and values, scaled dot-product
attention and a causal mask, plus learned token and position embeddings.
Instead of a plain average, each character learns which earlier characters
matter.

### Transformer Decoder
[`12-transformer-decoder.ipynb`](12-transformer-decoder.ipynb)

A decoder-only transformer, the architecture behind GPT. It stacks blocks of
multi-head attention and a feed-forward network, with residual connections and
layer normalization.

### Byte Pair Encoding
[`13-byte-pair-encoding.ipynb`](13-byte-pair-encoding.ipynb)

A byte pair encoding (BPE) tokenizer written from scratch. It starts from raw
UTF-8 bytes, repeatedly merges the most frequent pair (256 merges here), and
checks that encoding and then decoding gives back the original text.

### Generative Pretrained Transformer
[`14-generative-pretrained-transformer.ipynb`](14-generative-pretrained-transformer.ipynb)

A small generative pretrained transformer (GPT). It combines the transformer
decoder with the BPE tokenizer, so the model predicts subword tokens instead of
single characters. It adds dropout, and generates text with temperature and
top-k sampling.

### Transformer Encoder
[`15-transformer-encoder.ipynb`](15-transformer-encoder.ipynb)

An encoder-only transformer in the style of BERT. It is the same transformer
as the GPT but without the causal mask, so every token can see the whole
sequence. It is trained with masked-token prediction: 15% of tokens are picked,
and of those 80% become a mask token, 10% become a random token and 10% stay
the same. It reports accuracy on the masked tokens, and fills in a blank in a
prompt.

### Coming next
See [`TODO`](TODO).

## Run

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Then open a notebook (e.g. `01-perceptron.ipynb`) in the browser tab that opens.

## Shared code

Each notebook writes out the code it introduces. When a later notebook reuses
that code, a copy lives in `modules/`, and the later notebook imports it:

```python
from modules import attention

attention.MultiHeadAttention(...)
```

The module copy can grow past the notebook version (e.g. `SelfAttention` in
`modules/attention.py` adds `causal` and `dropout`). Code that no later
notebook reuses stays in its notebook only.

## Checkpoints

Notebooks 14 and 15 save the model with the best validation loss to
`checkpoints/<notebook>.pth`, along with the BPE vocabulary and the model
config, and load it back before generating. The folder is git-ignored, so run
the training cell once before the prediction cells.

## Formatting

```
black *.ipynb modules
isort *.ipynb modules
```
