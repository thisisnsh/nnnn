# Nishant's Neural Networks Notebook

What I create, I remember. What I consume, I forget. - Naval

## Notebooks

### Perceptron
[`01-perceptron.ipynb`](01-perceptron.ipynb)

The simplest neural network: a single linear layer with a step activation.
It looks at five numbers and says whether they are increasing. There's no
training yet, just a forward pass, to show what weights and a bias do.

### Multi-Layer Perceptron (MLP)
[`02-multi-layer-perceptron.ipynb`](02-multi-layer-perceptron.ipynb)

Two linear layers with a ReLU activation in between. This hidden layer is what
lets a network learn more than straight-line decision boundaries.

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

### N-gram Multi-Layer Perceptron (MLP)
[`06-ngram-multi-layer-perceptron.ipynb`](06-ngram-multi-layer-perceptron.ipynb)

An n-gram language model that predicts the next character from the previous
eight. It introduces character embeddings and mini-batch training, with an MLP
over the concatenated embeddings.

### Recurrent Neural Network (RNN)
[`07-recurrent-neural-network.ipynb`](07-recurrent-neural-network.ipynb)

A recurrent neural network written from scratch. A hidden state carries
context from one character to the next, so the model isn't limited to a fixed
window. This is the first notebook with a reusable training loop and text
generation.

### Long Short-Term Memory (LSTM)
[`08-long-short-term-memory.ipynb`](08-long-short-term-memory.ipynb)

A long short-term memory network written from scratch. Input, forget and
output gates control a separate cell state, which helps the model remember
things for longer than a plain RNN.

### Gated Recurrent Unit (GRU)
[`09-gated-recurrent-unit.ipynb`](09-gated-recurrent-unit.ipynb)

A gated recurrent unit written from scratch: a lighter alternative to the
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

### Decoder Transformer
[`12-decoder-transformer.ipynb`](12-decoder-transformer.ipynb)

A decoder-only transformer, the architecture behind GPT. It stacks blocks of
multi-head attention and a feed-forward network, with residual connections and
layer normalization.

### Byte Pair Encoding (BPE)
[`13-byte-pair-encoding.ipynb`](13-byte-pair-encoding.ipynb)

A byte pair encoding tokenizer written from scratch. It starts from raw
UTF-8 bytes, repeatedly merges the most frequent pair (256 merges here), and
checks that encoding and then decoding gives back the original text.

### Generative Pretrained Transformer (GPT)
[`14-generative-pretrained-transformer.ipynb`](14-generative-pretrained-transformer.ipynb)

A small GPT. It combines the transformer
decoder with the BPE tokenizer, so the model predicts subword tokens instead of
single characters. It adds dropout, and generates text with temperature and
top-k sampling.

### Encoder Transformer
[`15-encoder-transformer.ipynb`](15-encoder-transformer.ipynb)

An encoder-only transformer in the style of BERT. It is the same transformer
as the GPT but without the causal mask, so every token can see the whole
sequence. It is trained with masked-token prediction: 15% of tokens are picked,
and of those 80% become a mask token, 10% become a random token and 10% stay
the same. It reports accuracy on the masked tokens, and fills in a blank in a
prompt.

### Encoder-Decoder Transformer
[`16-encoder-decoder-transformer.ipynb`](16-encoder-decoder-transformer.ipynb)

The original encoder-decoder transformer. The encoder reads the source with no
causal mask, and the decoder attends to its own earlier tokens and, through
cross-attention, to the encoder's output. It learns a toy task with a
checkable answer: reversing a string of random letters. It trains with teacher
forcing, decodes greedily from a begin-of-sequence token, and reports
exact-match accuracy.

### Regex Byte Pair Encoding (Regex BPE)
[`17-regex-byte-pair-encoding.ipynb`](17-regex-byte-pair-encoding.ipynb)

BPE as GPT-2 and GPT-4 tokenizers do it. A regex first splits the text into
chunks (contractions, words, numbers, punctuation, whitespace), and merges
are learned within each chunk, so a token never crosses a word boundary.

### WordPiece Encoding
[`18-wordpiece-encoding.ipynb`](18-wordpiece-encoding.ipynb)

The WordPiece tokenizer used by BERT. Instead of merging the most frequent
pair, it merges the pair with the highest count relative to the counts of its
two parts. Pieces that continue a word start with `##`, encoding takes the
longest matching piece first, and special tokens like `[CLS]`, `[SEP]` and
`[MASK]` are part of the vocabulary.

### Unigram SentencePiece Encoding
[`19-unigram-sentencepiece-encoding.ipynb`](19-unigram-sentencepiece-encoding.ipynb)

A unigram language model tokenizer, as in SentencePiece. Spaces become `▁` so
raw text goes in with no pre-splitting on whitespace. It starts from a large
vocabulary of common substrings, gives each token a probability, finds the
most likely split of each word with the Viterbi algorithm, and shrinks the
vocabulary with expectation-maximization (EM), dropping the tokens whose
removal hurts the likelihood least.

### Bidirectional Encoder Representations from Transformers (BERT)
[`20-bidirectional-encoder-representations-from-transformers.ipynb`](20-bidirectional-encoder-representations-from-transformers.ipynb)

BERT as in the paper. It uses the WordPiece tokenizer, `[CLS]` and `[SEP]`
tokens, segment embeddings for sentence A and sentence B, and a padding mask.
It is pretrained on two tasks at once: masked-token prediction and next
sentence prediction. It uses learning-rate warmup with linear decay. It is then
fine-tuned on a CoLA-style acceptability task, telling a real sentence from the
same words shuffled, with a new classifier on the `[CLS]` output.

### Large Language Model Meta AI (LLaMA)
[`21-large-language-model-meta-ai.ipynb`](21-large-language-model-meta-ai.ipynb)

A small LLaMA, the decoder-only transformer with the changes Meta's models
made to GPT. It normalizes with RMSNorm before each sub-layer, encodes
positions with rotary position embeddings (RoPE) on the queries and keys
instead of learned position embeddings, uses grouped-query attention (GQA)
where several query heads share one key/value head, and replaces the ReLU
feed-forward network with SwiGLU. It trains with AdamW, learning-rate warmup
with cosine decay, and gradient clipping. It generates with a key/value (KV)
cache and checks that the cache produces the same tokens as running without
it.

### DeepSeek and GShard Mixture of Experts (MoE)
[`22-deepseek-gshard-mixture-of-experts.ipynb`](22-deepseek-gshard-mixture-of-experts.ipynb)

A mixture of experts on top of the LLaMA block: the feed-forward network is
replaced by several SwiGLU experts and a router that sends each token to only
a few of them, so the model holds many more parameters than each token uses.
It builds two versions with about the same total and active parameter counts.
GShard has a few full-size experts, sends each token to the top 2, and
renormalizes their gates to sum to 1. DeepSeekMoE splits every expert into
smaller fine-grained experts, so each token is routed to more of them, and
isolates a shared expert that every token always goes through. Both add a
load-balancing loss so the router doesn't send most tokens to the same
experts. It ends by looking at which tokens each DeepSeekMoE expert takes.

### DeepSeek-V3
[`23-deepseek-v3.ipynb`](23-deepseek-v3.ipynb)

A small DeepSeek-V3. Multi-head latent attention (MLA) compresses the keys and
values into one small latent vector shared by all heads, so the key/value
cache stores far less per token. The first block has a dense feed-forward
network and the rest use a mixture of experts, kept balanced mainly by a
routing bias that is adjusted after every step, with only a very small
balancing loss. Multi-token prediction (MTP) adds a module that predicts one
token further ahead. The notebook then uses that module for speculative
decoding: it drafts a token, and the main model checks it on its next pass.

### Sequence to Sequence (Seq2Seq)
[`24-sequence-to-sequence.ipynb`](24-sequence-to-sequence.ipynb)

The original sequence-to-sequence model: one LSTM reads the source sentence,
and its final state is all a second LSTM gets to write the translation. It
translates English sentences into a made-up toy language with its own words
and word order, so every answer can be checked exactly. It trains the same
model with the source reversed and in its original order, to show how much the
paper's reversing trick helps. It also adds beam search, and uses principal
component analysis (PCA) to compare the vectors of sentences that use the same
words in different roles.

### Sequence to Sequence with Attention
[`25-attention-sequence-to-sequence.ipynb`](25-attention-sequence-to-sequence.ipynb)

The first attention model for translation, on the same toy language. A
bidirectional GRU encoder keeps a vector for every source word, and additive
attention lets the decoder look back at all of them for each word it writes.
It is trained next to the same model without attention (RNNsearch and
RNNencdec in the paper), on shorter and longer sentences, and tested on
sentences longer than any in training. It ends with the alignment matrix,
which shows the source words each translated word looked at.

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

<details>
<summary><b>Run on a cloud GPU</b></summary>

The notebooks stay on your computer and only the kernel runs on the GPU, so the
outputs end up in your local files. These steps are for a
[Vast.ai](https://vast.ai) instance with the PyTorch image.

#### 1. Add your SSH key

```
cat ~/.ssh/id_ed25519.pub
```

Add the printed public key to the instance with its key button on Vast.ai.

#### 2. Set up the SSH config

Use the address and port from the instance's SSH command. For a later instance,
edit this entry instead of adding another.

```
cat >> ~/.ssh/config <<'EOF'

Host vast
    HostName <address>
    Port <port>
    User root
    IdentityFile ~/.ssh/id_ed25519
    IdentitiesOnly yes
    ServerAliveInterval 30
EOF
```

#### 3. Generate a token

The Jupyter server uses it as a password. Run the next step in the same terminal,
so that `$TOKEN` is still set.

```
TOKEN=$(openssl rand -hex 16)
echo "http://localhost:8899/?token=$TOKEN"
```

#### 4. Set up the server

Send the code from the repo folder, since the kernel imports `modules/` on the
instance, and install the one package the image doesn't have. Then start the
server. After changing `modules/`, run the `rsync` line again and restart the
kernel.

```
ssh vast "mkdir -p /workspace/nnnn/checkpoints"
rsync -az --exclude __pycache__ modules inputs-* vast:/workspace/nnnn/
ssh vast "uv pip install --python /venv/main/bin/python regex"
ssh vast "setsid nohup /usr/local/bin/jupyter-server --allow-root --ip=127.0.0.1 --port=8899 --ServerApp.root_dir=/workspace/nnnn --IdentityProvider.token=$TOKEN > /tmp/jupyter.log 2>&1 < /dev/null &"
```

Open a tunnel to the server and leave it running. It reconnects if the
connection drops.

```
while true; do ssh -N -o ExitOnForwardFailure=yes -L 8899:localhost:8899 vast; sleep 2; done
```

#### 5. Select the kernel in the IDE

Open the local notebook in VS Code or Cursor, choose Select Kernel > Existing
Jupyter Server, and enter the address printed in step 3.

#### 6. Copy the checkpoints back

Checkpoints are saved on the instance, and destroying it deletes them. This
copies them to `checkpoints/`, replacing a local file only if the instance has a
newer one. It never deletes local files.

```
rsync -azu --partial vast:/workspace/nnnn/checkpoints .
```

</details>

## Shared code

Each notebook writes out the code it introduces. When a later notebook reuses
that code, a copy lives in `modules/`, and the later notebook imports it:

```python
from modules import attention

attention.MultiHeadAttention(...)
```

The notebook cell that a module copies is marked with a comment like
`# available for reuse in modules.attention`. The module copy can grow past
the notebook version (e.g. `Attention` in `modules/attention.py` adds `causal`
and `dropout`). Code that no later notebook reuses stays in its notebook only.

## Checkpoints

Notebooks that train larger models save them to `checkpoints/`, along with the
vocabulary and the model config. The folder is git-ignored, so run a
notebook's training cells once before the cells that load its checkpoint.

## Devices

Notebooks that use an accelerator pick one with `devices.get_device()` from
`modules/`: CUDA if available, then Apple's MPS, then the CPU. Some run on the
CPU on purpose when it is faster for that model, with a comment saying why.

## Formatting

```
black *.ipynb modules
isort *.ipynb modules
```
