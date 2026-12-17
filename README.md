# Nishant's Neural Networks Notebook

What I create, I remember. What I consume, I forget. - Naval

## Notebooks

<details>
<summary><a href="01-perceptron.ipynb">01</a> <b>Perceptron</b></summary>

The simplest neural network: a single linear layer with a step activation.
It looks at five numbers and says whether they are increasing. There's no
training yet, just a forward pass, to show what weights and a bias do.

</details>

<details>
<summary><a href="02-multi-layer-perceptron.ipynb">02</a> <b>Multi-Layer Perceptron (MLP)</b></summary>

Two linear layers with a ReLU activation in between. This hidden layer is what
lets a network learn more than straight-line decision boundaries.

</details>

<details>
<summary><a href="03-back-propagation.ipynb">03</a> <b>Backpropagation</b></summary>

Training the MLP with backpropagation and gradient descent. It uses binary
cross-entropy loss and the AdamW optimizer on a small dataset of increasing and
non-increasing sequences, and prints the gradients as the loss goes down.

</details>

<details>
<summary><a href="04-bigram-counting-model.ipynb">04</a> <b>Bigram Counting Model</b></summary>

A first character-level language model, with no neural network at all. It
counts how often each character follows another in Shakespeare, turns the counts
into probabilities, measures negative log-likelihood on train and validation
text, and samples new text.

</details>

<details>
<summary><a href="05-bigram-perceptron.ipynb">05</a> <b>Bigram Perceptron</b></summary>

The same bigram language model, now learned by a neural network: one linear
layer over one-hot encoded characters, trained with cross-entropy loss. It
ends up at about the same loss as counting (2.49 vs 2.48 on validation), which
shows that the two approaches learn the same thing.

</details>

<details>
<summary><a href="06-ngram-multi-layer-perceptron.ipynb">06</a> <b>N-gram Multi-Layer Perceptron (MLP)</b></summary>

An n-gram language model that predicts the next character from the previous
eight. It introduces character embeddings and mini-batch training, with an MLP
over the concatenated embeddings.

</details>

<details>
<summary><a href="07-recurrent-neural-network.ipynb">07</a> <b>Recurrent Neural Network (RNN)</b></summary>

A recurrent neural network written from scratch. A hidden state carries
context from one character to the next, so the model isn't limited to a fixed
window. This is the first notebook with a reusable training loop and text
generation.

</details>

<details>
<summary><a href="08-long-short-term-memory.ipynb">08</a> <b>Long Short-Term Memory (LSTM)</b></summary>

A long short-term memory network written from scratch. Input, forget and
output gates control a separate cell state, which helps the model remember
things for longer than a plain RNN.

</details>

<details>
<summary><a href="09-gated-recurrent-unit.ipynb">09</a> <b>Gated Recurrent Unit (GRU)</b></summary>

A gated recurrent unit written from scratch: a lighter alternative to the
LSTM with just a reset gate and an update gate, and no separate cell state.

</details>

<details>
<summary><a href="10-bag-of-words.ipynb">10</a> <b>Bag of Words</b></summary>

A bag-of-words model that predicts the next character from the average of all
earlier ones. It uses a causal mask so the model can't see the future, which
is the step just before attention.

</details>

<details>
<summary><a href="11-self-attention.ipynb">11</a> <b>Self-Attention</b></summary>

Self-attention from scratch: queries, keys and values, scaled dot-product
attention and a causal mask, plus learned token and position embeddings.
Instead of a plain average, each character learns which earlier characters
matter.

</details>

<details>
<summary><a href="12-decoder-transformer.ipynb">12</a> <b>Decoder Transformer</b></summary>

A decoder-only transformer, the architecture behind GPT. It stacks blocks of
multi-head attention and a feed-forward network, with residual connections and
layer normalization.

</details>

<details>
<summary><a href="13-byte-pair-encoding.ipynb">13</a> <b>Byte Pair Encoding (BPE)</b></summary>

A byte pair encoding tokenizer written from scratch. It starts from raw
UTF-8 bytes, repeatedly merges the most frequent pair (256 merges here), and
checks that encoding and then decoding gives back the original text.

</details>

<details>
<summary><a href="14-generative-pretrained-transformer.ipynb">14</a> <b>Generative Pretrained Transformer (GPT)</b></summary>

A small GPT. It combines the transformer decoder with the BPE tokenizer, so the
model predicts subword tokens instead of single characters. It adds dropout, and
generates text with temperature and top-k sampling.

</details>

<details>
<summary><a href="15-encoder-transformer.ipynb">15</a> <b>Encoder Transformer</b></summary>

An encoder-only transformer in the style of BERT. It is the same transformer
as the GPT but without the causal mask, so every token can see the whole
sequence. It is trained with masked-token prediction: 15% of tokens are picked,
and of those 80% become a mask token, 10% become a random token and 10% stay
the same. It reports accuracy on the masked tokens, and fills in a blank in a
prompt.

</details>

<details>
<summary><a href="16-encoder-decoder-transformer.ipynb">16</a> <b>Encoder-Decoder Transformer</b></summary>

The original encoder-decoder transformer. The encoder reads the source with no
causal mask, and the decoder attends to its own earlier tokens and, through
cross-attention, to the encoder's output. It learns a toy task with a
checkable answer: reversing a string of random letters. It trains with teacher
forcing, decodes greedily from a begin-of-sequence token, and reports
exact-match accuracy.

</details>

<details>
<summary><a href="17-regex-byte-pair-encoding.ipynb">17</a> <b>Regex Byte Pair Encoding (Regex BPE)</b></summary>

BPE as GPT-2 and GPT-4 tokenizers do it. A regex first splits the text into
chunks (contractions, words, numbers, punctuation, whitespace), and merges
are learned within each chunk, so a token never crosses a word boundary.

</details>

<details>
<summary><a href="18-wordpiece-encoding.ipynb">18</a> <b>WordPiece Encoding</b></summary>

The WordPiece tokenizer used by BERT. Instead of merging the most frequent
pair, it merges the pair with the highest count relative to the counts of its
two parts. Pieces that continue a word start with `##`, encoding takes the
longest matching piece first, and special tokens like `[CLS]`, `[SEP]` and
`[MASK]` are part of the vocabulary.

</details>

<details>
<summary><a href="19-unigram-sentencepiece-encoding.ipynb">19</a> <b>Unigram SentencePiece Encoding</b></summary>

A unigram language model tokenizer, as in SentencePiece. Spaces become `▁` so
raw text goes in with no pre-splitting on whitespace. It starts from a large
vocabulary of common substrings, gives each token a probability, finds the
most likely split of each word with the Viterbi algorithm, and shrinks the
vocabulary with expectation-maximization (EM), dropping the tokens whose
removal hurts the likelihood least.

</details>

<details>
<summary><a href="20-bidirectional-encoder-representations-from-transformers.ipynb">20</a> <b>Bidirectional Encoder Representations from Transformers (BERT)</b></summary>

BERT as in the paper. It uses the WordPiece tokenizer, `[CLS]` and `[SEP]`
tokens, segment embeddings for sentence A and sentence B, and a padding mask.
It is pretrained on two tasks at once: masked-token prediction and next
sentence prediction. It uses learning-rate warmup with linear decay. It is then
fine-tuned on a CoLA-style acceptability task, telling a real sentence from the
same words shuffled, with a new classifier on the `[CLS]` output.

</details>

<details>
<summary><a href="21-large-language-model-meta-ai.ipynb">21</a> <b>Large Language Model Meta AI (LLaMA)</b></summary>

A small LLaMA, the decoder-only transformer with the changes Meta's models
made to GPT. It normalizes with RMSNorm before each sub-layer, encodes
positions with rotary position embeddings (RoPE) on the queries and keys
instead of learned position embeddings, uses grouped-query attention (GQA)
where several query heads share one key/value head, and replaces the ReLU
feed-forward network with SwiGLU. It trains with AdamW, learning-rate warmup
with cosine decay, and gradient clipping. It generates with a key/value (KV)
cache and checks that the cache produces the same tokens as running without
it.

</details>

<details>
<summary><a href="22-deepseek-gshard-mixture-of-experts.ipynb">22</a> <b>DeepSeek and GShard Mixture of Experts (MoE)</b></summary>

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

</details>

<details>
<summary><a href="23-deepseek-v3.ipynb">23</a> <b>DeepSeek-V3</b></summary>

A small DeepSeek-V3. Multi-head latent attention (MLA) compresses the keys and
values into one small latent vector shared by all heads, so the key/value
cache stores far less per token. The first block has a dense feed-forward
network and the rest use a mixture of experts, kept balanced mainly by a
routing bias that is adjusted after every step, with only a very small
balancing loss. Multi-token prediction (MTP) adds a module that predicts one
token further ahead. The notebook then uses that module for speculative
decoding: it drafts a token, and the main model checks it on its next pass.

</details>

<details>
<summary><a href="24-sequence-to-sequence.ipynb">24</a> <b>Sequence to Sequence (Seq2Seq)</b></summary>

The original sequence-to-sequence model: one LSTM reads the source sentence,
and its final state is all a second LSTM gets to write the translation. It
translates English sentences into a made-up toy language with its own words
and word order, so every answer can be checked exactly. It trains the same
model with the source reversed and in its original order, to show how much the
paper's reversing trick helps. It also adds beam search, and uses principal
component analysis (PCA) to compare the vectors of sentences that use the same
words in different roles.

</details>

<details>
<summary><a href="25-attention-sequence-to-sequence.ipynb">25</a> <b>Sequence to Sequence with Attention</b></summary>

The first attention model for translation, on the same toy language. A
bidirectional GRU encoder keeps a vector for every source word, and additive
attention lets the decoder look back at all of them for each word it writes.
It is trained next to the same model without attention (RNNsearch and
RNNencdec in the paper), on shorter and longer sentences, and tested on
sentences longer than any in training. It ends with the alignment matrix,
which shows the source words each translated word looked at.

</details>

<details>
<summary><a href="26-bidirectional-and-auto-regressive-transformers.ipynb">26</a> <b>Bidirectional and Auto-Regressive Transformers (BART)</b></summary>

An encoder-decoder transformer pretrained to repair damaged text. Sentences are
shuffled and whole spans of tokens are replaced by a single mask token (text
infilling). The encoder reads the damaged text in both directions, and the
decoder writes the original back one token at a time. The pretrained model is
then fine-tuned on two tasks: telling a real sentence from the same words
shuffled, using the decoder's final token, and restoring capitals and
punctuation, using beam search. It ends with the paper's own comparison:
pretraining with each kind of noise on its own, against no pretraining.

</details>

<details>
<summary><a href="27-dense-passage-retrieval.ipynb">27</a> <b>Dense Passage Retrieval (DPR)</b></summary>

Finding the passage that answers a question, over made-up people with one
passage of random facts each. It starts with BM25, which scores passages by the
words they share with the question. DPR then uses two encoders that start from
the BERT in notebook 20, one for questions and one for passages, and scores a
pair by the dot product of their `[CLS]` vectors. It trains with the other
passages in the batch and one hard negative from BM25 as wrong answers. Both
are measured by how often the right passage is in the top results, on people
never seen in training, along with a hybrid of the two scores. It ends by
comparing kinds of negatives and batch sizes, as in the paper.

</details>

<details>
<summary><a href="28-retrieval-augmented-generation.ipynb">28</a> <b>Retrieval-Augmented Generation (RAG)</b></summary>

The original RAG: the DPR retriever from notebook 27 finds passages, and the BART
from notebook 26 reads them and writes the answer. The generator and the question
encoder train together from the answers alone, without being told which passage
is right, by summing the answer's probability over all retrieved passages. It
builds both versions from the paper: RAG-Token can use a different passage for
each token, and RAG-Sequence uses one passage for the whole answer. Changing the
facts in the passages then shows that answers come from the passages and not from
the model's memory. It ends by comparing no retrieval, BM25 and a frozen question
encoder.

</details>

<details>
<summary><a href="29-in-context-retrieval-augmented-language-model.ipynb">29</a> <b>In-Context Retrieval-Augmented Language Model (RALM)</b></summary>

Retrieval with no training at all: a passage is placed in front of the text, and
a frozen language model reads it as context. It loads the real GPT-2 weights into
a GPT-2 written from scratch, with its tokenizer, and searches Wikipedia passages
with BM25 on an inverted index, using the most recent tokens as the query. It
measures perplexity with no passage, a random passage and a retrieved one, then
varies the query length, the context window and how often it retrieves. It also
lets GPT-2 itself rerank the passages, and generates text that retrieves again as
it goes. It needs the GPT-2 files (`model.safetensors`, `vocab.json`,
`merges.txt`) in `checkpoints/gpt2/` and the raw WikiText-103 files
(`wiki.train.raw`, `wiki.valid.raw`) in `checkpoints/wikitext-103/`.

</details>

<details>
<summary><a href="30-word2vec.ipynb">30</a> <b>Word2Vec</b></summary>

Learning a vector for every word from the words around it, trained on Wikipedia
text. Words that often appear together are first merged into phrases, like
`new_york`, and very common words are dropped at random (subsampling). The main
model is skip-gram, where the middle word predicts its neighbours, trained with
negative sampling: telling a real neighbour from random noise words. The vectors
are checked with nearest neighbours and with analogies, like "France is to Paris
as Japan is to what". It ends by comparing the main model with continuous bag of
words (CBOW), with hierarchical softmax over a Huffman tree, and with no
subsampling. It needs the raw WikiText-103 file `wiki.train.raw` in
`checkpoints/wikitext-103/`.

</details>

<details>
<summary><a href="31-embeddinggemma.ipynb">31</a> <b>EmbeddingGemma</b></summary>

A small text embedding model built the way EmbeddingGemma is: start from the
encoder of a pretrained encoder-decoder, average its token vectors (mean
pooling), and add two linear layers. Here the encoder-decoder is a small BART,
pretrained on Wikipedia with text infilling and using GPT-2's tokenizer cut
down to its first merges. Each text starts with a task prompt, like
`task: search result | query: `. It trains with a contrastive loss over the
other texts in the batch, a spread-out loss that pushes unrelated texts apart,
and Matryoshka learning, so the first 128, 64 or 32 numbers of a vector still
work on their own. A second stage adds hard negatives found by the first-stage
model. It is tested on articles never seen in training, both on search
(section headings as queries, against BM25) and on finding passages from the
same article. It ends by comparing no hard negatives, the paper's hardness
weight, no Matryoshka, no spread-out loss and a random start. It needs the
GPT-2 tokenizer files in `checkpoints/gpt2/` and the raw WikiText-103 files in
`checkpoints/wikitext-103/`.

</details>

<details>
<summary><a href="32-jeva.ipynb">32</a> <b>JEVA Decision Model</b></summary>

A fast "System 1" decision model, following the JEVA paper, that picks among
options in one forward pass instead of writing an answer. The request
(decision type, question and state) and each option are encoded separately by
GPT-2 with LoRA adapters, so the options never see each other and their order
can't matter. A decision block lets the request attend over the options,
scores each option by a dot product, and a coverage gate gives the probability
that none of them fits. It learns three kinds of decision on Wikipedia
passages: choosing the article a passage comes from, a yes/no question, and a
score for how related two passages are. It ends with the paper's checks:
choosing when the right answer may be missing, shuffling the options, how well
the yes/no confidence matches how often it is right, and choosing among up to
2,048 options whose vectors are computed once and cached. It needs the
GPT-2 files in `checkpoints/gpt2/` and the raw WikiText-103 files in
`checkpoints/wikitext-103/`.

</details>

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

## Checkpoints

Notebooks that train larger models save them to `checkpoints/`, usually along
with the vocabulary and the model config. The folder is git-ignored, so run a
notebook's training cells once before the cells that load its checkpoint. Some
notebooks start from an earlier notebook's checkpoint, so run that one first.

## Formatting

```
black *.ipynb modules
isort *.ipynb modules
```
