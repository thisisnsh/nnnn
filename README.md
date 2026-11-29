# Nishant's Neural Networks Notebook

Learn neural networks practically with Nishant.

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
that code, it lives in a `.py` file with the same name as the notebook it came
from (e.g. `11-self-attention.py`), and the later notebook imports it:

```python
from importlib import import_module

attention = import_module("11-self-attention")
attention.SelfAttention(...)
```

`import_module` is needed because module names that start with a digit or
contain `-` can't be used with a plain `import`. If you change a definition in
a notebook, change the matching `.py` too.
