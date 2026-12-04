"""SparseGUI: accelerating long-horizon GUI agents with learned sparse attention.

Subpackages: ``indexer`` (the learned Indexer and its training), ``engine`` (inference
engine), ``agent`` (EvoCUA prompts and actions), ``data`` (ProCUA-SFT) and ``serving``
(OpenAI-compatible server).
"""

__version__ = "0.1.0"

# Routed-token budget B: the number of history tokens the Indexer selects per layer
# and decoding query. The resident set and the current turn's tokens are kept on top.
DEFAULT_BUDGET = 2048
