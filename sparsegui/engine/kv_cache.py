"""Preallocated (static) KV cache with an optional Indexer key buffer."""

from __future__ import annotations

import torch
from transformers.cache_utils import Cache, DynamicLayer


def _text_config(config):
    return config.get_text_config(decoder=True) if hasattr(config, "get_text_config") else config


class StaticKVLayer(DynamicLayer):
    """One decoder layer's preallocated K / V (+ optional Indexer keys).

    Subclasses ``DynamicLayer`` so everything transformers derives from a layer (mask
    sizes, ``is_sliding``, ``is_croppable``) behaves as for the dynamic cache; only the
    storage differs. Batch size 1 is the intended use.
    """

    def __init__(self, capacity: int, *, num_heads: int | None = None,
                 head_dim: int | None = None, v_head_dim: int | None = None,
                 dtype: torch.dtype | None = None, device=None, batch: int = 1,
                 indexer_dim: int | None = None, indexer_dtype: torch.dtype | None = None):
        super().__init__()
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.batch = int(batch)
        self.indexer_dim = indexer_dim
        self.indexer_dtype = indexer_dtype
        self.length = 0
        self.indexer_length = 0
        self.kbuf = self.vbuf = self.ibuf = None
        self.seq_len = None
        if num_heads is not None:
            if head_dim is None or dtype is None:
                raise ValueError("eager allocation needs num_heads, head_dim and dtype")
            self.allocate(num_heads, head_dim, v_head_dim or head_dim, dtype, device)

    # ------------------------------------------------------------------ alloc
    def allocate(self, num_heads: int, head_dim: int, v_head_dim: int,
                 dtype: torch.dtype, device) -> None:
        if self.kbuf is not None:
            raise RuntimeError("StaticKVLayer already allocated")
        b, c = self.batch, self.capacity
        self.dtype = dtype
        self.kbuf = torch.empty(b, num_heads, c, head_dim, dtype=dtype, device=device)
        self.vbuf = torch.empty(b, num_heads, c, v_head_dim, dtype=dtype, device=device)
        self.device = self.kbuf.device
        if self.indexer_dim is not None:
            self.ibuf = torch.empty(b, c, self.indexer_dim,
                                    dtype=self.indexer_dtype or dtype, device=self.device)
        self.seq_len = torch.zeros((), dtype=torch.long, device=self.device)
        self.is_initialized = True
        self._set_length(0)

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        if key_states.shape[0] != self.batch:
            raise ValueError(f"batch {key_states.shape[0]} != preallocated batch {self.batch}")
        self.allocate(key_states.shape[1], key_states.shape[-1], value_states.shape[-1],
                      key_states.dtype, key_states.device)

    # ------------------------------------------------------------------ state
    def _set_length(self, n: int) -> None:
        self.length = int(n)
        self.keys = self.kbuf[:, :, :self.length]
        self.values = self.vbuf[:, :, :self.length]
        self.seq_len.fill_(self.length)

    @property
    def indexer_keys(self) -> torch.Tensor | None:
        return None if self.ibuf is None else self.ibuf[:, :self.indexer_length]

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.kbuf, self.vbuf, self.ibuf)
                   if t is not None)

    # ------------------------------------------------------------------ writes
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        """Append ``n`` new tokens in place; return views of all filled tokens."""
        if self.kbuf is None:
            self.lazy_initialization(key_states, value_states)
        n = key_states.shape[-2]
        end = self.length + n
        if end > self.capacity:
            raise RuntimeError(
                f"preallocated KV cache is full: {self.length} + {n} > capacity {self.capacity}")
        self.kbuf[:, :, self.length:end].copy_(key_states)
        self.vbuf[:, :, self.length:end].copy_(value_states)
        self._set_length(end)
        return self.keys, self.values

    append = update

    def update_indexer(self, indexer_key_states: torch.Tensor) -> torch.Tensor:
        """Append Indexer keys ``[B, n, d_r]``; return the filled prefix."""
        if self.ibuf is None:
            raise RuntimeError("this cache was built without an Indexer key buffer (indexer_dim)")
        n = indexer_key_states.shape[1]
        end = self.indexer_length + n
        if end > self.capacity:
            raise RuntimeError(
                f"Indexer key cache is full: {self.indexer_length} + {n} > capacity {self.capacity}")
        self.ibuf[:, self.indexer_length:end].copy_(indexer_key_states)
        self.indexer_length = end
        return self.indexer_keys

    # ------------------------------------------------------------------ rewind
    def truncate(self, new_length: int) -> None:
        """Keep the first ``new_length`` tokens (KV and Indexer keys together)."""
        if not 0 <= new_length <= self.length:
            raise ValueError(f"cannot truncate a length-{self.length} cache to {new_length}")
        if self.kbuf is None:
            return
        self._set_length(new_length)
        self.indexer_length = min(self.indexer_length, int(new_length))

    def crop(self, tokens_to_remove: int) -> None:
        """transformers semantics: negative -> drop that many tokens; positive -> keep
        that many (a no-op if it is >= the current length)."""
        if tokens_to_remove < 0:
            self.truncate(max(self.length + tokens_to_remove, 0))
        elif 0 < tokens_to_remove < self.length:
            self.truncate(tokens_to_remove)

    def reset(self) -> None:
        if self.kbuf is not None:
            self.truncate(0)
            self.indexer_length = 0

    # ------------------------------------------------------------------ queries
    def get_seq_length(self) -> int:
        return self.length

    def get_max_length(self) -> int:
        return self.capacity

    # Batch reshuffling would break the fixed addresses.
    def batch_repeat_interleave(self, repeats: int) -> None:
        raise NotImplementedError("StaticKVLayer does not support batch expansion")

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        raise NotImplementedError("StaticKVLayer does not support batch selection")

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError("StaticKVLayer does not support beam search")


class StaticKVCache(Cache):
    """A ``Cache`` of ``StaticKVLayer``s; pass it as ``past_key_values`` to the model."""

    def __init__(self, num_layers: int, capacity: int, *, num_kv_heads: int | None = None,
                 head_dim: int | None = None, dtype: torch.dtype | None = None, device=None,
                 batch: int = 1, indexer_dim: int | None = None,
                 indexer_dtype: torch.dtype | None = None):
        layers = [StaticKVLayer(capacity, num_heads=num_kv_heads, head_dim=head_dim,
                                dtype=dtype, device=device, batch=batch,
                                indexer_dim=indexer_dim, indexer_dtype=indexer_dtype)
                  for _ in range(num_layers)]
        super().__init__(layers=layers)

    @classmethod
    def from_config(cls, config, capacity: int, *, dtype: torch.dtype, device,
                    indexer_dim: int | None = None, batch: int = 1,
                    indexer_dtype: torch.dtype | None = None) -> "StaticKVCache":
        """Allocate everything now from the model's text config (the memory cost is
        visible before the first forward). ``indexer_dtype`` defaults to the KV dtype."""
        tc = _text_config(config)
        head_dim = getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads
        return cls(tc.num_hidden_layers, capacity, num_kv_heads=tc.num_key_value_heads,
                   head_dim=head_dim, dtype=dtype, device=device, batch=batch,
                   indexer_dim=indexer_dim, indexer_dtype=indexer_dtype)

    @property
    def capacity(self) -> int:
        return self.layers[0].capacity

    @property
    def seq_len(self) -> torch.Tensor:
        """Device-side length of layer 0 (all layers agree outside a forward)."""
        return self.layers[0].seq_len

    def truncate(self, new_length: int) -> None:
        for layer in self.layers:
            layer.truncate(min(new_length, layer.length))

    def nbytes(self) -> int:
        return sum(layer.nbytes for layer in self.layers)
