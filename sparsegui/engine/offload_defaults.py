"""Default sizes of the KV offload slot buffer (kept apart so importing them needs no triton)."""

DEFAULT_CAND = 16384      # candidate rows per layer prefetched at the first token of a reply
DEFAULT_WS_ROWS = 8192    # working-set rows per layer for on-demand reads
