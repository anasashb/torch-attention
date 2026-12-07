[![python](https://img.shields.io/badge/Python-3.11-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

# ADLERS

**Attention for Deep Learning: Efficient, Readable & Standardized**

Unified attention mechanisms for PyTorch across NLP, vision, and time series.

## Usage

```python
import torch

from adlers import (
    CrossCovarianceAttention,
    LinearAttention,
    LocalAttention1d,
    LocalAttention2d,
    ProbSparseAttention,
    ScaledDotProductAttention,
)

query = torch.randn(2, 4, 16, 32)
key = torch.randn(2, 4, 16, 32)
value = torch.randn(2, 4, 16, 32)

attention = ScaledDotProductAttention(backend="sdpa")
output = attention(query=query, key=key, value=value)

print(output.shape)
```

Use `backend="einsum"` for the explicit einsum implementation, or
`backend="sdpa"` to delegate to PyTorch's optimized scaled dot-product
attention implementation.

### ProbSparse attention

`ProbSparseAttention` implements
[Informer's ProbSparse attention](https://arxiv.org/abs/2012.07436).

```python
attention = ProbSparseAttention(is_causal=True)
output = attention(query=query, key=key, value=value)
```

Custom attention masks and nonzero dropout are not currently supported, because
the original implementation does not support them.

### Linear attention

`LinearAttention` implements the mechanism from
[*Transformers are RNNs*](https://proceedings.mlr.press/v119/katharopoulos20a.html).

```python
attention = LinearAttention(is_causal=False)
output = attention(query=query, key=key, value=value)
```

Set `is_causal=True` for causal Linear Attention. Non-causal attention allows
different query and key lengths, while causal attention requires query, key,
and value lengths to match.

Only compact boolean key-padding masks shaped
`[batch_size, 1, 1, num_keys]` are supported. Pairwise attention masks,
nonzero dropout, and attention-score output are not supported. The causal
implementation currently requires `torch.float32`.

### Cross-covariance attention

`CrossCovarianceAttention` implements
[XCiT's Cross-Covariance Attention](https://arxiv.org/abs/2106.09681v2).

```python
attention = CrossCovarianceAttention()
output = attention(query=query, key=key, value=value)
```

The head count is inferred from the first input. Pass a defined `num_heads`
value to configure it explicitly. Per-head temperatures are learned by default;
set `learnable_temperature=False` to use fixed temperatures of `1.0`.

Query, key, and value sequence lengths and head dimensions must match.
Causal masking and custom attention masks are not supported.

### Local attention

`LocalAttention1d` and `LocalAttention2d` implement
[Image Transformer's local attention](https://arxiv.org/abs/1802.05751v3).

```python
attention = LocalAttention1d(block_length=4, is_causal=True)
output = attention(query=query, key=key, value=value)

attention = LocalAttention2d(
    grid_shape=(4, 4), query_shape=(2, 2), memory_flange=(1, 1)
)
output = attention(query=query, key=key, value=value)
```

Set `is_causal=True` for causal local attention. For `LocalAttention2d`,
`grid_shape` is the height and width of the image the sequence was flattened
from.

Query, key, and value sequence lengths must match. Custom attention masks are
not supported.

## Supported Tensor and mask shapes

`ScaledDotProductAttention` expects query, key, and value tensors with the
attention heads already split:

```text
query: [batch_size, num_heads, num_queries, head_dim]
key:   [batch_size, num_heads, num_keys, head_dim]
value: [batch_size, num_heads, num_keys, value_head_dim]
```

The query and key lengths can differ, so the same module works for both
self-attention and cross-attention. But key and value lengths must match. Batch
size and head count must match across all three tensors. Query and key head
dimensions must match; the value head dimension may differ.

For now, attention masks must use `torch.bool`. `True` marks a position that
should be masked out, while `False` marks a position that can be attended to.
The supported mask shapes are:

- `[num_queries, num_keys]`
- `[batch_size, num_queries, num_keys]`
- `[batch_size, 1, num_queries, num_keys]`
- `[batch_size, num_heads, num_queries, num_keys]`

The smaller forms broadcast across batches or heads. When `is_causal=True`, a
supplied mask is applied together with the causal mask. If every key is masked
for a query, its output is zero.

## Project status

ADLERS is in a very early stage. I'm just trying to build the attention mechanism
library I wish existed while I was working on my thesis, one that had readable
implementations, consistent APIs, and readily available benchmarks with optimized
PyTorch kernels.

*Notes*:

- A `MultiHeadAttention`-style class is not yet implemented for this project, and
will probably be added once we have a decent collection of attention mechanisms.
- I'll add support for float masks later on.
