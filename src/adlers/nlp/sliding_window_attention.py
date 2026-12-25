# Adapted from Longformer:
# https://github.com/allenai/longformer/blob/caefee668e39cacdece7dd603a0bebf24df6d8ca/longformer/sliding_chunks.py
# https://github.com/allenai/longformer/blob/caefee668e39cacdece7dd603a0bebf24df6d8ca/longformer/diagonaled_mm_tvm.py
#
# Licensed under the Apache License, Version 2.0.
# This file has been modified for ADLERS.
# See LICENSES/Apache-2.0.txt and NOTICE.

from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

from adlers.shared._attention_base import AttentionBase


# Build outside inference mode, so the cached masks also work in training.
@lru_cache
@torch.inference_mode(mode=False)
@torch.no_grad()
def _get_invalid_locations_mask(
    w: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    diagonals_list = []
    for j in range(-w, 1):
        diagonal_mask = torch.zeros(size=(w,), device="cpu", dtype=torch.uint8)
        diagonal_mask[:-j] = 1
        diagonals_list.append(diagonal_mask)
    mask = torch.stack(tensors=diagonals_list, dim=-1)
    mask = mask[None, None, :, :]

    ending_mask = mask.flip(dims=(2, 3)).bool().to(device=device)
    return mask.bool().to(device=device), ending_mask


def _mask_invalid_locations(
    input_tensor: Tensor,
    w: int,
) -> None:
    beginning_mask, ending_mask = _get_invalid_locations_mask(
        w=w, device=input_tensor.device
    )
    seq_len = input_tensor.size(dim=2)
    beginning_input = input_tensor[:, :, :w, : w + 1]
    beginning_mask = beginning_mask[:, :, :seq_len].expand(
        size=beginning_input.size()
    )
    beginning_input.masked_fill_(mask=beginning_mask, value=-float("inf"))
    ending_input = input_tensor[:, :, -w:, -(w + 1) :]
    ending_mask = ending_mask[:, :, -seq_len:].expand(size=ending_input.size())
    ending_input.masked_fill_(mask=ending_mask, value=-float("inf"))


def _skew(
    x: Tensor, direction: tuple[int, int, int, int], padding_value: float
) -> Tensor:
    """Convert diagonals into columns (or columns into diagonals depending on `direction`"""
    x_padded = F.pad(input=x, pad=direction, value=padding_value)
    x_padded = x_padded.view(
        size=(
            *x_padded.size()[:-2],
            x_padded.size(dim=-1),
            x_padded.size(dim=-2),
        )
    )
    return x_padded


def _skew2(x: Tensor, padding_value: float) -> Tensor:
    """shift every row 1 step to right converting columns into diagonals"""
    # X = B x C x M x L
    B, C, M, L = x.size()
    x = F.pad(
        input=x, pad=(0, M + 1), value=padding_value
    )  # B x C x M x (L+M+1)
    x = x.view(size=(B, C, -1))  # B x C x ML+MM+M
    x = x[:, :, :-M]  # B x C x ML+MM
    x = x.view(size=(B, C, M, M + L))  # B x C, M x L+M
    x = x[:, :, :, :-1]
    return x


def _chunk(x: Tensor, w: int) -> Tensor:
    """convert into overlapping chunkings. Chunk size = 2w, overlap size = w"""

    # non-overlapping chunks of size = 2w
    x = x.view(
        size=(x.size(dim=0), x.size(dim=1) // (w * 2), w * 2, x.size(dim=2))
    )

    # use `as_strided` to make the chunks overlap with an overlap size = w
    chunk_size = list(x.size())
    chunk_size[1] = chunk_size[1] * 2 - 1

    chunk_stride = list(x.stride())
    chunk_stride[1] = chunk_stride[1] // 2
    return x.as_strided(size=chunk_size, stride=chunk_stride)


def _sliding_chunks_matmul_qk(
    query: Tensor, key: Tensor, w: int, padding_value: float
) -> Tensor:
    """Matrix multiplicatio of query x key tensors using with a sliding window attention pattern.
    This implementation splits the input into overlapping chunks of size 2w (e.g. 512 for pretrained Longformer)
    with an overlap of size w"""
    batch_size, num_heads, num_queries, head_dim = query.shape
    _, _, num_keys, _ = key.shape

    chunks_count = num_queries // w - 1

    # group bsz and num_heads dimensions into one, then chunk seqlen into chunks of size w * 2
    query = query.reshape(shape=(batch_size * num_heads, num_queries, head_dim))
    key = key.reshape(shape=(batch_size * num_heads, num_keys, head_dim))

    chunk_query = _chunk(x=query, w=w)
    chunk_key = _chunk(x=key, w=w)

    # matrix multipication
    # bcxd: bsz*num_heads x chunks x 2w x head_dim
    # bcyd: bsz*num_heads x chunks x 2w x head_dim
    # bcxy: bsz*num_heads x chunks x 2w x 2w
    chunk_scores = torch.einsum(
        "bcxd,bcyd->bcxy", (chunk_query, chunk_key)
    )  # multiply

    # convert diagonals into columns
    diagonal_chunk_scores = _skew(
        x=chunk_scores, direction=(0, 0, 0, 1), padding_value=padding_value
    )

    # allocate space for the overall attention matrix where the chunks are compined. The last dimension
    # has (w * 2 + 1) columns. The first (w) columns are the w lower triangles (attention from a word to
    # w previous words). The following column is attention score from each word to itself, then
    # followed by w columns for the upper triangle.

    diagonal_scores = diagonal_chunk_scores.new_empty(
        size=(batch_size * num_heads, chunks_count + 1, w, w * 2 + 1)
    )

    # copy parts from diagonal_chunk_attn into the compined matrix of attentions
    # - copying the main diagonal and the upper triangle
    diagonal_scores[:, :-1, :, w:] = diagonal_chunk_scores[:, :, :w, : w + 1]
    diagonal_scores[:, -1, :, w:] = diagonal_chunk_scores[:, -1, w:, : w + 1]
    # - copying the lower triangle
    diagonal_scores[:, 1:, :, :w] = diagonal_chunk_scores[
        :, :, -(w + 1) : -1, w + 1 :
    ]
    diagonal_scores[:, 0, 1:w, 1:w] = diagonal_chunk_scores[
        :, 0, : w - 1, 1 - w :
    ]

    # separate bsz and num_heads dimensions again
    diagonal_scores = diagonal_scores.view(
        size=(batch_size, num_heads, num_queries, 2 * w + 1)
    )

    _mask_invalid_locations(input_tensor=diagonal_scores, w=w)
    return diagonal_scores


def _sliding_chunks_matmul_pv(
    attn_weights: Tensor, value: Tensor, w: int
) -> Tensor:
    """Same as sliding_chunks_matmul_qk but for prob and value tensors. It is expecting the same output
    format from sliding_chunks_matmul_qk"""
    batch_size, num_heads, num_values, head_dim = value.shape
    chunks_count = num_values // w - 1
    # group bsz and num_heads dimensions into one, then chunk seqlen into chunks of size 2w
    chunk_attn_weights = attn_weights.reshape(
        shape=(batch_size * num_heads, num_values // w, w, 2 * w + 1)
    )

    # group bsz and num_heads dimensions into one
    value = value.reshape(shape=(batch_size * num_heads, num_values, head_dim))

    # pad seqlen with w at the beginning of the sequence and another w at the end
    padded_value = F.pad(input=value, pad=(0, 0, w, w), value=-1)

    # chunk padded_v into chunks of size 3w and an overlap of size w
    chunk_value_size = (
        batch_size * num_heads,
        chunks_count + 1,
        3 * w,
        head_dim,
    )
    chunk_value_stride = padded_value.stride()
    chunk_value_stride = (
        chunk_value_stride[0],
        w * chunk_value_stride[1],
        chunk_value_stride[1],
        chunk_value_stride[2],
    )
    chunk_value = padded_value.as_strided(
        size=chunk_value_size, stride=chunk_value_stride
    )

    skewed_attn_weights = _skew2(x=chunk_attn_weights, padding_value=0)

    context = torch.einsum(
        "bcwd,bcdh->bcwh", (skewed_attn_weights, chunk_value)
    )
    return context.view(size=(batch_size, num_heads, num_values, head_dim))


def _mask_padded_keys(
    scores: Tensor, key_padding_mask: Tensor, num_queries: int, w: int
) -> Tensor:
    """Masks padded keys in the banded scores of unpadded queries."""
    _, _, padded_length, _ = scores.shape
    query_positions = torch.arange(end=padded_length, device=scores.device)
    key_offsets = torch.arange(start=-w, end=w + 1, device=scores.device)
    key_positions = query_positions[:, None] + key_offsets[None, :]
    # Positions outside the sequence are already masked, so clamping them
    # only keeps the lookup in range.
    key_positions = key_positions.clamp(min=0, max=padded_length - 1)
    is_padded_key = key_padding_mask[:, key_positions]
    # We don't mask padded rows, so that no row ends up fully masked.
    is_padded_key = is_padded_key & (query_positions[:, None] < num_queries)
    return scores.masked_fill(mask=is_padded_key[:, None], value=-float("inf"))


class SlidingWindowAttention(AttentionBase):
    """Longformer sliding window attention."""

    def __init__(
        self,
        window_size: int = 256,
        is_causal: bool = False,
        dropout_rate: float = 0.0,
        strict_mode: bool = True,
        custom_scale_factor: float | None = None,
    ) -> None:
        if is_causal:
            raise ValueError(
                "Sliding window attention does not support causal masking; "
                "got is_causal=True. Set is_causal=False."
            )
        if window_size <= 0:
            raise ValueError(
                "SlidingWindowAttention window_size must be greater than 0; "
                f"got {window_size}."
            )

        super().__init__(
            is_causal=is_causal,
            dropout_rate=dropout_rate,
            strict_mode=strict_mode,
            custom_scale_factor=custom_scale_factor,
        )
        self.window_size = window_size

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Computes sliding window attention."""
        if attn_mask is not None and not self.strict_mode:
            self._validate_attn_mask_shape(
                query=query,
                key=key,
                attn_mask=attn_mask,
            )

        return super().forward(
            query=query,
            key=key,
            value=value,
            attn_mask=attn_mask,
        )

    def _validate_shapes(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None,
    ) -> None:
        """Validates tensor shapes for sliding window attention."""
        super()._validate_shapes(
            query=query,
            key=key,
            value=value,
            attn_mask=attn_mask,
        )

        num_queries = query.shape[-2]
        num_keys = key.shape[-2]
        if num_queries != num_keys:
            raise ValueError(
                "Sliding window attention requires matching query and key "
                f"sequence lengths; got query length {num_queries} and key "
                f"length {num_keys}. Use the same sequence length for both "
                "tensors."
            )

    @staticmethod
    def _validate_attn_mask_shape(
        query: Tensor,
        key: Tensor,
        attn_mask: Tensor | None,
    ) -> None:
        """Validates sliding window attention's key-padding mask shape."""
        if attn_mask is None:
            return

        expected_mask_shape = (
            query.shape[0],
            1,
            1,
            key.shape[-2],
        )
        if attn_mask.shape != expected_mask_shape:
            raise ValueError(
                "Sliding window attention only supports key-padding masks "
                "shaped [batch_size, 1, 1, num_keys]; "
                f"got shape {tuple(attn_mask.shape)}."
            )

    def _attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None,
    ) -> Tensor:
        _, _, num_queries, _ = query.shape
        batch_size, _, num_keys, _ = key.shape
        num_padded = -num_queries % (2 * self.window_size)
        padding = (0, 0, 0, num_padded)
        query = F.pad(input=query, pad=padding)
        key = F.pad(input=key, pad=padding)
        value = F.pad(input=value, pad=padding)
        # True marks the caller's masked keys and the keys added as padding.
        key_padding_mask = key.new_ones(
            size=(batch_size, num_keys + num_padded), dtype=torch.bool
        )
        key_padding_mask[:, :num_keys] = (
            False
            if attn_mask is None
            else attn_mask.reshape(shape=(batch_size, num_keys))
        )

        query = query * self._get_scale_factor(key=key)
        scores = _sliding_chunks_matmul_qk(
            query=query, key=key, w=self.window_size, padding_value=0
        )
        scores = _mask_padded_keys(
            scores=scores,
            key_padding_mask=key_padding_mask,
            num_queries=num_queries,
            w=self.window_size,
        )
        fully_masked_rows = torch.isneginf(input=scores).all(
            dim=-1, keepdim=True
        )
        scores = scores.masked_fill(mask=fully_masked_rows, value=0.0)
        attn_weights = F.softmax(input=scores, dim=-1)
        attn_weights = attn_weights.masked_fill(
            mask=fully_masked_rows, value=0.0
        )
        attn_weights = self.dropout(input=attn_weights)
        output = _sliding_chunks_matmul_pv(
            attn_weights=attn_weights, value=value, w=self.window_size
        )
        return output[:, :, :num_queries]
