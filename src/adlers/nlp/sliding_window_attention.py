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


def _get_invalid_locations_mask_fixed_dilation(
    seq_len: int, w: int, d: int
) -> Tensor:
    diagonals_list = []
    for j in range(-d * w, d, d):
        diagonal_mask = torch.zeros(seq_len, device="cpu", dtype=torch.uint8)
        diagonal_mask[:-j] = 1
        diagonals_list.append(diagonal_mask)
    return torch.stack(diagonals_list, dim=-1)


@lru_cache
def _get_invalid_locations_mask(
    w: int, d: Tensor | int, autoregressive: bool, device: torch.device
) -> tuple[int | Tensor, Tensor, Tensor | None]:
    if isinstance(d, int):
        affected_seq_len = w * d
        mask = _get_invalid_locations_mask_fixed_dilation(
            affected_seq_len, w, d
        )
        mask = mask[None, :, None, :]
    else:
        affected_seq_len = w * d.max()
        head_masks = []
        d_list = d.cpu().numpy().tolist()
        for d in d_list:
            one_head_mask = _get_invalid_locations_mask_fixed_dilation(
                affected_seq_len, w, d
            )
            head_masks.append(one_head_mask)
        mask = torch.stack(head_masks, dim=-2)
        mask = mask[None, :, :, :]

    ending_mask = (
        None if autoregressive else mask.flip(dims=(1, 3)).bool().to(device)
    )
    return affected_seq_len, mask.bool().to(device), ending_mask


def mask_invalid_locations(
    input_tensor: Tensor,
    w: int,
    d: Tensor | int,
    autoregressive: bool,
) -> None:
    affected_seq_len, beginning_mask, ending_mask = _get_invalid_locations_mask(
        w, d, autoregressive, input_tensor.device
    )
    seq_len = input_tensor.size(1)
    beginning_input = input_tensor[:, :affected_seq_len, :, : w + 1]
    beginning_mask = beginning_mask[:, :seq_len].expand(beginning_input.size())
    beginning_input.masked_fill_(beginning_mask, -float("inf"))
    if not autoregressive and ending_mask is not None:
        ending_input = input_tensor[:, -affected_seq_len:, :, -(w + 1) :]
        ending_mask = ending_mask[:, -seq_len:].expand(ending_input.size())
        ending_input.masked_fill_(ending_mask, -float("inf"))


def _skew(
    x: Tensor, direction: tuple[int, int, int, int], padding_value: float
) -> Tensor:
    """Convert diagonals into columns (or columns into diagonals depending on `direction`"""
    x_padded = F.pad(x, direction, value=padding_value)
    x_padded = x_padded.view(
        *x_padded.size()[:-2], x_padded.size(-1), x_padded.size(-2)
    )
    return x_padded


def _skew2(x: Tensor, padding_value: float) -> Tensor:
    """shift every row 1 step to right converting columns into diagonals"""
    # X = B x C x M x L
    B, C, M, L = x.size()
    x = F.pad(x, (0, M + 1), value=padding_value)  # B x C x M x (L+M+1)
    x = x.view(B, C, -1)  # B x C x ML+MM+M
    x = x[:, :, :-M]  # B x C x ML+MM
    x = x.view(B, C, M, M + L)  # B x C, M x L+M
    x = x[:, :, :, :-1]
    return x


def _chunk(x: Tensor, w: int) -> Tensor:
    """convert into overlapping chunkings. Chunk size = 2w, overlap size = w"""

    # non-overlapping chunks of size = 2w
    x = x.view(x.size(0), x.size(1) // (w * 2), w * 2, x.size(2))

    # use `as_strided` to make the chunks overlap with an overlap size = w
    chunk_size = list(x.size())
    chunk_size[1] = chunk_size[1] * 2 - 1

    chunk_stride = list(x.stride())
    chunk_stride[1] = chunk_stride[1] // 2
    return x.as_strided(size=chunk_size, stride=chunk_stride)


def sliding_chunks_matmul_qk(
    q: Tensor, k: Tensor, w: int, padding_value: float
) -> Tensor:
    """Matrix multiplicatio of query x key tensors using with a sliding window attention pattern.
    This implementation splits the input into overlapping chunks of size 2w (e.g. 512 for pretrained Longformer)
    with an overlap of size w"""
    bsz, seqlen, num_heads, head_dim = q.size()
    assert seqlen % (w * 2) == 0
    assert q.size() == k.size()

    chunks_count = seqlen // w - 1

    # group bsz and num_heads dimensions into one, then chunk seqlen into chunks of size w * 2
    q = q.transpose(1, 2).reshape(bsz * num_heads, seqlen, head_dim)
    k = k.transpose(1, 2).reshape(bsz * num_heads, seqlen, head_dim)

    chunk_q = _chunk(q, w)
    chunk_k = _chunk(k, w)

    # matrix multipication
    # bcxd: bsz*num_heads x chunks x 2w x head_dim
    # bcyd: bsz*num_heads x chunks x 2w x head_dim
    # bcxy: bsz*num_heads x chunks x 2w x 2w
    chunk_attn = torch.einsum("bcxd,bcyd->bcxy", (chunk_q, chunk_k))  # multiply

    # convert diagonals into columns
    diagonal_chunk_attn = _skew(
        chunk_attn, direction=(0, 0, 0, 1), padding_value=padding_value
    )

    # allocate space for the overall attention matrix where the chunks are compined. The last dimension
    # has (w * 2 + 1) columns. The first (w) columns are the w lower triangles (attention from a word to
    # w previous words). The following column is attention score from each word to itself, then
    # followed by w columns for the upper triangle.

    diagonal_attn = diagonal_chunk_attn.new_empty(
        (bsz * num_heads, chunks_count + 1, w, w * 2 + 1)
    )

    # copy parts from diagonal_chunk_attn into the compined matrix of attentions
    # - copying the main diagonal and the upper triangle
    diagonal_attn[:, :-1, :, w:] = diagonal_chunk_attn[:, :, :w, : w + 1]
    diagonal_attn[:, -1, :, w:] = diagonal_chunk_attn[:, -1, w:, : w + 1]
    # - copying the lower triangle
    diagonal_attn[:, 1:, :, :w] = diagonal_chunk_attn[
        :, :, -(w + 1) : -1, w + 1 :
    ]
    diagonal_attn[:, 0, 1:w, 1:w] = diagonal_chunk_attn[:, 0, : w - 1, 1 - w :]

    # separate bsz and num_heads dimensions again
    diagonal_attn = diagonal_attn.view(
        bsz, num_heads, seqlen, 2 * w + 1
    ).transpose(2, 1)

    mask_invalid_locations(diagonal_attn, w, 1, False)
    return diagonal_attn


def sliding_chunks_matmul_pv(prob: Tensor, v: Tensor, w: int) -> Tensor:
    """Same as sliding_chunks_matmul_qk but for prob and value tensors. It is expecting the same output
    format from sliding_chunks_matmul_qk"""
    bsz, seqlen, num_heads, head_dim = v.size()
    assert seqlen % (w * 2) == 0
    assert prob.size()[:3] == v.size()[:3]
    assert prob.size(3) == 2 * w + 1
    chunks_count = seqlen // w - 1
    # group bsz and num_heads dimensions into one, then chunk seqlen into chunks of size 2w
    chunk_prob = prob.transpose(1, 2).reshape(
        bsz * num_heads, seqlen // w, w, 2 * w + 1
    )

    # group bsz and num_heads dimensions into one
    v = v.transpose(1, 2).reshape(bsz * num_heads, seqlen, head_dim)

    # pad seqlen with w at the beginning of the sequence and another w at the end
    padded_v = F.pad(v, (0, 0, w, w), value=-1)

    # chunk padded_v into chunks of size 3w and an overlap of size w
    chunk_v_size = (bsz * num_heads, chunks_count + 1, 3 * w, head_dim)
    chunk_v_stride = padded_v.stride()
    chunk_v_stride = (
        chunk_v_stride[0],
        w * chunk_v_stride[1],
        chunk_v_stride[1],
        chunk_v_stride[2],
    )
    chunk_v = padded_v.as_strided(size=chunk_v_size, stride=chunk_v_stride)

    skewed_prob = _skew2(chunk_prob, padding_value=0)

    context = torch.einsum("bcwd,bcdh->bcwh", (skewed_prob, chunk_v))
    return context.view(bsz, num_heads, seqlen, head_dim).transpose(1, 2)
