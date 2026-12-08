# Adapted from Tensor2Tensor:
# https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/layers/common_attention.py
# https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/layers/common_layers.py
#
# Licensed under the Apache License, Version 2.0.
# This file has been modified for ADLERS.
# See LICENSES/Apache-2.0.txt and NOTICE.
#
# coding=utf-8
# Copyright 2023 The Tensor2Tensor Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Paper:
# Image Transformer
# https://arxiv.org/abs/1802.05751v3
#
# Equation references below refer to this paper.

"""Local attention ported to PyTorch from Tensor2Tensor's Image Transformer.

LocalAttention1d and LocalAttention2d split the input into query blocks and
let each block attend only to a nearby memory block, so the cost grows with
the length times the memory block size rather than with the length squared.
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from adlers.shared._attention_base import AttentionBase


def _ones_matrix_band_part(
    rows: int,
    cols: int,
    num_lower: int,
    num_upper: int,
    out_shape: list[int] | None = None,
    device: torch.device | None = None,
) -> Tensor:
    """Matrix band part of ones.

    Args:
        rows (int): Determines number of rows in output.
        cols (int): Determines number of columns in output.
        num_lower (int): Maximum distance backward. Negative values indicate
            unlimited.
        num_upper (int): Maximum distance forward. Negative values indicate
            unlimited.
        out_shape (list[int] | None): Shape to reshape output by.
        device (torch.device | None): Device to create the output on.

    Returns:
        Tensor: Tensor of size rows * cols, reshaped into shape out_shape when
            given.
    """
    row_index = torch.arange(end=rows, device=device)[:, None]
    col_index = torch.arange(end=cols, device=device)[None, :]
    in_lower = (num_lower < 0) | (row_index - col_index <= num_lower)
    in_upper = (num_upper < 0) | (col_index - row_index <= num_upper)
    band = (in_lower & in_upper).to(dtype=torch.float32)
    if out_shape:
        band = torch.reshape(input=band, shape=out_shape)

    return band


def _embedding_to_padding(emb: Tensor) -> Tensor:
    """Calculates the padding mask based on which embeddings are all zero.

    Tensor2Tensor hacked symbol_modality to return all-zero embeddings for
    padding. The local attention functions here also pad with zeros to fill
    blocks, so all-zero keys are masked as padding.

    Args:
        emb (Tensor): Tensor with shape [..., depth].

    Returns:
        Tensor: Float tensor with shape [...]. Each element is 1 if its
            corresponding embedding vector is all zero, and is 0 otherwise.
    """
    emb_sum = torch.sum(input=torch.abs(input=emb), dim=-1)
    return torch.eq(input=emb_sum, other=0.0).to(dtype=torch.float32)


def _attention_bias_local(
    length: int,
    max_backward: int,
    max_forward: int,
    device: torch.device | None = None,
) -> Tensor:
    """Create a bias tensor to be added to attention logits.

    A position may attend to positions at most max_backward before it and at
    most max_forward after it.

    This does not actually save any computation.

    Args:
        length (int): Sequence length.
        max_backward (int): Maximum distance backward to attend. Negative
            values indicate unlimited.
        max_forward (int): Maximum distance forward to attend. Negative values
            indicate unlimited.
        device (torch.device | None): Device to create the bias on.

    Returns:
        Tensor: Bias tensor with shape [1, 1, length, length].
    """
    band = _ones_matrix_band_part(
        rows=length,
        cols=length,
        num_lower=max_backward,
        num_upper=max_forward,
        out_shape=[1, 1, length, length],
        device=device,
    )
    return -1e9 * (1.0 - band)


def _attention_bias_lower_triangle(
    length: int, device: torch.device | None = None
) -> Tensor:
    """Create a bias tensor to be added to attention logits.

    Allows a query to attend to all positions up to and including its own.

    Args:
        length (int): Sequence length.
        device (torch.device | None): Device to create the bias on.

    Returns:
        Tensor: Bias tensor with shape [1, 1, length, length].
    """
    return _attention_bias_local(
        length=length, max_backward=-1, max_forward=0, device=device
    )


def _dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    bias: Tensor | None,
    dropout: nn.Module | None = None,
) -> Tensor:
    """Dot-product attention.

    Args:
        query (Tensor): Tensor with shape [..., length_q, depth_k].
        key (Tensor): Tensor with shape [..., length_kv, depth_k]. Leading
            dimensions must match with query.
        value (Tensor): Tensor with shape [..., length_kv, depth_v]. Leading
            dimensions must match with query.
        bias (Tensor | None): Bias tensor added to the attention logits.
        dropout (nn.Module | None): Dropout applied to the attention weights.

    Returns:
        Tensor: Tensor with shape [..., length_q, depth_v].
    """
    logits = torch.matmul(
        input=query, other=key.mT
    )  # [..., length_q, length_kv]
    if bias is not None:
        bias = bias.to(dtype=logits.dtype)
        logits = logits + bias
    weights = torch.softmax(input=logits, dim=-1)
    weights = weights.to(dtype=query.dtype)
    # Drop out attention links for each head.
    if dropout is not None:
        weights = dropout(input=weights)
    return torch.matmul(input=weights, other=value)


def _masked_local_attention_1d(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    block_length: int = 128,
    dropout: nn.Module | None = None,
) -> Tensor:
    """Attention to the source position and a neighborhood to the left of it.

    The sequence is divided into blocks of length block_length. Attention for a
    given query position can only see memory positions less than or equal to the
    query position, in the corresponding block and the previous block.

    Args:
        query (Tensor): Tensor with shape [batch, heads, length, depth_k].
        key (Tensor): Tensor with shape [batch, heads, length, depth_k].
        value (Tensor): Tensor with shape [batch, heads, length, depth_v].
        block_length (int): Length of each query block.
        dropout (nn.Module | None): Dropout applied to the attention weights.

    Returns:
        Tensor: Tensor of shape [batch, heads, length, depth_v].
    """
    batch, heads, length, head_dim = query.shape
    value_head_dim = value.shape[-1]
    # If (length < 2 * block_length), then we use only one block.
    block_length = length if length < block_length * 2 else block_length

    # Pad query, key, value to ensure multiple of block length.
    original_length = length
    padding_size = -length % block_length
    length += padding_size
    padding = (0, 0, 0, padding_size)
    query = F.pad(input=query, pad=padding)
    key = F.pad(input=key, pad=padding)
    value = F.pad(input=value, pad=padding)

    num_blocks = length // block_length

    # Compute attention for the first query block.
    first_query = query[:, :, :block_length]
    first_key = key[:, :, :block_length]
    first_value = value[:, :, :block_length]

    first_output = _dot_product_attention(
        query=first_query,
        key=first_key,
        value=first_value,
        bias=_attention_bias_lower_triangle(
            length=block_length, device=query.device
        ),
        dropout=dropout,
    )

    # Compute attention for all subsequent query blocks.
    # Partition the length into non-overlapping query blocks Q of length
    # l_q = block_length (Section 3.3).
    query = torch.reshape(
        input=query, shape=[batch, heads, num_blocks, block_length, head_dim]
    )
    key = torch.reshape(
        input=key, shape=[batch, heads, num_blocks, block_length, head_dim]
    )
    value = torch.reshape(
        input=value,
        shape=[batch, heads, num_blocks, block_length, value_head_dim],
    )

    # Build the memory block M from the same positions as Q and an additional
    # l_m positions generated before (Section 3.3). Here those are the
    # previous block, so l_m = block_length.
    local_key = _make_local_block(
        x=key,
        depth=head_dim,
        batch=batch,
        heads=heads,
        num_blocks=num_blocks,
        block_length=block_length,
    )
    local_value = _make_local_block(
        x=value,
        depth=value_head_dim,
        batch=batch,
        heads=heads,
        num_blocks=num_blocks,
        block_length=block_length,
    )
    tail_query = query[:, :, 1:]
    tail_query = torch.reshape(
        input=tail_query,
        shape=[batch, heads, num_blocks - 1, block_length, head_dim],
    )
    local_length = local_key.shape[3]

    # make sure source_pos <= target_pos
    # Mask attention weights so that positions that have not yet been
    # generated are ignored (Section 3.3).
    good_part = _ones_matrix_band_part(
        rows=block_length,
        cols=local_length,
        num_lower=-1,
        num_upper=block_length,
        out_shape=[1, 1, 1, block_length, local_length],
        device=query.device,
    )
    bias = (1.0 - good_part) * -1e9
    # output: [batch, heads, num_blocks-1, block_length, depth_v]
    tail_output = _dot_product_attention(
        query=tail_query,
        key=local_key,
        value=local_value,
        bias=bias,
        dropout=dropout,
    )
    tail_output = torch.reshape(
        input=tail_output,
        shape=[batch, heads, (num_blocks - 1) * block_length, value_head_dim],
    )
    output = torch.cat(tensors=[first_output, tail_output], dim=2)

    # Remove the padding if introduced.
    output = output[:, :, :original_length]
    output = torch.reshape(
        input=output, shape=[batch, heads, original_length, value_head_dim]
    )
    return output


def _make_local_block(
    x: Tensor,
    depth: int,
    batch: int,
    heads: int,
    num_blocks: int,
    block_length: int,
) -> Tensor:
    """Create a local version of the keys or values for 1d."""
    prev_block = x[:, :, : num_blocks - 1]
    cur_block = x[:, :, 1:]
    local_block = torch.cat(tensors=[prev_block, cur_block], dim=3)
    return torch.reshape(
        input=local_block,
        shape=[batch, heads, num_blocks - 1, block_length * 2, depth],
    )


def _local_attention_1d(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    block_length: int = 128,
    filter_width: int = 100,
    dropout: nn.Module | None = None,
) -> Tensor:
    """Strided block local self-attention.

    The sequence is divided into blocks of length block_length. Attention for a
    given query position can see all memory positions in the corresponding block
    and filter_width many positions to the left and right of the block.

    Args:
        query (Tensor): Tensor with shape [batch, heads, length, depth_k].
        key (Tensor): Tensor with shape [batch, heads, length, depth_k].
        value (Tensor): Tensor with shape [batch, heads, length, depth_v].
        block_length (int): Length of each query block.
        filter_width (int): How much to look left and right of the block.
        dropout (nn.Module | None): Dropout applied to the attention weights.

    Returns:
        Tensor: Tensor of shape [batch, heads, length, depth_v].
    """
    # Check that query, key, value have the same shape except in their depth
    # dimension.
    if query.shape[:-1] != key.shape[:-1]:
        raise ValueError(
            f"Shapes {tuple(query.shape[:-1])} and {tuple(key.shape[:-1])} are"
            " incompatible"
        )
    if query.shape[:-1] != value.shape[:-1]:
        raise ValueError(
            f"Shapes {tuple(query.shape[:-1])} and"
            f" {tuple(value.shape[:-1])} are incompatible"
        )

    batch_size, num_heads, original_length, _ = query.shape

    # Pad query, key, value to ensure multiple of corresponding lengths.
    def pad_to_multiple(x: Tensor, pad_length: int) -> Tensor:
        x_length = x.shape[2]
        return F.pad(input=x, pad=(0, 0, 0, -x_length % pad_length))

    def pad_l_and_r(x: Tensor, pad_length: int) -> Tensor:
        return F.pad(input=x, pad=(0, 0, pad_length, pad_length))

    # Set up query blocks.
    # Partition the length into non-overlapping query blocks Q of length
    # l_q = block_length (Section 3.3).
    # [batch, heads, blocks_q, block_length, depth_k]
    query = pad_to_multiple(x=query, pad_length=block_length)
    query = _reshape_by_blocks(
        x=query, x_shape=list(query.shape), memory_block_size=block_length
    )
    total_query_blocks = query.shape[2]

    # Set up key and value blocks.
    # Restrict the positions in the memory block M to a local neighborhood
    # around Q (Section 3.3). Here that is Q plus filter_width positions on
    # each side.
    # [batch, heads, blocks_k, block_length, depth_k]
    blocks_per_filter_width = filter_width // block_length
    remaining_items = filter_width % block_length
    key = pad_to_multiple(x=key, pad_length=block_length)
    value = pad_to_multiple(x=value, pad_length=block_length)
    key = pad_l_and_r(
        x=key, pad_length=filter_width + block_length - remaining_items
    )
    value = pad_l_and_r(
        x=value, pad_length=filter_width + block_length - remaining_items
    )
    key = _reshape_by_blocks(
        x=key, x_shape=list(key.shape), memory_block_size=block_length
    )
    value = _reshape_by_blocks(
        x=value, x_shape=list(value.shape), memory_block_size=block_length
    )

    total_key_value_blocks = key.shape[2]

    slices = []
    # prepare the left-most and right-most partial blocks if needed
    if remaining_items:
        first_partial_key_block = key[
            :, :, :total_query_blocks, block_length - remaining_items :
        ]
        first_partial_value_block = value[
            :, :, :total_query_blocks, block_length - remaining_items :
        ]
        last_partial_key_block = key[
            :,
            :,
            total_key_value_blocks - total_query_blocks :,
            :remaining_items,
        ]
        last_partial_value_block = value[
            :,
            :,
            total_key_value_blocks - total_query_blocks :,
            :remaining_items,
        ]
        slices.append((first_partial_key_block, first_partial_value_block))
        slices.append((last_partial_key_block, last_partial_value_block))

    # Prepare the rest of the blocks
    first_block_index = 1
    attention_blocks = 2 * blocks_per_filter_width + 1
    for i in range(first_block_index, attention_blocks + first_block_index):
        key_block = key[:, :, i : i + total_query_blocks]
        value_block = value[:, :, i : i + total_query_blocks]
        slices.append((key_block, value_block))
    # [batch, heads, blocks_q, block_length + 2 * filter_width, depth_k]
    key = torch.cat(tensors=[s[0] for s in slices], dim=3)
    value = torch.cat(tensors=[s[1] for s in slices], dim=3)

    attention_bias = torch.unsqueeze(
        input=_embedding_to_padding(emb=key) * -1e9, dim=-2
    )
    value_head_dim = value.shape[-1]

    output = _dot_product_attention(
        query=query,
        key=key,
        value=value,
        bias=attention_bias,
        dropout=dropout,
    )
    output = torch.reshape(
        input=output, shape=[batch_size, num_heads, -1, value_head_dim]
    )

    # Remove the padding if introduced.
    output = output[:, :, :original_length]
    return output


def _reshape_by_blocks(
    x: Tensor, x_shape: list[int], memory_block_size: int
) -> Tensor:
    """Reshapes input by splitting its length over blocks of memory_block_size.

    Args:
        x (Tensor): Tensor with shape [batch, heads, length, depth].
        x_shape (list[int]): Shape of x.
        memory_block_size (int): Integer which divides length.

    Returns:
        Tensor: Tensor with shape [batch, heads, length // memory_block_size,
            memory_block_size, depth].
    """
    x = torch.reshape(
        input=x,
        shape=[
            x_shape[0],
            x_shape[1],
            x_shape[2] // memory_block_size,
            memory_block_size,
            x_shape[3],
        ],
    )
    return x


def _local_attention_2d(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    query_shape: tuple[int, int] = (8, 16),
    memory_flange: tuple[int, int] = (8, 16),
    dropout: nn.Module | None = None,
) -> Tensor:
    """Strided block local self-attention.

    The 2-D sequence is divided into 2-D blocks of shape query_shape. The
    memory positions are the corresponding block with memory_flange many
    positions to add to the height and width of the block (namely, top,
    bottom, left, and right).

    Args:
        query (Tensor): Tensor with shape [batch, heads, h, w, depth_k].
        key (Tensor): Tensor with shape [batch, heads, h, w, depth_k].
        value (Tensor): Tensor with shape [batch, heads, h, w, depth_v].
        query_shape (tuple[int, int]): Height and width of each query block.
        memory_flange (tuple[int, int]): How much to look in height and width
            from each query block.
        dropout (nn.Module | None): Dropout applied to the attention weights.

    Returns:
        Tensor: Tensor of shape [batch, heads, h, w, depth_v].
    """
    value_shape = value.shape

    # Pad query, key, value to ensure multiple of corresponding lengths.
    query = _pad_to_multiple_2d(x=query, block_shape=query_shape)
    key = _pad_to_multiple_2d(x=key, block_shape=query_shape)
    value = _pad_to_multiple_2d(x=value, block_shape=query_shape)
    paddings = [
        [0, 0],
        [0, 0],
        [memory_flange[0], memory_flange[0]],
        [memory_flange[1], memory_flange[1]],
        [0, 0],
    ]
    key = F.pad(
        input=key, pad=[size for pair in reversed(paddings) for size in pair]
    )
    value = F.pad(
        input=value, pad=[size for pair in reversed(paddings) for size in pair]
    )

    # Set up query blocks.
    # Partition the input tensor into rectangular query blocks contiguous
    # in the original image space, of size l_q = w_q * h_q (Section 3.3).
    # Here query_shape = (h_q, w_q).
    query_indices = _gather_indices_2d(
        x=query, block_shape=query_shape, block_stride=query_shape
    )
    query_blocks = _gather_blocks_2d(x=query, indices=query_indices)

    # Set up key and value blocks.
    # Memory blocks extend the query block to the top, left and right by
    # h_m, w_m and again w_m pixels (Section 3.3). Here they also extend h_m
    # pixels to the bottom, and memory_flange = (h_m, w_m).
    memory_shape = (
        query_shape[0] + 2 * memory_flange[0],
        query_shape[1] + 2 * memory_flange[1],
    )
    key_value_indices = _gather_indices_2d(
        x=key, block_shape=memory_shape, block_stride=query_shape
    )
    key_blocks = _gather_blocks_2d(x=key, indices=key_value_indices)
    value_blocks = _gather_blocks_2d(x=value, indices=key_value_indices)

    attention_bias = torch.unsqueeze(
        input=_embedding_to_padding(emb=key_blocks).to(dtype=torch.float32)
        * -1e9,
        dim=-2,
    )
    output = _dot_product_attention(
        query=query_blocks,
        key=key_blocks,
        value=value_blocks,
        bias=attention_bias,
        dropout=dropout,
    )
    # Put representations back into original shapes.
    padded_output_shape = [*query.shape[:-1], value.shape[-1]]
    output = _scatter_blocks_2d(
        x=output, indices=query_indices, shape=padded_output_shape
    )

    # Remove the padding if introduced.
    output = output[:, :, : value_shape[2], : value_shape[3]]
    return output


def _pad_to_multiple_2d(x: Tensor, block_shape: tuple[int, int]) -> Tensor:
    """Making sure x is a multiple of shape.

    Args:
        x (Tensor): A [batch, heads, h, w, depth] or [batch, h, w, depth]
            tensor.
        block_shape (tuple[int, int]): A 2-d tuple of integer shapes.

    Returns:
        Tensor: Padded [batch, heads, h, w, depth] or [batch, h, w, depth]
            tensor.
    """
    old_shape = list(x.shape)
    paddings: tuple[int, ...]
    if len(old_shape) == 4:
        height_padding = -x.shape[1] % block_shape[0]
        width_padding = -x.shape[2] % block_shape[1]
        paddings = (0, 0, 0, width_padding, 0, height_padding, 0, 0)
    elif len(old_shape) == 5:
        height_padding = -x.shape[2] % block_shape[0]
        width_padding = -x.shape[3] % block_shape[1]
        paddings = (0, 0, 0, width_padding, 0, height_padding, 0, 0, 0, 0)

    padded_x = F.pad(input=x, pad=paddings)
    return padded_x


def _reshape_range(tensor: Tensor, i: int, j: int, shape: list[int]) -> Tensor:
    """Reshapes a tensor between dimensions i and j."""
    t_shape = list(tensor.shape)
    target_shape = t_shape[:i] + shape + t_shape[j:]
    return torch.reshape(input=tensor, shape=target_shape)


def _gather_blocks_2d(x: Tensor, indices: Tensor) -> Tensor:
    """Gathers flattened blocks from x."""
    x_shape = x.shape
    x = _reshape_range(tensor=x, i=2, j=4, shape=[math.prod(x_shape[2:4])])
    # [length, batch, heads, dim]
    x_t = torch.permute(input=x, dims=[2, 0, 1, 3])
    x_new = x_t[indices]
    # returns [batch, heads, num_blocks, block_length ** 2, dim]
    return torch.permute(input=x_new, dims=[2, 3, 0, 1, 4])


def _scatter_blocks_2d(x: Tensor, indices: Tensor, shape: list[int]) -> Tensor:
    """scatters blocks from x into shape with indices."""
    x_shape = x.shape
    # [length, batch, heads, dim]
    x_t = torch.permute(
        input=torch.reshape(
            input=x, shape=[x_shape[0], x_shape[1], -1, x_shape[-1]]
        ),
        dims=[2, 0, 1, 3],
    )
    x_t_shape = x_t.shape
    indices = torch.reshape(input=indices, shape=[-1])
    scattered_x = x_t.new_zeros(size=x_t_shape).index_add(
        dim=0, index=indices, source=x_t
    )
    scattered_x = torch.permute(input=scattered_x, dims=[1, 2, 0, 3])
    return torch.reshape(input=scattered_x, shape=shape)


def _gather_indices_2d(
    x: Tensor, block_shape: tuple[int, int], block_stride: tuple[int, int]
) -> Tensor:
    """Getting gather indices."""
    x_shape = x.shape
    indices = torch.arange(end=x_shape[2] * x_shape[3], device=x.device)
    indices = torch.reshape(input=indices, shape=[x_shape[2], x_shape[3]])
    indices = indices.unfold(
        dimension=0, size=block_shape[0], step=block_stride[0]
    ).unfold(dimension=1, size=block_shape[1], step=block_stride[1])
    # making indices [num_blocks, dim] to gather
    indices = torch.reshape(
        input=indices, shape=[-1, block_shape[0] * block_shape[1]]
    )
    return indices.to(dtype=torch.int32)


def _get_memory_region(
    x: Tensor,
    query_block_shape: tuple[int, int],
    memory_flange: tuple[int, int],
    query_indices: Tensor,
) -> tuple[Tensor | None, Tensor]:
    """Get the memory regions that surround a 2d query.

    The memory regions will be the left and top right.

    Args:
        x (Tensor): A tensor with shape [batch, heads, height, width, depth].
        query_block_shape (tuple[int, int]): A 2-d tuple of integers.
        memory_flange (tuple[int, int]): A 2-d tuple of integers.
        query_indices (Tensor): A tensor of indices for each of the center
            blocks, [num_blocks, block_length].

    Returns:
        tuple[Tensor | None, Tensor]: x_flange, a tensor of shape [batch,
            heads, #blocks, flange_length, depth], or None when memory_flange
            is (0, 0); and x_center, a tensor of shape [batch, heads, #blocks,
            block_length, depth].
    """
    # Padding x to be multiple of query_shape and then
    # extracting the memory blocks from the same regions as the query blocks
    x_query_padded = _pad_to_multiple_2d(x=x, block_shape=query_block_shape)
    x_center = _gather_blocks_2d(x=x_query_padded, indices=query_indices)
    # Then padding the flange region
    paddings = [
        [0, 0],
        [0, 0],
        [memory_flange[0], 0],
        [memory_flange[1], memory_flange[1]],
        [0, 0],
    ]
    x_memory_padded = F.pad(
        input=x_query_padded,
        pad=[size for pair in reversed(paddings) for size in pair],
    )
    left_x = None
    top_x = None
    # Extracting the memory regions around the query block. left_x_region
    # extends to the left and the top_x_region is the combination of top left,
    # top, and top right of the query block
    # if no left region
    if memory_flange[1] > 0:
        left_x_region = x_memory_padded[
            :,
            :,
            memory_flange[0] :,
            : -(query_block_shape[1] + memory_flange[1]),
            :,
        ]
        left_memory_shape = (query_block_shape[0], memory_flange[1])
        left_indices = _gather_indices_2d(
            x=left_x_region,
            block_shape=left_memory_shape,
            block_stride=query_block_shape,
        )
        left_x = _gather_blocks_2d(x=left_x_region, indices=left_indices)
    # if no top region
    if memory_flange[0] > 0:
        top_x_region = x_memory_padded[:, :, : -query_block_shape[0], :, :]

        top_memory_shape = (
            memory_flange[0],
            query_block_shape[1] + 2 * memory_flange[1],
        )

        top_indices = _gather_indices_2d(
            x=top_x_region,
            block_shape=top_memory_shape,
            block_stride=query_block_shape,
        )

        top_x = _gather_blocks_2d(x=top_x_region, indices=top_indices)
    x_flange = None
    if top_x is not None and left_x is not None:
        x_flange = torch.cat(tensors=[top_x, left_x], dim=3)
    else:
        x_flange = top_x if top_x is not None else left_x
    return x_flange, x_center


def _masked_local_attention_2d(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    query_shape: tuple[int, int] = (8, 16),
    memory_flange: tuple[int, int] = (8, 16),
    dropout: nn.Module | None = None,
) -> Tensor:
    """Strided block local self-attention.

    Each position in a query block can attend to all the generated queries in
    the query block, which are generated in raster scan, and positions that are
    generated to the left and top. The shapes are specified by query shape and
    memory flange.

    Args:
        query (Tensor): Tensor with shape [batch, heads, h, w, depth_k].
        key (Tensor): Tensor with shape [batch, heads, h, w, depth_k].
        value (Tensor): Tensor with shape [batch, heads, h, w, depth_v].
        query_shape (tuple[int, int]): Height and width of each query block.
        memory_flange (tuple[int, int]): How much to look in height and width
            from each query block. The memory block spans query_shape +
            (memory_flange[0], 2 * memory_flange[1]), minus the region to the
            right of the query block.
        dropout (nn.Module | None): Dropout applied to the attention weights.

    Returns:
        Tensor: Tensor of shape [batch, heads, h, w, depth_v].
    """
    value_shape = value.shape

    # Pad query to ensure multiple of corresponding lengths.
    query = _pad_to_multiple_2d(x=query, block_shape=query_shape)

    # Set up query blocks.
    # Partition the input tensor into rectangular query blocks contiguous
    # in the original image space, of size l_q = w_q * h_q (Section 3.3).
    # Here query_shape = (h_q, w_q).
    query_indices = _gather_indices_2d(
        x=query, block_shape=query_shape, block_stride=query_shape
    )
    query_blocks = _gather_blocks_2d(x=query, indices=query_indices)

    # Set up key and value blocks.
    # Memory blocks extend the query block to the top, left and right by
    # h_m, w_m and again w_m pixels (Section 3.3). Here the region directly
    # to the right of the query block is left out, since it is not generated
    # yet, and memory_flange = (h_m, w_m).
    key_flange, key_center = _get_memory_region(
        x=key,
        query_block_shape=query_shape,
        memory_flange=memory_flange,
        query_indices=query_indices,
    )
    value_flange, value_center = _get_memory_region(
        x=value,
        query_block_shape=query_shape,
        memory_flange=memory_flange,
        query_indices=query_indices,
    )
    if key_flange is not None and value_flange is not None:
        key_blocks = torch.cat(tensors=[key_flange, key_center], dim=3)
        value_blocks = torch.cat(tensors=[value_flange, value_center], dim=3)
    else:
        key_blocks = key_center
        value_blocks = value_center

    # Set up the masks.
    query_elements = math.prod(query_shape)
    padding_mask = None
    if key_flange is not None:
        padding_mask = torch.unsqueeze(
            input=_embedding_to_padding(emb=key_flange) * -1e9, dim=-2
        )
        padding_mask = torch.tile(
            input=padding_mask, dims=[1, 1, 1, query_elements, 1]
        )

    # Mask attention weights so that positions that have not yet been
    # generated are ignored. Query blocks are generated in raster-scan order,
    # and positions within each block again in raster-scan order
    # (Section 3.3). Here that means the flanges are already generated, and
    # only the query block needs a lower-triangular mask.
    center_attention_bias = _attention_bias_lower_triangle(
        length=query_elements, device=query.device
    )
    center_attention_bias = torch.reshape(
        input=center_attention_bias,
        shape=[1, 1, 1, query_elements, query_elements],
    )
    value_center_shape = value_center.shape
    center_attention_bias = torch.tile(
        input=center_attention_bias,
        dims=[
            value_center_shape[0],
            value_center_shape[1],
            value_center_shape[2],
            1,
            1,
        ],
    )
    center_attention_bias = center_attention_bias + torch.unsqueeze(
        input=_embedding_to_padding(emb=key_center) * -1e9, dim=-2
    )
    if padding_mask is not None:
        # Combine the mask for padding and visible region.
        attention_bias = torch.cat(
            tensors=[padding_mask, center_attention_bias], dim=4
        )
    else:
        attention_bias = center_attention_bias

    output = _dot_product_attention(
        query=query_blocks,
        key=key_blocks,
        value=value_blocks,
        bias=attention_bias,
        dropout=dropout,
    )
    # Put representations back into original shapes.
    padded_output_shape = [*query.shape[:-1], value.shape[-1]]
    output = _scatter_blocks_2d(
        x=output, indices=query_indices, shape=padded_output_shape
    )

    # Remove the padding if introduced.
    output = output[:, :, : value_shape[2], : value_shape[3]]
    return output


class LocalAttention1d(AttentionBase):
    """
    Implements Image Transformer's 1D local attention mechanism.

    The sequence is split into query blocks of length block_length, as in the
    1D local attention of Section 3.3 of the Image Transformer paper. For
    images, flatten the pixels in raster-scan order first, as the paper does.

    With is_causal=True, attention for a given query position can only see
    memory positions less than or equal to the query position, in the
    corresponding block and the previous block. This is the paper's masked
    1D local attention. Sequences shorter than 2 * block_length use a single
    block, which makes this full causal attention.

    With is_causal=False, attention for a given query position can see all
    memory positions in the corresponding block and filter_width many
    positions to the left and right of the block. The paper only uses masked
    local attention; this variant comes from Tensor2Tensor, which also treats
    keys that are exactly zero vectors as padding and masks them out.

    Args:
        block_length (int): Query block length, l_q in the paper. Must be
            greater than 0.
        filter_width (int | None): Number of positions on each side of a
            query block that it can also see when is_causal=False. When None,
            defaults to block_length. Must be 0 or greater, and must be None
            when is_causal=True.
        is_causal (bool): Whether to prevent queries from attending to future
            key positions.
        dropout_rate (float): Dropout rate applied to attention weights
            during training.
        strict_mode (bool): Whether input shapes are validated on every call.
        custom_scale_factor (float | None): Scale applied to query-key
            scores. When None, defaults to the inverse square root of the key
            head dimension.

    Attributes:
        block_length (int): Configured query block length.
        filter_width (int): Configured filter width, with None resolved to
            block_length.
        custom_scale_factor (float | None): Configured score scaling factor.
        is_causal (bool): Whether causal masking is enabled.
        strict_mode (bool): Whether shape validation is enabled.
    """

    def __init__(
        self,
        block_length: int = 128,
        filter_width: int | None = None,
        is_causal: bool = False,
        dropout_rate: float = 0.0,
        strict_mode: bool = True,
        custom_scale_factor: float | None = None,
    ) -> None:
        if is_causal and filter_width is not None:
            raise ValueError(
                "Causal LocalAttention1d does not support filter_width; "
                f"got filter_width={filter_width}. Set filter_width=None or "
                "is_causal=False."
            )
        if block_length <= 0:
            raise ValueError(
                "LocalAttention1d block_length must be greater than 0; "
                f"got {block_length}."
            )
        if filter_width is not None and filter_width < 0:
            raise ValueError(
                "LocalAttention1d filter_width must be 0 or greater; "
                f"got {filter_width}."
            )

        super().__init__(
            is_causal=is_causal,
            dropout_rate=dropout_rate,
            strict_mode=strict_mode,
            custom_scale_factor=custom_scale_factor,
        )
        self.block_length = block_length
        self.filter_width = (
            block_length if filter_width is None else filter_width
        )

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Computes 1D local attention.

        Args:
            query (Tensor): Query tensor of shape [batch_size, num_heads,
                sequence_length, head_dim].
            key (Tensor): Key tensor of shape [batch_size, num_heads,
                sequence_length, head_dim].
            value (Tensor): Value tensor of shape [batch_size, num_heads,
                sequence_length, value_head_dim].
            attn_mask (Tensor | None): Must be None. Custom attention masks
                are not supported.

        Returns:
            Tensor: Attention output of shape [batch_size, num_heads,
                sequence_length, value_head_dim].

        Raises:
            ValueError: If a custom attention mask is supplied or an input shape
                is invalid.
        """
        if attn_mask is not None:
            raise ValueError(
                "Local attention does not support custom attention masks; "
                f"got shape {tuple(attn_mask.shape)}. Pass attn_mask=None."
            )

        return super().forward(
            query=query,
            key=key,
            value=value,
            attn_mask=None,
        )

    def _validate_shapes(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None,
    ) -> None:
        """Validates tensor shapes for 1D local attention."""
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
                "Local attention requires matching query and key sequence "
                f"lengths; got query length {num_queries} and key length "
                f"{num_keys}. Use the same sequence length for both tensors."
            )

    def _attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None,
    ) -> Tensor:
        # Divide the logits by sqrt(d) (Equation 1) by scaling the query once,
        # before it is split into blocks. Here d is the key head dimension.
        query = query * self._get_scale_factor(key=key)
        if self.is_causal:
            return _masked_local_attention_1d(
                query=query,
                key=key,
                value=value,
                block_length=self.block_length,
                dropout=self.dropout,
            )
        return _local_attention_1d(
            query=query,
            key=key,
            value=value,
            block_length=self.block_length,
            filter_width=self.filter_width,
            dropout=self.dropout,
        )


class LocalAttention2d(AttentionBase):
    """
    Implements Image Transformer's 2D local attention mechanism.

    The sequence is reshaped row by row into a grid of shape grid_shape, so
    it should hold the pixels in raster-scan order. The grid is split into
    rectangular query blocks of shape query_shape, as in the 2D local
    attention of Section 3.3 of the Image Transformer paper.

    With is_causal=True, each position in a query block can attend to all
    the generated queries in the query block, which are generated in raster
    scan, and positions that are generated to the left and top. Query blocks
    are themselves generated in raster-scan order, so with query_shape=(2, 2)
    position (1, 0) comes before position (0, 2). This is the paper's masked
    2D local attention.

    With is_causal=False, the memory positions are the corresponding block
    with memory_flange many positions added to the height and width of the
    block, on every side. The paper only uses masked local attention; this
    variant comes from Tensor2Tensor.

    In both modes, keys that are exactly zero vectors are treated as padding
    and masked out, as in Tensor2Tensor.

    Args:
        grid_shape (tuple[int, int]): Height and width of the grid. Their
            product must equal the sequence length, and both must be greater
            than 0.
        query_shape (tuple[int, int]): Height and width of each query block,
            (h_q, w_q) in the paper. Both must be greater than 0.
        memory_flange (tuple[int, int]): How far memory blocks extend in
            height and width, (h_m, w_m) in the paper. Both must be 0 or
            greater.
        is_causal (bool): Whether to prevent queries from attending to future
            key positions.
        dropout_rate (float): Dropout rate applied to attention weights
            during training.
        strict_mode (bool): Whether input shapes are validated on every call.
        custom_scale_factor (float | None): Scale applied to query-key
            scores. When None, defaults to the inverse square root of the key
            head dimension.

    Attributes:
        grid_shape (tuple[int, int]): Configured grid height and width.
        query_shape (tuple[int, int]): Configured query block height and
            width.
        memory_flange (tuple[int, int]): Configured memory flange height and
            width.
        custom_scale_factor (float | None): Configured score scaling factor.
        is_causal (bool): Whether causal masking is enabled.
        strict_mode (bool): Whether shape validation is enabled.
    """

    def __init__(
        self,
        grid_shape: tuple[int, int],
        query_shape: tuple[int, int] = (8, 16),
        memory_flange: tuple[int, int] = (8, 16),
        is_causal: bool = False,
        dropout_rate: float = 0.0,
        strict_mode: bool = True,
        custom_scale_factor: float | None = None,
    ) -> None:
        if min(grid_shape) <= 0:
            raise ValueError(
                "LocalAttention2d grid_shape must contain values greater "
                f"than 0; got {grid_shape}."
            )
        if min(query_shape) <= 0:
            raise ValueError(
                "LocalAttention2d query_shape must contain values greater "
                f"than 0; got {query_shape}."
            )
        if min(memory_flange) < 0:
            raise ValueError(
                "LocalAttention2d memory_flange must contain values of 0 or "
                f"greater; got {memory_flange}."
            )

        super().__init__(
            is_causal=is_causal,
            dropout_rate=dropout_rate,
            strict_mode=strict_mode,
            custom_scale_factor=custom_scale_factor,
        )
        self.grid_shape = grid_shape
        self.query_shape = query_shape
        self.memory_flange = memory_flange

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """
        Computes 2D local attention.

        Args:
            query (Tensor): Query tensor of shape [batch_size, num_heads,
                sequence_length, head_dim].
            key (Tensor): Key tensor of shape [batch_size, num_heads,
                sequence_length, head_dim].
            value (Tensor): Value tensor of shape [batch_size, num_heads,
                sequence_length, value_head_dim].
            attn_mask (Tensor | None): Must be None. Custom attention masks
                are not supported.

        Returns:
            Tensor: Attention output of shape [batch_size, num_heads,
                sequence_length, value_head_dim].

        Raises:
            ValueError: If a custom attention mask is supplied or an input shape
                is invalid.
        """
        if attn_mask is not None:
            raise ValueError(
                "Local attention does not support custom attention masks; "
                f"got shape {tuple(attn_mask.shape)}. Pass attn_mask=None."
            )

        return super().forward(
            query=query,
            key=key,
            value=value,
            attn_mask=None,
        )

    def _validate_shapes(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None,
    ) -> None:
        """Validates tensor shapes for 2D local attention."""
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
                "Local attention requires matching query and key sequence "
                f"lengths; got query length {num_queries} and key length "
                f"{num_keys}. Use the same sequence length for both tensors."
            )

        height, width = self.grid_shape
        if num_queries != height * width:
            raise ValueError(
                "LocalAttention2d was configured with grid_shape="
                f"{self.grid_shape}; got query length {num_queries}. Set "
                "grid_shape so that height * width equals the query length."
            )

    def _attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None,
    ) -> Tensor:
        # Divide the logits by sqrt(d) (Equation 1) by scaling the query once,
        # before it is split into blocks. Here d is the key head dimension.
        query = query * self._get_scale_factor(key=key)
        function = (
            _masked_local_attention_2d
            if self.is_causal
            else _local_attention_2d
        )
        output = function(
            query=torch.unflatten(input=query, dim=2, sizes=self.grid_shape),
            key=torch.unflatten(input=key, dim=2, sizes=self.grid_shape),
            value=torch.unflatten(input=value, dim=2, sizes=self.grid_shape),
            query_shape=self.query_shape,
            memory_flange=self.memory_flange,
            dropout=self.dropout,
        )
        return torch.flatten(input=output, start_dim=2, end_dim=3)
