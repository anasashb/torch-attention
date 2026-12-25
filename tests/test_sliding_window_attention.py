import math

import pytest
import torch
import torch.nn.functional as F

from adlers.nlp import SlidingWindowAttention
from adlers.nlp.sliding_window_attention import (
    _sliding_chunks_matmul_pv,
    _sliding_chunks_matmul_qk,
)
from tests._typing import MakeQKV


def test_swa_matches_pinned_longformer_behavior(make_qkv: MakeQKV) -> None:
    """Checks the pinned Longformer sliding chunks attention output."""
    query, key, value = make_qkv(
        batch_size=1,
        num_heads=2,
        num_queries=8,
        num_keys=8,
        head_dim=3,
    )

    score = _sliding_chunks_matmul_qk(
        query=query, key=key, w=2, padding_value=0
    )
    weight = F.softmax(input=score, dim=-1)
    output = _sliding_chunks_matmul_pv(attn_weights=weight, value=value, w=2)

    expected_output = torch.tensor(
        [
            [
                [
                    [-0.14958024, -0.14842691, -0.49519998],
                    [0.86242169, 0.34295553, 0.09092215],
                ],
                [
                    [0.03687577, -1.10243022, -0.35596138],
                    [1.53854084, -0.35874131, -1.13997519],
                ],
                [
                    [-0.06405746, 0.27358559, -0.36006245],
                    [-0.33986691, -0.22990745, 0.55750525],
                ],
                [
                    [0.06107377, -0.96066588, -0.45097527],
                    [0.75872564, -0.37808764, -0.41308543],
                ],
                [
                    [-0.23067757, -0.91814739, -0.82182682],
                    [0.08634844, -0.74358070, 0.02297047],
                ],
                [
                    [1.01584709, -1.24184835, -0.31225911],
                    [-0.38133076, -0.21969093, 0.50585788],
                ],
                [
                    [0.06334949, 0.50209713, -0.42816150],
                    [-0.47680846, -0.85351694, 0.24253544],
                ],
                [
                    [1.02801538, 2.02326107, -0.84231848],
                    [0.14654495, 0.69626999, -0.09117485],
                ],
            ]
        ]
    )
    expected_output = expected_output.transpose(dim0=1, dim1=2)
    torch.testing.assert_close(actual=output, expected=expected_output)


def test_swa_class_matches_functions_on_scaled_query(make_qkv: MakeQKV) -> None:
    """Checks SlidingWindowAttention against its functions on a scaled query."""
    window_size = 2
    query, key, value = make_qkv(num_queries=8, num_keys=8)
    attention = SlidingWindowAttention(window_size=window_size)

    output = attention(query=query, key=key, value=value)

    scaled_query = query / math.sqrt(query.shape[-1])
    scores = _sliding_chunks_matmul_qk(
        query=scaled_query, key=key, w=window_size, padding_value=0
    )
    attn_weights = F.softmax(input=scores, dim=-1)
    expected = _sliding_chunks_matmul_pv(
        attn_weights=attn_weights, value=value, w=window_size
    )
    torch.testing.assert_close(actual=output, expected=expected)


@pytest.mark.parametrize(
    argnames="sequence_length",
    argvalues=[
        pytest.param(8, id="multiple-of-two-windows"),
        pytest.param(10, id="padded"),
        pytest.param(5, id="padding-longer-than-window"),
    ],
)
def test_swa_matches_banded_sdpa(
    make_qkv: MakeQKV, sequence_length: int
) -> None:
    """Checks SlidingWindowAttention values and gradients on any length."""
    window_size = 2
    query, key, value = make_qkv(
        num_queries=sequence_length, num_keys=sequence_length
    )
    inputs = [tensor.requires_grad_() for tensor in (query, key, value)]
    loss_weights = torch.randn(
        size=query.shape, generator=torch.Generator().manual_seed(66)
    )
    # SDPA boolean masks mark positions that may be attended to.
    positions = torch.arange(end=sequence_length)
    in_window = (positions[:, None] - positions[None, :]).abs() <= window_size
    attention = SlidingWindowAttention(window_size=window_size)

    output = attention(query=query, key=key, value=value)
    expected = F.scaled_dot_product_attention(
        query=query, key=key, value=value, attn_mask=in_window
    )
    gradients = torch.autograd.grad(
        outputs=torch.sum(input=output * loss_weights), inputs=inputs
    )
    expected_gradients = torch.autograd.grad(
        outputs=torch.sum(input=expected * loss_weights), inputs=inputs
    )

    torch.testing.assert_close(actual=output, expected=expected)
    torch.testing.assert_close(actual=gradients, expected=expected_gradients)


def test_swa_rejects_mismatched_query_and_key_lengths(
    make_qkv: MakeQKV,
) -> None:
    """Checks that SlidingWindowAttention rejects mismatched lengths."""
    query, key, value = make_qkv(num_queries=12, num_keys=8)
    attention = SlidingWindowAttention(window_size=2)

    with pytest.raises(ValueError) as error:
        attention(query=query, key=key, value=value)

    assert str(error.value) == (
        "Sliding window attention requires matching query and key sequence "
        "lengths; got query length 12 and key length 8. Use the same "
        "sequence length for both tensors."
    )


def test_swa_rejects_invalid_window_size() -> None:
    """Checks that SlidingWindowAttention needs a positive window size."""
    with pytest.raises(ValueError) as error:
        SlidingWindowAttention(window_size=0)

    assert str(error.value) == (
        "SlidingWindowAttention window_size must be greater than 0; got 0."
    )


@pytest.mark.parametrize(
    argnames="attn_mask_shape",
    argvalues=[
        pytest.param((8, 8), id="2d-pairwise"),
        pytest.param((4, 8, 8), id="3d-pairwise"),
        pytest.param((4, 1, 8, 8), id="4d-pairwise"),
    ],
)
@pytest.mark.parametrize(argnames="strict_mode", argvalues=[False, True])
def test_swa_rejects_unsupported_attention_masks(
    make_qkv: MakeQKV, attn_mask_shape: tuple[int, ...], strict_mode: bool
) -> None:
    """Checks that SlidingWindowAttention rejects unsupported mask shapes."""
    query, key, value = make_qkv(num_queries=8, num_keys=8)
    attn_mask = torch.zeros(size=attn_mask_shape, dtype=torch.bool)
    attention = SlidingWindowAttention(window_size=2, strict_mode=strict_mode)

    with pytest.raises(ValueError) as error:
        attention(query=query, key=key, value=value, attn_mask=attn_mask)

    assert str(error.value) == (
        "Sliding window attention only supports key-padding masks shaped "
        f"[batch_size, 1, 1, num_keys]; got shape {attn_mask_shape}."
    )


def test_swa_matches_banded_sdpa_with_key_padding_mask(
    make_qkv: MakeQKV,
) -> None:
    """Checks SlidingWindowAttention with a key-padding mask against SDPA."""
    window_size = 2
    sequence_length = 10
    query, key, value = make_qkv(
        batch_size=2, num_queries=sequence_length, num_keys=sequence_length
    )
    inputs = [tensor.requires_grad_() for tensor in (query, key, value)]
    loss_weights = torch.randn(
        size=query.shape, generator=torch.Generator().manual_seed(66)
    )
    # ADLERS masks mark keys to leave out. Every query keeps a visible key.
    key_padding_mask = torch.zeros(
        size=(2, 1, 1, sequence_length), dtype=torch.bool
    )
    key_padding_mask[0, 0, 0, [1, 4, 9]] = True
    key_padding_mask[1, 0, 0, [6, 7]] = True
    # SDPA boolean masks mark positions that may be attended to.
    positions = torch.arange(end=sequence_length)
    in_window = (positions[:, None] - positions[None, :]).abs() <= window_size
    attention = SlidingWindowAttention(window_size=window_size)

    output = attention(
        query=query, key=key, value=value, attn_mask=key_padding_mask
    )
    expected = F.scaled_dot_product_attention(
        query=query,
        key=key,
        value=value,
        attn_mask=in_window & ~key_padding_mask,
    )
    gradients = torch.autograd.grad(
        outputs=torch.sum(input=output * loss_weights), inputs=inputs
    )
    expected_gradients = torch.autograd.grad(
        outputs=torch.sum(input=expected * loss_weights), inputs=inputs
    )

    torch.testing.assert_close(actual=output, expected=expected)
    torch.testing.assert_close(actual=gradients, expected=expected_gradients)


def test_swa_zeros_fully_masked_query_rows(make_qkv: MakeQKV) -> None:
    """Checks that queries with every key masked give zeros, not NaN."""
    query, key, value = make_qkv(batch_size=2, num_queries=8, num_keys=8)
    inputs = [tensor.requires_grad_() for tensor in (query, key, value)]
    key_padding_mask = torch.zeros(size=(2, 1, 1, 8), dtype=torch.bool)
    key_padding_mask[0, 0, 0, 3:] = True
    attention = SlidingWindowAttention(window_size=2)

    output = attention(
        query=query, key=key, value=value, attn_mask=key_padding_mask
    )
    gradients = torch.autograd.grad(outputs=output.sum(), inputs=inputs)

    # Queries 5 to 7 of the first batch item see only masked keys.
    torch.testing.assert_close(
        actual=output[0, :, 5:], expected=torch.zeros_like(output[0, :, 5:])
    )
    assert all(torch.isfinite(input=gradient).all() for gradient in gradients)


def test_swa_supports_different_value_head_dimension(make_qkv: MakeQKV) -> None:
    """Checks SlidingWindowAttention with a narrower value head dimension."""
    query, key, value = make_qkv(num_queries=10, num_keys=10)
    attention = SlidingWindowAttention(window_size=2)

    output = attention(query=query, key=key, value=value[..., :4])

    # Each output channel only mixes the same value channel, so the
    # equal-width path cut down to the first channels is the expected result.
    expected = attention(query=query, key=key, value=value)[..., :4]
    torch.testing.assert_close(actual=output, expected=expected)


@pytest.mark.parametrize(argnames="training", argvalues=[True, False])
def test_swa_applies_dropout_only_during_training(
    make_qkv: MakeQKV, training: bool
) -> None:
    """Checks that configured dropout applies in training but not evaluation."""
    query, key, value = make_qkv(num_queries=10, num_keys=10)
    attention = SlidingWindowAttention(window_size=2, dropout_rate=1.0)
    attention.train(mode=training)

    output = attention(query=query, key=key, value=value)

    if training:
        expected_output = torch.zeros_like(input=output)
    else:
        expected_output = SlidingWindowAttention(window_size=2)(
            query=query, key=key, value=value
        )
    torch.testing.assert_close(actual=output, expected=expected_output)


def test_swa_uses_custom_scale_factor(make_qkv: MakeQKV) -> None:
    """Checks that a custom scale factor replaces the default scaling."""
    query, key, value = make_qkv(num_queries=10, num_keys=10)
    attention = SlidingWindowAttention(window_size=2, custom_scale_factor=0.5)

    output = attention(query=query, key=key, value=value)

    # The default scale is 1/sqrt(head_dim), so pre-multiplying the query
    # by sqrt(head_dim) turns it into a scale of 0.5.
    expected = SlidingWindowAttention(window_size=2)(
        query=query * 0.5 * math.sqrt(query.shape[-1]), key=key, value=value
    )
    torch.testing.assert_close(actual=output, expected=expected)


@pytest.mark.parametrize(
    argnames="device",
    argvalues=[
        pytest.param(torch.device("cpu"), id="cpu"),
        pytest.param(
            torch.device("cuda"),
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA is not available"
            ),
            id="cuda",
        ),
    ],
)
@pytest.mark.parametrize(
    argnames="dtype", argvalues=[torch.float64, torch.float16, torch.bfloat16]
)
def test_swa_preserves_device_and_dtype(
    make_qkv: MakeQKV, dtype: torch.dtype, device: torch.device
) -> None:
    """Checks that SlidingWindowAttention keeps the input device and dtype."""
    query, key, value = (
        tensor.to(device=device, dtype=dtype)
        for tensor in make_qkv(batch_size=2, num_queries=10, num_keys=10)
    )
    key_padding_mask = torch.zeros(
        size=(2, 1, 1, 10), dtype=torch.bool, device=device
    )
    key_padding_mask[..., 0] = True

    output = SlidingWindowAttention(window_size=2)(
        query=query, key=key, value=value, attn_mask=key_padding_mask
    )

    assert output.device == query.device
    assert output.dtype == dtype
    assert torch.isfinite(input=output).all()


@pytest.mark.parametrize(argnames="strict_mode", argvalues=[False, True])
def test_swa_rejects_causal_mode(strict_mode: bool) -> None:
    """Checks that SlidingWindowAttention rejects causal mode."""
    with pytest.raises(ValueError) as error:
        SlidingWindowAttention(
            window_size=2, is_causal=True, strict_mode=strict_mode
        )

    assert str(error.value) == (
        "Sliding window attention does not support causal masking; "
        "got is_causal=True. Set is_causal=False."
    )


def test_swa_trains_after_running_in_inference_mode(make_qkv: MakeQKV) -> None:
    """Checks that an inference-mode call does not break later training."""
    # No other test uses window_size=3, so nothing built by earlier tests is
    # reused here.
    attention = SlidingWindowAttention(window_size=3)
    query, key, value = make_qkv(num_queries=6, num_keys=6)
    with torch.inference_mode():
        attention(query=query, key=key, value=value)

    query.requires_grad_()
    output = attention(query=query, key=key, value=value)
    (gradient,) = torch.autograd.grad(outputs=output.sum(), inputs=query)

    assert torch.isfinite(input=gradient).all()


@pytest.mark.filterwarnings(
    "ignore:Dynamo detected a call to a `functools[.]lru_cache`-wrapped "
    "function:UserWarning:torch[.]_dynamo[.]variables[.]functions"
)
def test_swa_supports_torch_compile_fullgraph_capture(
    make_qkv: MakeQKV,
) -> None:
    """Checks full-graph torch.compile capture."""
    query, key, value = make_qkv(batch_size=2, num_queries=10, num_keys=10)
    key_padding_mask = torch.zeros(size=(2, 1, 1, 10), dtype=torch.bool)
    key_padding_mask[..., -1] = True
    attention = SlidingWindowAttention(window_size=2)
    compiled_attention = torch.compile(
        model=attention,
        backend="eager",
        fullgraph=True,
    )

    expected_output = attention(
        query=query, key=key, value=value, attn_mask=key_padding_mask
    )
    output = compiled_attention(
        query=query, key=key, value=value, attn_mask=key_padding_mask
    )

    torch.testing.assert_close(actual=output, expected=expected_output)
