import math

import pytest
import torch

from adlers.vision import local_attention
from tests._typing import MakeQKV


@pytest.mark.parametrize(
    argnames=("length", "block_length"),
    argvalues=[
        pytest.param(10, 4, id="padded-blocks"),
        pytest.param(5, 4, id="short-single-block"),
    ],
)
def test_masked_local_attention_1d_ignores_later_positions(
    length: int,
    block_length: int,
) -> None:
    """Checks that no 1D output depends on a later position."""
    generator = torch.Generator().manual_seed(66)
    shape = (2, 3, length, 4)
    q, k, v = (torch.randn(size=shape, generator=generator) for _ in range(3))
    output = local_attention._masked_local_attention_1d(
        query=q, key=k, value=v, block_length=block_length
    )

    for position in range(length):
        changed_q, changed_k, changed_v = (
            tensor.clone() for tensor in (q, k, v)
        )
        for changed in (changed_q, changed_k, changed_v):
            changed[:, :, position] = torch.randn(
                size=(2, 3, 4), generator=generator
            )
        changed_output = local_attention._masked_local_attention_1d(
            query=changed_q,
            key=changed_k,
            value=changed_v,
            block_length=block_length,
        )

        torch.testing.assert_close(
            actual=changed_output[:, :, :position],
            expected=output[:, :, :position],
            rtol=0.0,
            atol=0.0,
        )
        assert not torch.equal(
            input=changed_output[:, :, position],
            other=output[:, :, position],
        )


@pytest.mark.parametrize(
    argnames="memory_flange",
    argvalues=[
        pytest.param((1, 2), id="top-and-left"),
        pytest.param((0, 0), id="no-flange"),
    ],
)
@pytest.mark.parametrize(
    argnames="grid_shape",
    argvalues=[
        pytest.param((4, 6), id="whole-grid"),
        pytest.param((3, 5), id="padded-grid"),
    ],
)
def test_masked_local_attention_2d_ignores_later_positions(
    grid_shape: tuple[int, int],
    memory_flange: tuple[int, int],
) -> None:
    """Checks that no 2D output depends on a later position.

    Positions are generated block by block in raster order, and in raster
    order within each block, so "later" follows that order rather than plain
    raster order over the whole grid.
    """
    query_height, query_width = 2, 3
    height, width = grid_shape
    generator = torch.Generator().manual_seed(66)
    shape = (2, 3, height, width, 4)
    q, k, v = (torch.randn(size=shape, generator=generator) for _ in range(3))
    output = local_attention._masked_local_attention_2d(
        query=q,
        key=k,
        value=v,
        query_shape=(query_height, query_width),
        memory_flange=memory_flange,
    )

    blocks_per_row = math.ceil(width / query_width)
    rows = torch.arange(end=height)[:, None]
    cols = torch.arange(end=width)[None, :]
    block_index = (rows // query_height) * blocks_per_row + cols // query_width
    index_in_block = (rows % query_height) * query_width + cols % query_width
    generation_rank = block_index * query_height * query_width + index_in_block

    for row in range(height):
        for col in range(width):
            changed_q, changed_k, changed_v = (
                tensor.clone() for tensor in (q, k, v)
            )
            for changed in (changed_q, changed_k, changed_v):
                changed[:, :, row, col] = torch.randn(
                    size=(2, 3, 4), generator=generator
                )
            changed_output = local_attention._masked_local_attention_2d(
                query=changed_q,
                key=changed_k,
                value=changed_v,
                query_shape=(query_height, query_width),
                memory_flange=memory_flange,
            )
            earlier = generation_rank < generation_rank[row, col]

            torch.testing.assert_close(
                actual=changed_output[:, :, earlier],
                expected=output[:, :, earlier],
                rtol=0.0,
                atol=0.0,
            )
            assert not torch.equal(
                input=changed_output[:, :, row, col],
                other=output[:, :, row, col],
            )


def test_masked_local_attention_1d_matches_pinned_tensor2tensor_behavior(
    make_qkv: MakeQKV,
) -> None:
    """Checks masked_local_attention_1d against pinned Tensor2Tensor output."""
    query, key, value = make_qkv(
        batch_size=1, num_heads=1, num_queries=7, num_keys=7, head_dim=2
    )

    output = local_attention._masked_local_attention_1d(
        query=query, key=key, value=value, block_length=2
    )

    expected_output = torch.tensor(
        data=[
            [
                [
                    [-0.21554717, -0.08586854],
                    [-0.30605689, -0.15226135],
                    [-0.09319781, -0.62043130],
                    [-0.20452517, -0.69853967],
                    [0.23387688, -0.81826800],
                    [0.52573204, -0.27424172],
                    [0.03592094, -0.03462873],
                ]
            ]
        ]
    )
    torch.testing.assert_close(actual=output, expected=expected_output)


def test_local_attention_1d_matches_pinned_tensor2tensor_behavior(
    make_qkv: MakeQKV,
) -> None:
    """Checks local_attention_1d against pinned Tensor2Tensor output."""
    query, key, value = make_qkv(
        batch_size=1, num_heads=1, num_queries=7, num_keys=7, head_dim=2
    )

    output = local_attention._local_attention_1d(
        query=query, key=key, value=value, block_length=2, filter_width=1
    )

    expected_output = torch.tensor(
        data=[
            [
                [
                    [-0.24441026, -0.37608388],
                    [-0.08625253, -0.62670010],
                    [0.06609430, -0.63146859],
                    [-0.01086021, -0.69332010],
                    [-0.19183487, -0.18216173],
                    [0.51338041, -0.05235806],
                    [-0.58736897, 0.00645295],
                ]
            ]
        ]
    )
    torch.testing.assert_close(actual=output, expected=expected_output)


def test_masked_local_attention_2d_matches_pinned_tensor2tensor_behavior(
    make_qkv: MakeQKV,
) -> None:
    """Checks masked_local_attention_2d against pinned Tensor2Tensor output."""
    query, key, value = (
        torch.reshape(input=tensor, shape=(1, 1, 4, 4, 2))
        for tensor in make_qkv(
            batch_size=1, num_heads=1, num_queries=16, num_keys=16, head_dim=2
        )
    )

    output = local_attention._masked_local_attention_2d(
        query=query,
        key=key,
        value=value,
        query_shape=(2, 2),
        memory_flange=(1, 1),
    )

    expected_output = torch.tensor(
        data=[
            [
                [
                    [
                        [-1.35067332, -0.37009755],
                        [-0.46033365, 0.06865516],
                        [0.69052887, 0.03880458],
                        [0.33729187, 0.39121705],
                    ],
                    [
                        [-1.00800419, -0.25958204],
                        [-0.00447325, 0.25946164],
                        [0.26310781, -1.19900119],
                        [0.33364281, -0.07433770],
                    ],
                    [
                        [0.32793230, -0.01180402],
                        [-0.68076259, -0.19894500],
                        [1.10140967, -1.33689785],
                        [-1.17782700, -0.06700836],
                    ],
                    [
                        [-0.33285213, -0.19157514],
                        [-0.29980227, -0.19726034],
                        [-0.30318928, -0.26194492],
                        [-0.69187033, -0.68541974],
                    ],
                ]
            ]
        ]
    )
    torch.testing.assert_close(actual=output, expected=expected_output)


def test_local_attention_2d_matches_pinned_tensor2tensor_behavior(
    make_qkv: MakeQKV,
) -> None:
    """Checks local_attention_2d against pinned Tensor2Tensor output."""
    query, key, value = (
        torch.reshape(input=tensor, shape=(1, 1, 3, 4, 2))
        for tensor in make_qkv(
            batch_size=1, num_heads=1, num_queries=12, num_keys=12, head_dim=2
        )
    )

    output = local_attention._local_attention_2d(
        query=query,
        key=key,
        value=value,
        query_shape=(2, 2),
        memory_flange=(1, 1),
    )

    expected_output = torch.tensor(
        data=[
            [
                [
                    [
                        [-0.22318561, -0.17221767],
                        [-0.18481880, -0.31228179],
                        [-0.61605394, 0.27874219],
                        [0.76880759, -0.20558973],
                    ],
                    [
                        [-0.13864893, -0.34366229],
                        [0.21209238, -0.26084015],
                        [-0.80136800, 0.23914815],
                        [0.33868724, -0.30874729],
                    ],
                    [
                        [-0.06904912, -0.29286635],
                        [-0.80501366, 0.00466618],
                        [-0.83411455, 0.14890090],
                        [-0.33734000, 0.31594047],
                    ],
                ]
            ]
        ]
    )
    torch.testing.assert_close(actual=output, expected=expected_output)


@pytest.mark.parametrize(
    argnames="memory_flange",
    argvalues=[
        pytest.param((1, 1), id="equal-flange"),
        pytest.param((1, 2), id="wider-flange"),
        pytest.param((2, 1), id="taller-flange"),
    ],
)
def test_local_attention_2d_sees_query_block_and_flange(
    memory_flange: tuple[int, int],
) -> None:
    """Checks that each 2D query sees its block plus the flange on all sides."""
    height, width = 4, 6
    query_height, query_width = 2, 3
    positions = height * width
    shape = (1, 1, height, width, positions)
    # Zero queries spread weight evenly over every unmasked key, and one-hot
    # values make each output slot show whether that position was visible.
    q = torch.zeros(size=shape)
    k = torch.ones(size=shape)
    v = torch.reshape(input=torch.eye(n=positions), shape=shape)

    output = local_attention._local_attention_2d(
        query=q,
        key=k,
        value=v,
        query_shape=(query_height, query_width),
        memory_flange=memory_flange,
    )

    rows = torch.arange(end=height)[:, None]
    cols = torch.arange(end=width)[None, :]
    for row in range(height):
        for col in range(width):
            top = (row // query_height) * query_height - memory_flange[0]
            left = (col // query_width) * query_width - memory_flange[1]
            visible = (
                (rows >= top)
                & (rows < top + query_height + 2 * memory_flange[0])
                & (cols >= left)
                & (cols < left + query_width + 2 * memory_flange[1])
            )
            assert torch.equal(
                input=output[0, 0, row, col] > 0, other=visible.flatten()
            )


@pytest.mark.parametrize(
    argnames=("length", "block_length", "filter_width"),
    argvalues=[
        pytest.param(12, 4, 3, id="partial-filter"),
        pytest.param(12, 4, 5, id="filter-past-one-block"),
        pytest.param(12, 4, 4, id="whole-block-filter"),
        pytest.param(12, 4, 8, id="two-block-filter"),
        pytest.param(12, 4, 0, id="no-filter"),
        pytest.param(10, 4, 4, id="padded-whole-block-filter"),
    ],
)
def test_local_attention_1d_sees_block_and_filter_width(
    length: int,
    block_length: int,
    filter_width: int,
) -> None:
    """Checks that each 1D query sees its block plus filter_width each side."""
    # Zero queries spread weight evenly over every unmasked key, and one-hot
    # values make each output slot show whether that position was visible.
    q = torch.zeros(size=(1, 1, length, 1))
    k = torch.ones(size=(1, 1, length, 1))
    v = torch.reshape(input=torch.eye(n=length), shape=(1, 1, length, length))

    output = local_attention._local_attention_1d(
        query=q,
        key=k,
        value=v,
        block_length=block_length,
        filter_width=filter_width,
    )

    positions = torch.arange(end=length)
    for position in range(length):
        start = (position // block_length) * block_length - filter_width
        end = (position // block_length + 1) * block_length + filter_width
        visible = (positions >= start) & (positions < end)
        assert torch.equal(input=output[0, 0, position] > 0, other=visible)


@pytest.mark.parametrize(
    argnames="memory_flange",
    argvalues=[
        pytest.param((0, 0), id="no-flange"),
        pytest.param((1, 2), id="top-and-left"),
    ],
)
def test_masked_local_attention_2d_ignores_padding(
    memory_flange: tuple[int, int],
) -> None:
    """Checks that real 2D queries put no attention weight on padding."""
    height, width = 3, 5
    positions = height * width
    shape = (1, 1, height, width, positions)
    # Zero queries spread weight evenly over every unmasked key, and one-hot
    # values give each real position its own slot, so a total below one
    # means some weight went to zero-valued padding.
    q = torch.zeros(size=shape)
    k = torch.ones(size=shape)
    v = torch.reshape(input=torch.eye(n=positions), shape=shape)

    output = local_attention._masked_local_attention_2d(
        query=q, key=k, value=v, query_shape=(2, 3), memory_flange=memory_flange
    )

    torch.testing.assert_close(
        actual=torch.sum(input=output, dim=-1),
        expected=torch.ones(size=(1, 1, height, width)),
    )


@pytest.mark.skipif(
    condition=not torch.cuda.is_available(), reason="needs a CUDA device"
)
def test_gather_indices_2d_stays_exact_under_tf32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that CUDA gather indices stay exact past 2048 positions."""
    # TF32 keeps 11 significant bits, so 2049 is the first position a TF32
    # convolution can round, and a 64x64 grid reaches 4095.
    monkeypatch.setattr(
        target=torch.backends.cudnn, name="allow_tf32", value=True
    )
    height = width = 64
    block = 8
    x = torch.zeros(size=(1, 1, height, width, 1), device="cuda")

    indices = local_attention._gather_indices_2d(
        x=x, block_shape=(block, block), block_stride=(block, block)
    )

    expected = torch.tensor(
        data=[
            [
                (block_row * block + row) * width + block_col * block + col
                for row in range(block)
                for col in range(block)
            ]
            for block_row in range(height // block)
            for block_col in range(width // block)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    torch.testing.assert_close(
        actual=indices, expected=expected, rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize(
    argnames=("is_causal", "filter_width", "expected_filter_width"),
    argvalues=[
        pytest.param(True, None, None, id="causal"),
        pytest.param(False, None, 4, id="default-filter-width"),
        pytest.param(False, 2, 2, id="filter-width"),
    ],
)
def test_local_attention_1d_class_matches_function_on_scaled_query(
    make_qkv: MakeQKV,
    is_causal: bool,
    filter_width: int | None,
    expected_filter_width: int | None,
) -> None:
    """Checks LocalAttention1d against its function on a scaled query."""
    block_length = 4
    query, key, value = make_qkv(num_queries=10, num_keys=10)
    attention = local_attention.LocalAttention1d(
        block_length=block_length,
        filter_width=filter_width,
        is_causal=is_causal,
    )

    output = attention(query=query, key=key, value=value)

    scaled_query = query / math.sqrt(query.shape[-1])
    if is_causal:
        expected = local_attention._masked_local_attention_1d(
            query=scaled_query, key=key, value=value, block_length=block_length
        )
    else:
        expected = local_attention._local_attention_1d(
            query=scaled_query,
            key=key,
            value=value,
            block_length=block_length,
            filter_width=expected_filter_width,
        )
    torch.testing.assert_close(actual=output, expected=expected)


@pytest.mark.parametrize(argnames="is_causal", argvalues=[False, True])
def test_local_attention_2d_class_matches_function_on_scaled_query(
    make_qkv: MakeQKV,
    is_causal: bool,
) -> None:
    """Checks LocalAttention2d against its function on a scaled query."""
    height, width = 3, 5
    query, key, value = make_qkv(
        num_queries=height * width, num_keys=height * width
    )
    attention = local_attention.LocalAttention2d(
        grid_shape=(height, width),
        query_shape=(2, 3),
        memory_flange=(1, 1),
        is_causal=is_causal,
    )

    output = attention(query=query, key=key, value=value)

    scaled_query = query / math.sqrt(query.shape[-1])
    grid = (*query.shape[:2], height, width, query.shape[-1])
    function = (
        local_attention._masked_local_attention_2d
        if is_causal
        else local_attention._local_attention_2d
    )
    expected = function(
        query=torch.reshape(input=scaled_query, shape=grid),
        key=torch.reshape(input=key, shape=grid),
        value=torch.reshape(input=value, shape=grid),
        query_shape=(2, 3),
        memory_flange=(1, 1),
    )
    torch.testing.assert_close(
        actual=output, expected=torch.reshape(input=expected, shape=query.shape)
    )


@pytest.mark.parametrize(
    argnames="attention",
    argvalues=[
        pytest.param(local_attention.LocalAttention1d(), id="1d"),
        pytest.param(
            local_attention.LocalAttention1d(strict_mode=False),
            id="1d-non-strict",
        ),
        pytest.param(
            local_attention.LocalAttention2d(grid_shape=(2, 2)), id="2d"
        ),
        pytest.param(
            local_attention.LocalAttention2d(
                grid_shape=(2, 2), strict_mode=False
            ),
            id="2d-non-strict",
        ),
    ],
)
def test_local_attention_rejects_custom_attention_masks(
    attention: torch.nn.Module,
) -> None:
    """Checks that local attention rejects unsupported attention masks."""
    query = key = value = torch.zeros(size=(1, 1, 4, 2))
    attn_mask = torch.zeros(size=(4, 4), dtype=torch.bool)

    with pytest.raises(ValueError) as error:
        attention(query=query, key=key, value=value, attn_mask=attn_mask)

    assert str(error.value) == (
        "Local attention does not support custom attention masks; "
        "got shape (4, 4). Pass attn_mask=None."
    )


def test_causal_local_attention_1d_rejects_filter_width() -> None:
    """Checks that causal LocalAttention1d rejects a filter width."""
    with pytest.raises(ValueError) as error:
        local_attention.LocalAttention1d(filter_width=2, is_causal=True)

    assert str(error.value) == (
        "Causal LocalAttention1d does not support filter_width; "
        "got filter_width=2. Set filter_width=None or is_causal=False."
    )


def test_local_attention_2d_rejects_length_that_does_not_fit_grid(
    make_qkv: MakeQKV,
) -> None:
    """Checks that LocalAttention2d requires its grid to match the length."""
    query, key, value = make_qkv(num_queries=14, num_keys=14)
    attention = local_attention.LocalAttention2d(grid_shape=(3, 5))

    with pytest.raises(ValueError) as error:
        attention(query=query, key=key, value=value)

    assert str(error.value) == (
        "LocalAttention2d was configured with grid_shape=(3, 5); got query "
        "length 14. Set grid_shape so that height * width equals the query "
        "length."
    )


@pytest.mark.parametrize(
    argnames="attention",
    argvalues=[
        pytest.param(local_attention.LocalAttention1d(block_length=4), id="1d"),
        pytest.param(
            local_attention.LocalAttention2d(grid_shape=(3, 5)), id="2d"
        ),
    ],
)
def test_local_attention_rejects_mismatched_query_and_key_lengths(
    make_qkv: MakeQKV,
    attention: torch.nn.Module,
) -> None:
    """Checks that local attention requires matching query and key lengths."""
    query, key, value = make_qkv(num_queries=15, num_keys=10)

    with pytest.raises(ValueError) as error:
        attention(query=query, key=key, value=value)

    assert str(error.value) == (
        "Local attention requires matching query and key sequence lengths; "
        "got query length 15 and key length 10. Use the same sequence length "
        "for both tensors."
    )


@pytest.mark.parametrize(
    argnames=("attention_class", "options", "message"),
    argvalues=[
        pytest.param(
            local_attention.LocalAttention1d,
            {"block_length": 0},
            "LocalAttention1d block_length must be greater than 0; got 0.",
            id="block-length",
        ),
        pytest.param(
            local_attention.LocalAttention1d,
            {"filter_width": -1},
            "LocalAttention1d filter_width must be 0 or greater; got -1.",
            id="filter-width",
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {"grid_shape": (0, 5)},
            "LocalAttention2d grid_shape must contain values greater than 0; "
            "got (0, 5).",
            id="grid-shape",
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {"grid_shape": (3, 5), "query_shape": (2, 0)},
            "LocalAttention2d query_shape must contain values greater than 0; "
            "got (2, 0).",
            id="query-shape",
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {"grid_shape": (3, 5), "memory_flange": (-1, 1)},
            "LocalAttention2d memory_flange must contain values of 0 or "
            "greater; got (-1, 1).",
            id="memory-flange",
        ),
    ],
)
def test_local_attention_rejects_invalid_sizes(
    attention_class: type[torch.nn.Module],
    options: dict[str, object],
    message: str,
) -> None:
    """Checks that local attention rejects sizes it cannot block with."""
    with pytest.raises(ValueError) as error:
        attention_class(**options)

    assert str(error.value) == message


@pytest.mark.parametrize(argnames="is_causal", argvalues=[False, True])
def test_local_attention_2d_supports_different_value_head_dimension(
    make_qkv: MakeQKV,
    is_causal: bool,
) -> None:
    """Checks LocalAttention2d with a value head dimension unlike the key's."""
    query, key, value = make_qkv(num_queries=15, num_keys=15)
    attention = local_attention.LocalAttention2d(
        grid_shape=(3, 5),
        query_shape=(2, 3),
        memory_flange=(1, 1),
        is_causal=is_causal,
    )

    output = attention(query=query, key=key, value=value[..., :4])

    # Each output channel only mixes the same value channel, so the
    # equal-width path cut down to the first channels is the expected result.
    expected = attention(query=query, key=key, value=value)[..., :4]
    torch.testing.assert_close(actual=output, expected=expected)


@pytest.mark.parametrize(argnames="training", argvalues=[True, False])
@pytest.mark.parametrize(
    argnames=("attention_class", "options"),
    argvalues=[
        pytest.param(
            local_attention.LocalAttention1d, {"block_length": 4}, id="1d"
        ),
        pytest.param(
            local_attention.LocalAttention1d,
            {"block_length": 4, "is_causal": True},
            id="causal-1d",
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {
                "grid_shape": (3, 5),
                "query_shape": (2, 3),
                "memory_flange": (1, 1),
            },
            id="2d",
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {
                "grid_shape": (3, 5),
                "query_shape": (2, 3),
                "memory_flange": (1, 1),
                "is_causal": True,
            },
            id="causal-2d",
        ),
    ],
)
def test_local_attention_applies_dropout_only_during_training(
    make_qkv: MakeQKV,
    attention_class: type[torch.nn.Module],
    options: dict[str, object],
    training: bool,
) -> None:
    """Checks that configured dropout applies in training but not evaluation."""
    query, key, value = make_qkv(num_queries=15, num_keys=15)
    attention = attention_class(dropout_rate=1.0, **options)
    attention.train(mode=training)

    output = attention(query=query, key=key, value=value)

    if training:
        expected_output = torch.zeros_like(input=output)
    else:
        expected_output = attention_class(**options)(
            query=query, key=key, value=value
        )
    torch.testing.assert_close(actual=output, expected=expected_output)


@pytest.mark.parametrize(
    argnames=("attention_class", "options"),
    argvalues=[
        pytest.param(
            local_attention.LocalAttention1d, {"block_length": 4}, id="1d"
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {
                "grid_shape": (3, 5),
                "query_shape": (2, 3),
                "memory_flange": (1, 1),
            },
            id="2d",
        ),
    ],
)
def test_local_attention_uses_custom_scale_factor(
    make_qkv: MakeQKV,
    attention_class: type[torch.nn.Module],
    options: dict[str, object],
) -> None:
    """Checks that a custom scale factor replaces the default scaling."""
    query, key, value = make_qkv(num_queries=15, num_keys=15)
    attention = attention_class(custom_scale_factor=0.5, **options)

    output = attention(query=query, key=key, value=value)

    # The default scale is 1/sqrt(head_dim), so pre-multiplying the query
    # by sqrt(head_dim) turns it into a scale of 0.5.
    expected = attention_class(**options)(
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
@pytest.mark.parametrize(
    argnames=("attention_class", "options"),
    argvalues=[
        pytest.param(
            local_attention.LocalAttention1d, {"block_length": 4}, id="1d"
        ),
        pytest.param(
            local_attention.LocalAttention1d,
            {"block_length": 4, "is_causal": True},
            id="causal-1d",
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {
                "grid_shape": (3, 5),
                "query_shape": (2, 3),
                "memory_flange": (1, 1),
            },
            id="2d",
        ),
        pytest.param(
            local_attention.LocalAttention2d,
            {
                "grid_shape": (3, 5),
                "query_shape": (2, 3),
                "memory_flange": (1, 1),
                "is_causal": True,
            },
            id="causal-2d",
        ),
    ],
)
def test_local_attention_preserves_device_and_dtype(
    make_qkv: MakeQKV,
    attention_class: type[torch.nn.Module],
    options: dict[str, object],
    dtype: torch.dtype,
    device: torch.device,
) -> None:
    """Checks that local attention keeps the input device and dtype."""
    query, key, value = (
        tensor.to(device=device, dtype=dtype)
        for tensor in make_qkv(num_queries=15, num_keys=15)
    )

    output = attention_class(**options)(query=query, key=key, value=value)

    assert output.device == query.device
    assert output.dtype == dtype
    assert torch.isfinite(input=output).all()
