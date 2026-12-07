# Changelog

All notable changes to this project will be documented in this file.

This project follows [Semantic Versioning](https://semver.org/).

## [0.9.0] - 2026-12-07

### Added

- Added Image Transformer's 1D and 2D local attention mechanisms, ported to
  PyTorch from Tensor2Tensor.
- Made `LocalAttention1d` and `LocalAttention2d` available from `adlers` and
  `adlers.vision`.
- Added 1D and 2D local attention to the benchmark.
- Included Apache 2.0 attribution for the Tensor2Tensor code adapted in this
  release.

## [0.8.0] - 2026-10-09

### Added

- Added XCiT's Cross-Covariance Attention mechanism.
- Added automatic head-count inference and a fixed-temperature option.
- Made `CrossCovarianceAttention` available from `adlers` and `adlers.vision`.
- Added fixed-temperature Cross-Covariance Attention to the benchmark.
- Included Apache 2.0 attribution for the XCiT code adapted in this release.

## [0.7.0] - 2026-09-27

### Added

- Added `strict_mode` to `LinearAttention`.

### Changed

- Attention calls now return only the output tensor. Instead of
  `output, _ = attention(...)`, callable with `output = attention(...)`.
- Relaxed shape validation to let value head dimension to differ from Q and K
  head dim in `strict_mode`.
- ProbSparse and Linear Attention reject nonzero dropout in strict mode and
  ignore it when strict mode is off.

### Removed

- Removed `output_attention_scores` from the attention constructors. Attention
  weights are no longer available through the public API.

## [0.6.0] - 2026-09-19

### Added

- Added Linear Attention from *Transformers are RNNs*, with non-causal and
  causal modes.
- Added compact boolean key-padding masks for Linear Attention.
- Added compiled CPU and CUDA operations for causal Linear Attention.
- Added Linear Attention to the attention benchmark.
- Made `LinearAttention` available from `adlers` and `adlers.nlp`.
- Included the MIT licenses and attribution for the fast-transformers and
  NVIDIA code adapted in this release.

### Changed

- Switched the build backend from uv_build to setuptools to compile the native
  extensions.
- Configured ADLERS to compile its extensions against the installed PyTorch
  version.

## [0.5.0] - 2026-08-17

### Added

- Added Informer's ProbSparse attention mechanism for causal self-attention
  and non-causal cross-attention, with optional attention weights.
- Made `ProbSparseAttention` available from `adlers` and
  `adlers.time_series`.
- Included the Apache 2.0 license and attribution for the Informer code
  adapted in this release.

## [0.4.0] - 2026-07-25

### Added

- Enhanced cross-attention support by allowing query length to differ from the
  key and value lengths.
- Added support for 4D attention masks that broadcast across heads.

### Changed

- Replaced `use_mask` with `is_causal`, separating causal masking from
  supplied attention masks.
- Renamed the forward mask argument to `attn_mask`.
- Applied supplied attention masks independently of causal masking and combined
  both restrictions when they are used together.
- Kept supported masks in broadcastable shapes instead of expanding them
  across every batch and head.
- Tightened shape validation for query, key, value, and attention masks.

### Fixed

- Returned zeros for fully masked query rows in the `einsum` backend instead
  of NaNs.
- Added validation for mismatched or incorrectly shaped query, key, and value
  tensors instead of relying on PyTorch to reject them.

## [0.3.0] - 2026-07-15

### Changed

- Renamed the distribution from `torch-attention` to `adlers`.
- Renamed the Python import package from `torch_attention` to `adlers`.
- Rebranded the project as ADLERS.

## [0.2.0] - 2026-07-11

### Added

- Added an `sdpa` backend for `ScaledDotProductAttention`, delegating to
  PyTorch's native scaled dot-product attention implementation.
- Exported `ScaledDotProductAttention` from the package root.

### Changed

- Documented selectable scaled dot-product attention backends.
- Made attention validation helpers static methods.

### Fixed

- Required attention masks to use `torch.bool` so mask semantics stay
  consistent across backends.
- Used the distribution name when reading package version metadata.

## [0.1.1] - 2026-05-22

### Changed

- Moved the package to a `src/` layout.
- Switched the build backend from Poetry to uv.
- Replaced the Poetry lockfile with a uv lockfile.
- Modernized dependency metadata and added uv dependency groups.
- Added separate CPU and CUDA PyTorch dependency groups for local development.
- Replaced flake8 with Ruff linting.
- Tightened mypy configuration.
- Added pre-commit hooks for Ruff, isort, and Black.
- Added tox environments for linting, type checking, building, and tests.
- Added terminal coverage reporting to pytest.

### Removed

- Removed flake8 configuration.
