# KIWI

**Kernel-Initiated Workload-defined Invocations**

KIWI lets GPU kernels invoke host functions on AMD Instinct GPUs with
**sub-microsecond** one-way latency, as fast as raw PCIe stores. Its core
provides GPU/host queues and workload-defined callback invocation. P2P
communication and expert-parallel (EP) dispatch/combine are **prototype
applications built on the invocation layer**, not parts of the core.

KIWI is described in the paper
[A Fast, Programmable GPU-to-CPU Invocation Layer for GPU-Initiated Communication](https://arxiv.org/abs/2611.23848)
(arXiv:2611.23848). Please [cite it](#citation) if you use KIWI in your work.

## Supported hardware

The HIP/C++ queue and invocation core has been tested on these GPUs:

| GPU | Architecture (`HIP_ARCHITECTURES`) |
| --- | --- |
| MI250X | `gfx90a` |
| MI300X | `gfx942` |
| MI308X | `gfx942` |
| MI355X | `gfx950` |
| Radeon PRO W7900 (native wave32, C++ core) | `gfx1100` |
| Radeon RX 9070 XT (native wave32, C++ core) | `gfx1201` |

## Performance

On MI300X with ROCm 7.2, a GPU→CPU→GPU round trip through a KIWI queue takes
1.92 µs (p50), under 1 µs each way. That matches a raw PCIe round trip (a
plain store and poll each way, with no queue logic). The benchmark is in
[benchmarks/queue_baselines](benchmarks/queue_baselines/README.md).

The prototype P2P and EP applications built on KIWI also show lower latency
than existing GPU-initiated communication libraries for small messages.
See the [paper](https://arxiv.org/abs/2611.23848) for the full evaluation.

## Layout

```text
include/kiwi/queue/          Core queue headers
include/kiwi/invoke/         Header-only invocation layer
src/queue/               Compiled queue implementation
tests/{queue,invoke}/     Core correctness tests
tests/python/            Optional FlyDSL and Triton invoke tests
tests/layout/            Host-only build/wrapper layout checks
python/                  Optional FlyDSL and Triton invoke frontends
benchmarks/              Core queue/invocation and hardware benchmarks
examples/                Core usage examples
apps/p2p/                P2P sources, headers, tests, benchmarks
apps/ep/                 EP sources, headers, tests, benchmarks, python/
apps/common/topology/    Existing support shared only by the applications
cmake/                   Shared build helpers
scripts/                 Application benchmark/correctness launchers
docker/                  EP benchmark image
docs/                    Core API, FlyDSL, and EP benchmark-image guides
```

Public APIs use `kiwi::queue`, `kiwi::invoke`, `kiwi::p2p`, and `kiwi::ep`.
Application headers remain beside their sources.

## Build the core

Requirements: CMake 3.21+, a C++17/ROCm HIP toolchain, and ROCr extended-scope
fine-grained host memory support for queue allocation.

```bash
cmake -S . -B build/core
cmake --build build/core -j
```

This default builds only `kiwi_queue` and `kiwi_invoke`, without fetching LCI or
requiring MPI, PyTorch, GoogleTest, or CLI11. CMake detects the GPU
architecture with `rocminfo`; on a machine without a GPU, pass
`-DHIP_ARCHITECTURES=<arch>` from the table above (otherwise it falls back to
`gfx942`). Disable `KIWI_BUILD_INVOKE` for queues alone.

Core tests, benchmarks, and examples are opt-in:

```bash
cmake -S . -B build/core-tests \
  -DKIWI_BUILD_TESTS=ON -DKIWI_BUILD_BENCHMARKS=ON
cmake --build build/core-tests -j
ctest --test-dir build/core-tests --output-on-failure
```

Tests fetch GoogleTest; benchmarks fetch CLI11. `KIWI_BUILD_EXAMPLES=ON`
enables examples. The optional SDMA example additionally needs ROCm-XIO and MPI;
set `KIWI_BUILD_INVOKE_SDMA_PING_PONG=OFF` for only the small core examples.
See the [core API guide](docs/core.md).

`KIWI_BUILD_FLYDSL=ON` builds the optional pure-Python `kiwi_flydsl` package
so FlyDSL kernels can invoke callbacks registered on a C++ invoke context, and
adds `test_flydsl_invoke` to CTest when tests are enabled. It requires
invocation, Python 3, and FlyDSL; its tests also need pybind11. See the
[FlyDSL invoke guide](docs/flydsl.md).

## Build applications

Both applications are off by default and can be enabled independently:

```bash
# P2P only
cmake -S . -B build/p2p -DKIWI_BUILD_P2P=ON
# EP only (does not build or depend on kiwi_p2p)
cmake -S . -B build/ep -DKIWI_BUILD_EP=ON
# Both apps, with their tests and benchmarks
cmake -S . -B build/apps -DKIWI_BUILD_P2P=ON -DKIWI_BUILD_EP=ON \
  -DKIWI_BUILD_TESTS=ON -DKIWI_BUILD_BENCHMARKS=ON
cmake --build build/apps -j
ctest --test-dir build/apps --output-on-failure
```

Application builds require invocation and fetch LCI. Their tests/benchmarks
require MPI and CLI11. `KIWI_BUILD_PYTHON=ON` adds EP's `kiwi_ep_ext` binding
and requires `KIWI_BUILD_EP=ON`, PyTorch, and pybind11.
`KIWI_BUILD_TRITON=ON` adds the optional Triton frontend (`kiwi_triton`); it
requires Python, PyTorch, Triton, pybind11, and a HIP runtime, but does not
enable either application.
The test and benchmark options apply to the core and every enabled application.

All configurations use the root CMake entry point. External dependency
overrides such as `FETCHCONTENT_SOURCE_DIR_LCI`, `FETCHCONTENT_SOURCE_DIR_CLI11`,
and `FETCHCONTENT_SOURCE_DIR_GOOGLETEST` are available.

See the [application guide](apps/README.md) for APIs and benchmark details.
See the [Python frontend guide](python/README.md) for the Triton frontend,
its tests and benchmarks.

Agent instructions follow the same ownership boundary: repository-wide and
core guidance is in `AGENTS.md`, while application-specific guidance is in
`apps/AGENTS.md`.

## Validation and containers

Run wrappers from the KIWI root. The container wrapper mounts the **whole KIWI
checkout** at `/workspace/kiwi`; `KIWI_REPO` and `--kiwi` refer to the KIWI
root:

```bash
scripts/ep_bench/run_container.sh -- bash
python3 -m unittest discover -s tests/layout -v
```

EP build artifacts are under `build/<configuration>/apps/ep/`, with Python
bindings under `apps/ep/python/` inside that build directory. P2P artifacts are
under `apps/p2p/`; core test/benchmark artifacts are under `tests/` and
`benchmarks/`.

Follow the [EP benchmark image guide](docs/ep-benchmark-image.md) for GPU
validation. Full MORI compatibility requires an importable built official MORI package and
execution of the full matrix; unavailable or skipped tests are not passes.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@misc{yan2026kiwi,
  title         = {A Fast, Programmable GPU-to-CPU Invocation Layer for GPU-Initiated Communication},
  author        = {Jiakun Yan and Shiksha Patel and David Sidler and Gengyu Rao and Brandon Potter and Bradford Beckmann},
  year          = {2026},
  eprint        = {2611.23848},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DC},
  url           = {https://arxiv.org/abs/2611.23848}
}
```

## License

KIWI is released under the [MIT license](LICENSE). A few queue-baseline
adapters under `benchmarks/queue_baselines/adapters/` contain portions adapted
from MSCCL++, UCCL, RCCL, NVSHMEM and PyTorch; those portions keep their
original licenses and are listed in [NOTICES.txt](NOTICES.txt).
