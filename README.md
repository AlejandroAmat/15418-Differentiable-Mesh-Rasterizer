# Parallel Differentiable Mesh Rasterization

15-418/618 Final Project, Alejandro Amat.

A parallel differentiable soft rasterizer (SoftRas-style) in CUDA that reconstructs a mesh and its 512x512 texture from multi-view images, starting from a sphere. A sequential C++ implementation serves as the correctness reference and the baseline for all speedups.

The GPU pipeline is fully batched over views and runs entirely on the device:

- **Tile binning:** per-face preprocessing, a CUB scan and a CUB radix sort over only the key bits in use, with 16x16 tiles and every view of the batch in one launch.
- **Fused forward and backward kernels:** faces are staged in shared memory, the loss is computed inside the backward pass, and the colour blend is a one-pass running softmax.
- **Gradient contention:** a warp-level shuffle reduction for vertex gradients, chosen adaptively by face count.
- **Load balance:** sort-key mixing (hashing chunks of faces) to spread work across warps in a tile, an 8x4 warp footprint to reduce SIMD divergence, and launch bounds for occupancy.
- **GPU subdivision:** midpoint subdivision as sort, flag, scan and scatter for edge deduplication.
- **Multi-GPU:** data parallelism over views with an NCCL all-reduce of the gradients.

With 40 views at 2400x2400, 8 RTX A4000s take 18.8 ms per iteration against 37.2 s on the single-threaded CPU, a **1979x** speedup and 6.95x faster than one GPU. The [final report](docs/final_report.pdf) has the full analysis.

## Results

Sunfire (full video: [figures/sunfire_optimization.mp4](figures/sunfire_optimization.mp4))

![sunfire optimization](figures/sunfire_optimization.gif)

Nemesis (full video: [figures/nemesis_optimization.mp4](figures/nemesis_optimization.mp4))

![nemesis optimization](figures/nemesis_optimization.gif)
