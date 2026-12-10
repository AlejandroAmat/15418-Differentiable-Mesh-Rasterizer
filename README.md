# Parallel Differentiable Mesh Rasterization

15-418/618 Final Project, Alejandro Amat.

This is a SoftRas-style differentiable soft rasterizer, written from scratch in C++ and CUDA. It doesn't do a hard inside/outside test. Instead, every triangle adds a smooth sigmoid of its signed distance to each nearby pixel, and those contributions are blended across faces. That makes the rendered image differentiable with respect to the vertex positions and the texture. The program takes renders of a target mesh from 41 cameras and starts from a textured sphere. It then optimizes the sphere's vertices and a 512x512 texture with Adam until its renders match the target.

## Results

Sunfire (full video: [figures/sunfire_optimization.mp4](figures/sunfire_optimization.mp4))

![sunfire optimization](figures/sunfire_optimization.gif)

Nemesis (full video: [figures/nemesis_optimization.mp4](figures/nemesis_optimization.mp4))

![nemesis optimization](figures/nemesis_optimization.gif)
