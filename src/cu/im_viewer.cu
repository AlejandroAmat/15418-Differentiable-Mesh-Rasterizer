#include "im_viewer.h"
#include <cuda_runtime.h>

// For demo only. LLM Assistance
__device__ __forceinline__ unsigned char sv_to_u8(float x) {
  x = fminf(fmaxf(x, 0.f), 1.f);
  return (unsigned char)(x * 255.f + 0.5f);
}

// One thread per output pixel. Tile size is (w/scale) x (h/scale).
__global__ void k_pack_grid_rgb(unsigned char *out, const float4 *rgba, int w,
                                int h, int count, int cols, int rows,
                                int scale) {
  int tw = w / scale, th = h / scale;
  int gw = cols * tw, gh = rows * th;
  int gx = blockIdx.x * blockDim.x + threadIdx.x;
  int gy = blockIdx.y * blockDim.y + threadIdx.y;
  if (gx >= gw || gy >= gh)
    return;
  int view = (gy / th) * cols + (gx / tw);
  unsigned char r = 255, g = 255, b = 255;
  if (view < count) {
    int x = (gx % tw) * scale, y = (gy % th) * scale;
    float4 p = rgba[(size_t)view * w * h + (size_t)y * w + x];
    r = sv_to_u8(p.x);
    g = sv_to_u8(p.y);
    b = sv_to_u8(p.z);
  }
  size_t o = ((size_t)gy * gw + gx) * 3;
  out[o + 0] = r;
  out[o + 1] = g;
  out[o + 2] = b;
}

void stream_pack_grid_rgb(unsigned char *out_rgb, const float *rgba, int w,
                          int h, int count, int cols, int rows, int scale) {
  int gw = cols * (w / scale), gh = rows * (h / scale);
  dim3 b(16, 16);
  dim3 g((gw + 15) / 16, (gh + 15) / 16);
  k_pack_grid_rgb<<<g, b>>>(out_rgb, (const float4 *)rgba, w, h, count, cols,
                            rows, scale);
}