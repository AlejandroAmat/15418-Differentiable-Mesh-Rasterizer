#pragma once
// LLM Assisted (Generated) code only for Demo purposes

// Live viewer over HTTP: serves the soft rasterizer's preview renders as an
// MJPEG stream. Open http://localhost:<port> in a browser (through an SSH
// tunnel / VS Code port forwarding when running on a remote server).
// No window or display needed, works headless.
class StreamViewer {
public:
  StreamViewer() = default;
  ~StreamViewer();
  StreamViewer(const StreamViewer &) = delete;
  StreamViewer &operator=(const StreamViewer &) = delete;

  // port: TCP port, bound to 127.0.0.1 only.
  // cuda_device: GPU that holds the render targets passed to update().
  // max_fps: frames per second sent at most. scale: 1 = full resolution,
  // 2 = half resolution per view (faster to encode and send).
  bool init(int port, int cuda_device, int max_fps = 10, int scale = 2,
            int jpeg_quality = 80);

  // True if a browser is connected and enough time has passed since the
  // last frame. Check it before rendering the preview, so nothing is
  // rendered when nobody is watching.
  bool want_frame() const;

  // d_rgba: count views of w*h float4 (RGBA), back to back (the soft
  // rasterizer's render targets). Device pointer on cuda_device.
  void update(const float *d_rgba, int w, int h, int count, int iter,
              double iter_ms);

  // Blocks until "Start" is pressed in the browser page.
  void wait_for_start();

  // Call once per iteration (outside the timed region): blocks while
  // paused from the page, then sleeps the per-iteration delay set with the
  // page's slider (0 = full speed).
  void throttle();

  void shutdown();

  struct Impl;

private:
  Impl *m = nullptr;
};

// CUDA side (stream_kernels.cu): packs `count` float4 views into one RGB8
// grid of cols x rows tiles, downsampled by `scale`.
void stream_pack_grid_rgb(unsigned char *out_rgb, const float *rgba, int w,
                          int h, int count, int cols, int rows, int scale);
