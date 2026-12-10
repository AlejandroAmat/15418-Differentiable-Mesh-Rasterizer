#include "device_buffer.h"
#include "geometry.h"
#include "im_viewer.h"
#include "image.h"
#include "loss.h"
#include "mesh.h"
#include "optimizer.h"
#include "optimizer_cu.h"
#include "persp_camera.h"
#include "soft_raster.h"
#include "soft_raster_cu.h"
#include "structs_cu.h"
#include "texture.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <thread>

#ifdef USE_NCCL
#include <nccl.h>
#endif

struct GpuCtx {
  int id_device;
  SoftRasterizerCUDA raster;
  MeshCUDA mesh;
  TextureCUDA tex;
  AdamCUDA mesh_optim, tex_optim;

  GpuCtx(int d, int w, int h, int views, float lr, float lr_tex)
      : id_device(d), raster(w, h, views), mesh_optim(lr), tex_optim(lr_tex) {}
};

int main(int argc, char **argv) {
  setenv("CUDA_MODULE_LOADING", "EAGER", 0);

  std::string dataset = (argc > 1) ? argv[1] : "demon";
  int CUDA_BATCH_SIZE = (argc > 2) ? std::stof(argv[2]) : 20;
  int num_gpus = (argc > 3) ? std::stof(argv[3]) : 1;
  int port = (argc > 4) ? std::stoi(argv[4]) : 0;
  bool generate = (argc > 5) && std::string(argv[5]) == "generate";
  float lambda = (argc > 6) ? std::stof(argv[6]) : 420.0f;
  std::string run = (argc > 6) ? argv[6] : "420";

  SoftRasterizerCPU raster;

  int n_views = 41;
  int n_iters = 600;

  float scale;

  int views_per_gpu = BATCH_SIZE / num_gpus;
  if (num_gpus > 1)
    CUDA_BATCH_SIZE = views_per_gpu;
  int rounds = views_per_gpu / CUDA_BATCH_SIZE;

  std::string path = "../data/" + dataset + "/";

  std::filesystem::create_directories(path + "train_views");
  std::filesystem::create_directories(path + "render_views");
  std::filesystem::create_directories(path + "opt_views");
  std::string out_dir = path + "opt_views/lambda_" + run + "/";
  std::filesystem::create_directories(out_dir);

// NCLL comm
#ifdef USE_NCCL

  std::vector<ncclComm_t> comms(num_gpus);
  std::vector<int> devices(num_gpus);
  std::iota(devices.begin(), devices.end(), 0);

  if (num_gpus > 1)
    ncclCommInitAll(comms.data(), num_gpus, devices.data());

#endif

#ifdef USE_NCCL
  const char *nccl_str = "ON";
#else
  const char *nccl_str = "OFF";
#endif
  printf("--- config ---\n"
         "dataset:        %s\n"
         "num_gpus:       %d\n"
         "n_views:        %d\n"
         "BATCH_SIZE:     %d (views/iter, total)\n"
         "views_per_gpu:  %d\n"
         "CUDA_BATCH:     %d (views/call)\n"
         "rounds/gpu:     %d\n"
         "lambda:         %.2f\n"
         "n_iters:        %d\n"
         "resolution:     %dx%d\n"
         "NCCL:           %s\n"
         "================\n",
         dataset.c_str(), num_gpus, n_views, BATCH_SIZE, views_per_gpu,
         CUDA_BATCH_SIZE, rounds, lambda, n_iters, WIDTH, HEIGHT, nccl_str);

  // GT
  Mesh gt_mesh;
  load_obj(path + dataset + ".obj", gt_mesh);
  Vec3F c = gt_mesh.get_center_bbox(scale);
  for (Vec3F &v : gt_mesh.vertices())
    v = (v - c) * (1.0f / scale);

  Vec3F center{0, 0, 0};
  scale = 1.0f;
  Texture gt_tex;
  gt_tex.load(path + "material_0.png");

  //------- Optim ----------
  // :::::Mesh:::
  // host
  Mesh opt_mesh;
  create_sphere(opt_mesh, center, 0.8 * scale, NUM_FACES_START);
  compute_sphere_uvs(opt_mesh, center);

  //:::::::::::::::
  //::::Text::::::
  // host
  Texture opt_tex;
  opt_tex.init(512, 512, 0.5f);

  // ADAM params
  float lr_tex = 0.02f;
  float lr = 0.0060f;
  int tex_start = 50;

  // random batches
  std::vector<int> order(n_views);
  std::iota(order.begin(), order.end(), 0);
  std::mt19937 rng(42);

  // GT
  std::vector<Image> gt_views;

  int last_subdiv = -50;
  std::vector<CameraCUDA> device_cams;

  for (int i = 0; i < n_views; i++) {
    // create cam
    PerspectiveCamera cam(
        WIDTH, HEIGHT,
        Mat3{WIDTH, 0, WIDTH / 2, 0, HEIGHT, HEIGHT / 2, 0, 0, 1});

    cam.set_pos({center.x(), center.y(), center.z()});
    cam.update_pos(i, n_views, scale * 1.2);
    cam.look_at(center);

    raster.add_camera(cam);

    CameraCUDA device_cam;
    device_cam.from_cam(cam);
    device_cams.push_back(device_cam);

    if (generate) {
      raster.set_sigma(0.1f);
      raster.forward(gt_mesh, gt_tex, i);
      raster.get_image().write_png(path + "train_views/out_" +
                                   std::to_string(i) + ".png");
    }

    Image gt(WIDTH, HEIGHT, 4);
    gt.read_png(path + "train_views/out_" + std::to_string(i) + ".png");
    gt_views.push_back(std::move(gt));
  }

  std::vector<GpuCtx *> gpu_ctxs(num_gpus);
  for (int gpu = 0; gpu < num_gpus; gpu++) {
    cudaSetDevice(gpu);
    gpu_ctxs[gpu] = new GpuCtx(gpu, WIDTH, HEIGHT, CUDA_BATCH_SIZE, lr, lr_tex);
    GpuCtx &ctx = *gpu_ctxs[gpu];
    ctx.raster.add_cameras(device_cams);
    ctx.tex.upload_to_device(opt_tex);
    ctx.mesh.upload_to_device(opt_mesh);
    ctx.raster.init_allocate(n_views, (int)opt_mesh.faces().size(), gt_views,
                             opt_mesh.vertices().size());

    ctx.mesh_optim.resize(ctx.mesh.n_verts * 3);
    ctx.tex_optim.resize((size_t)ctx.tex.w * ctx.tex.h * 3);
  }

  // for demo,  liveserver
  StreamViewer viewer;
  SoftRasterizerCUDA *preview = nullptr;
  std::vector<int> preview_views = {0, 7, 14, 26};
  cudaSetDevice(0);
  preview = new SoftRasterizerCUDA(WIDTH, HEIGHT, 4);
  preview->init_allocate(n_views, (int)opt_mesh.faces().size(), gt_views,
                         opt_mesh.vertices().size());
  preview->set_sigma(0.06f);
  bool live = port && viewer.init(port, 0);
  if (live)
    viewer.wait_for_start();

  auto snapshot = [&](const std::string &tag) {
    cudaSetDevice(0);
    GpuCtx &v0 = *gpu_ctxs[0];
    preview->forward(v0.mesh, v0.tex, preview_views, 0);
    Image img(WIDTH, HEIGHT, 4);
    for (int k = 0; k < (int)preview_views.size(); k++) {
      preview->get_image(k, img);
      img.write_png(out_dir + tag + "_view" + std::to_string(preview_views[k]) +
                    ".png");
    }
  };
  snapshot("iter_start");

  for (int iter = 0; iter < n_iters; iter++) {
    // Info seen by all GPUs
    //-------------subdivision updates--------------
    if (iter == 160 || iter == 240 || iter == 320) {

      lr *= 0.9;

      // gpu
      cudaSetDevice(0);
      GpuCtx &cx0 = *gpu_ctxs[0];
      cx0.raster.subdivide_midpoint(cx0.mesh);
      opt_mesh.vertices().resize(cx0.mesh.n_verts);
      opt_mesh.faces().resize(cx0.mesh.n_faces);
      opt_mesh.faces_uvs().resize(cx0.mesh.n_faces);
      opt_mesh.uvs().resize(cx0.mesh.uvs.n / 2);

      cx0.mesh.verts.get_from_device((float *)opt_mesh.vertices().data());
      cx0.mesh.faces.get_from_device((int *)opt_mesh.faces().data());
      cx0.mesh.faces_uvs.get_from_device((int *)opt_mesh.faces_uvs().data());
      cx0.mesh.uvs.get_from_device((float *)opt_mesh.uvs().data());

      for (int gpu = 0; gpu < num_gpus; gpu++) {
        cudaSetDevice(gpu);
        GpuCtx &cx = *gpu_ctxs[gpu];
        cx.mesh.upload_to_device(opt_mesh);
        cx.raster.realloc(cx.mesh.n_faces, cx.mesh.n_verts);
        cx.mesh_optim.set_lr(lr);
        cx.mesh_optim.resize(cx.mesh.n_verts * 3);
      }

      lambda *= 2;
      last_subdiv = iter;

      if (preview) {
        cudaSetDevice(0);
        preview->realloc(gpu_ctxs[0]->mesh.n_faces, gpu_ctxs[0]->mesh.n_verts);
      }
    }

    if (iter > 400 && iter % 30 == 0) {
      lambda *= 0.99;
    }

    int since = iter - last_subdiv;
    float warm = std::min(1.0f, 0.1f + since / 10.0f);
    float t = std::min(iter / 200.0f, 1.0f);

    std::shuffle(order.begin(), order.end(), rng);

    float w_rgb = (iter >= tex_start) ? 1.0f : 0.0f;

    // Per-GPU work
    // encapsualte in lambda as we use many local variables..

    auto per_gpu_work = [&](int gpu_id) {
      cudaSetDevice(gpu_id);
      GpuCtx &ctx = *gpu_ctxs[gpu_id];

      ctx.raster.set_sigma(7.0f * std::pow(0.1f / 12.0f, t));
      ctx.mesh_optim.set_lr(lr * warm);

      ctx.mesh.grads.set_zero();
      ctx.tex.grads.set_zero();

      for (int b = 0; b < rounds; ++b) {

        ctx.raster.forward(ctx.mesh, ctx.tex, order,
                           gpu_id * views_per_gpu + b * CUDA_BATCH_SIZE);
        ctx.raster.backward(ctx.mesh, ctx.tex, order,
                            gpu_id * views_per_gpu + b * CUDA_BATCH_SIZE,
                            w_rgb);
      }

// Here we need a reduction so all the gpus have the complete gradient
#ifdef USE_NCCL
      if (num_gpus > 1) {
        ncclAllReduce(ctx.mesh.grads.ptr, ctx.mesh.grads.ptr,
                      ctx.mesh.n_verts * 3, ncclFloat, ncclSum, comms[gpu_id],
                      0);
        if (iter >= tex_start)
          ncclAllReduce(ctx.tex.grads.ptr, ctx.tex.grads.ptr,
                        (size_t)ctx.tex.w * ctx.tex.h * 3, ncclFloat, ncclSum,
                        comms[gpu_id], 0);
      }
#endif

      ctx.raster.laplacian_reg(ctx.mesh, lambda);
      ctx.mesh_optim.step(ctx.mesh.verts.ptr, ctx.mesh.grads.ptr,
                          ctx.mesh.n_verts * 3);
      if (iter >= tex_start)
        ctx.tex_optim.step(ctx.tex.data.ptr, ctx.tex.grads.ptr,
                           (size_t)ctx.tex.w * ctx.tex.h * 3);

      cudaDeviceSynchronize();
    };

    auto start_gpu = std::chrono::high_resolution_clock::now();
    if (num_gpus == 1) {
      per_gpu_work(0);
    } else {
      std::vector<std::thread> threads;
      for (int gpu = 0; gpu < num_gpus; gpu++)
        threads.emplace_back(per_gpu_work, gpu);
      for (auto &th : threads)
        th.join();
    }

    auto end_gpu = std::chrono::high_resolution_clock::now();

    if (iter == 120 || iter == 240 || iter == n_iters - 1)
      snapshot("iter" + std::to_string(iter));

    if (live && viewer.want_frame()) {
      float ms =
          std::chrono::duration<float, std::milli>(end_gpu - start_gpu).count();
      cudaSetDevice(0);
      GpuCtx &v0 = *gpu_ctxs[0];
      preview->forward(v0.mesh, v0.tex, preview_views, 0);
      viewer.update(preview->render_targets(), WIDTH, HEIGHT, 4, iter, ms);
    }

    if (live)
      viewer.throttle();
  }

// free
#ifdef USE_NCCL
  if (num_gpus > 1)
    for (auto &cm : comms)
      ncclCommDestroy(cm);
#endif
  for (int gpu = 0; gpu < num_gpus; gpu++) {
    cudaSetDevice(gpu);
    delete gpu_ctxs[gpu];
  }
}