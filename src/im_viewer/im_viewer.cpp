// Sockets first (winsock2.h must come before anything that pulls windows.h)
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
typedef SOCKET sock_t;
static const sock_t BAD_SOCK = INVALID_SOCKET;
static void close_sock(sock_t s) { closesocket(s); }
static const int SEND_FLAGS = 0;
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
typedef int sock_t;
static const sock_t BAD_SOCK = -1;
static void close_sock(sock_t s) {
  shutdown(s, SHUT_RDWR); // also wakes a thread blocked in accept()
  close(s);
}
static const int SEND_FLAGS = MSG_NOSIGNAL; // no SIGPIPE if browser leaves
#endif

// FOR DEMO ONLY. LLM Assistance
#include <cuda_runtime.h>

#include "im_viewer.h"
#include "stb_image_write.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using Frame = std::vector<unsigned char>;

struct StreamViewer::Impl {
  int dev = 0, port = 0, quality = 80, scale = 2;
  double min_dt = 0.1;
  sock_t lsock = BAD_SOCK;

  std::atomic<bool> running{false};
  std::atomic<int> clients{0};

  // controls from the page
  std::atomic<bool> started{false};
  std::atomic<bool> paused{false};
  std::atomic<int> delay_ms{0};
  std::thread acceptor;
  std::mutex workers_mtx;
  std::vector<std::thread> workers;

  // latest frame (immutable once published)
  std::mutex mtx;
  std::condition_variable cv;
  std::shared_ptr<const Frame> frame;
  int fw = 0, fh = 0;
  unsigned long long frame_id = 0;
  std::string info = "waiting for the first frame...";
  Clock::time_point last_frame{};

  // staging
  unsigned char *d_rgb = nullptr;
  size_t d_bytes = 0;
};

namespace {

const char *kPage =
    "<!doctype html><html><head><meta charset='utf-8'>"
    "<title>Soft rasterizer - live</title><style>"
    "body{background:#1e1e1e;color:#ddd;font:14px monospace;margin:0;"
    "text-align:center}#bar{padding:6px;display:flex;gap:12px;"
    "justify-content:center;align-items:center;flex-wrap:wrap}"
    "button{font:14px monospace;padding:4px 14px;cursor:pointer}"
    "img{max-width:100vw;max-height:calc(100vh - 48px)}"
    "</style></head><body><div id='bar'>"
    "<button id='s' onclick=\"c('start')\">Start</button>"
    "<button id='p' onclick='tp()'>Pause</button>"
    "<label>delay/iter <input id='d' type='range' min='0' max='500' "
    "value='0' oninput='sd(this.value)'> <span id='dv'>0</span> ms</label>"
    "<span id='i'>connecting...</span></div>"
    "<img src='/stream'><script>"
    "let P=false;function c(x){fetch('/cmd/'+x).catch(()=>{});}"
    "function tp(){P=!P;c(P?'pause':'resume');"
    "document.getElementById('p').textContent=P?'Resume':'Pause';}"
    "function sd(v){document.getElementById('dv').textContent=v;"
    "c('delay/'+v);}"
    "setInterval(()=>fetch('/info').then(r=>r.text()).then(t=>{"
    "document.getElementById('i').textContent=t;"
    "if(!t.startsWith('waiting'))document.getElementById('s')"
    ".style.display='none';}).catch(()=>{}),500);"
    "</script></body></html>";

bool send_all(sock_t s, const void *data, size_t n) {
  const char *p = (const char *)data;
  while (n > 0) {
    int k = (int)send(s, p, (int)std::min<size_t>(n, 1 << 20), SEND_FLAGS);
    if (k <= 0)
      return false;
    p += k;
    n -= (size_t)k;
  }
  return true;
}

bool send_str(sock_t s, const std::string &str) {
  return send_all(s, str.data(), str.size());
}

void set_timeouts(sock_t s, int ms) {
#ifdef _WIN32
  DWORD t = (DWORD)ms;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, (const char *)&t, sizeof(t));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, (const char *)&t, sizeof(t));
#else
  timeval tv;
  tv.tv_sec = ms / 1000;
  tv.tv_usec = (ms % 1000) * 1000;
  setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
}

void jpg_write_cb(void *ctx, void *data, int size) {
  auto *out = static_cast<std::vector<unsigned char> *>(ctx);
  const unsigned char *p = static_cast<const unsigned char *>(data);
  out->insert(out->end(), p, p + size);
}

// Runs in its own thread for each open /stream connection.
void serve_stream(StreamViewer::Impl *m, sock_t s) {
  m->clients++;
  bool ok = send_str(s, "HTTP/1.1 200 OK\r\n"
                        "Content-Type: multipart/x-mixed-replace; "
                        "boundary=frame\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Connection: close\r\n\r\n");
  unsigned long long seen = 0;
  std::vector<unsigned char> jpg;
  while (ok && m->running) {
    std::shared_ptr<const Frame> f;
    int w = 0, h = 0;
    {
      std::unique_lock<std::mutex> lk(m->mtx);
      m->cv.wait_for(lk, std::chrono::milliseconds(500),
                     [&] { return !m->running || m->frame_id != seen; });
      if (!m->running)
        break;
      if (m->frame_id == seen || !m->frame)
        continue;
      f = m->frame;
      w = m->fw;
      h = m->fh;
      seen = m->frame_id;
    }
    jpg.clear();
    jpg.reserve((size_t)w * h / 4);
    stbi_write_jpg_to_func(jpg_write_cb, &jpg, w, h, 3, f->data(), m->quality);
    char hdr[128];
    snprintf(
        hdr, sizeof(hdr),
        "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
        jpg.size());
    ok = send_str(s, hdr) && send_all(s, jpg.data(), jpg.size()) &&
         send_str(s, "\r\n");
  }
  m->clients--;
  close_sock(s);
}

void accept_loop(StreamViewer::Impl *m) {
  while (m->running) {
    sockaddr_in addr;
    socklen_t len = sizeof(addr);
    sock_t c = accept(m->lsock, (sockaddr *)&addr, &len);
    if (c == BAD_SOCK) {
      if (!m->running)
        break;
      continue;
    }
    set_timeouts(c, 3000);

    char buf[2048];
    int n = (int)recv(c, buf, sizeof(buf) - 1, 0);
    if (n <= 0) {
      close_sock(c);
      continue;
    }
    buf[n] = 0;
    std::string req(buf);
    std::string path = "/";
    size_t a = req.find(' ');
    if (a != std::string::npos) {
      size_t b = req.find(' ', a + 1);
      if (b != std::string::npos)
        path = req.substr(a + 1, b - a - 1);
    }

    if (path.rfind("/stream", 0) == 0) {
      std::lock_guard<std::mutex> lk(m->workers_mtx);
      m->workers.emplace_back(serve_stream, m, c);
    } else if (path.rfind("/cmd/", 0) == 0) {
      std::string cmd = path.substr(5);
      if (cmd == "start")
        m->started = true;
      else if (cmd == "pause")
        m->paused = true;
      else if (cmd == "resume")
        m->paused = false;
      else if (cmd.rfind("delay/", 0) == 0)
        m->delay_ms = std::max(0, std::min(5000, std::atoi(cmd.c_str() + 6)));
      send_str(c, "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                  "Connection: close\r\nContent-Length: 2\r\n\r\nok");
      close_sock(c);
    } else if (path.rfind("/info", 0) == 0) {
      std::string body;
      {
        std::lock_guard<std::mutex> lk(m->mtx);
        body = m->info;
      }
      send_str(c, "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                  "Cache-Control: no-cache\r\nConnection: close\r\n"
                  "Content-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
      close_sock(c);
    } else {
      std::string body = kPage;
      send_str(c, "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n"
                  "Connection: close\r\nContent-Length: " +
                      std::to_string(body.size()) + "\r\n\r\n" + body);
      close_sock(c);
    }
  }
}

} // namespace

StreamViewer::~StreamViewer() { shutdown(); }

bool StreamViewer::init(int port, int cuda_device, int max_fps, int scale,
                        int jpeg_quality) {
  if (m)
    return true;
#ifdef _WIN32
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
    fprintf(stderr, "[stream] WSAStartup failed\n");
    return false;
  }
#endif
  sock_t s = socket(AF_INET, SOCK_STREAM, 0);
  if (s == BAD_SOCK) {
    fprintf(stderr, "[stream] socket() failed\n");
    return false;
  }
  int yes = 1;
  setsockopt(s, SOL_SOCKET, SO_REUSEADDR, (const char *)&yes, sizeof(yes));
  sockaddr_in addr;
  std::memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons((unsigned short)port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); // 127.0.0.1 only
  if (bind(s, (sockaddr *)&addr, sizeof(addr)) != 0 || listen(s, 8) != 0) {
    fprintf(stderr, "[stream] cannot bind/listen on port %d (in use?)\n", port);
    close_sock(s);
    return false;
  }

  m = new Impl();
  m->dev = cuda_device;
  m->port = port;
  m->quality = jpeg_quality;
  m->scale = scale < 1 ? 1 : scale;
  m->min_dt = 1.0 / (max_fps > 0 ? max_fps : 10);
  m->lsock = s;
  m->running = true;
  m->acceptor = std::thread(accept_loop, m);
  printf("[stream] live view on http://localhost:%d  (forward the port when "
         "remote: ssh -L %d:localhost:%d ...)\n",
         port, port, port);
  return true;
}

bool StreamViewer::want_frame() const {
  if (!m || m->clients.load() == 0)
    return false;
  double dt =
      std::chrono::duration<double>(Clock::now() - m->last_frame).count();
  return dt >= m->min_dt;
}

void StreamViewer::update(const float *d_rgba, int w, int h, int count,
                          int iter, double iter_ms) {
  if (!m || count <= 0)
    return;
  m->last_frame = Clock::now();
  cudaSetDevice(m->dev);

  int cols = (int)std::ceil(std::sqrt((double)count));
  int rows = (count + cols - 1) / cols;
  int gw = cols * (w / m->scale), gh = rows * (h / m->scale);
  size_t bytes = (size_t)gw * gh * 3;
  if (bytes > m->d_bytes) {
    cudaFree(m->d_rgb);
    cudaMalloc((void **)&m->d_rgb, bytes);
    m->d_bytes = bytes;
  }
  stream_pack_grid_rgb(m->d_rgb, d_rgba, w, h, count, cols, rows, m->scale);

  auto f = std::make_shared<Frame>(bytes);
  cudaMemcpy(f->data(), m->d_rgb, bytes, cudaMemcpyDeviceToHost);

  char info[160];
  snprintf(info, sizeof(info), "iter %d | %.2f ms/iter | %d viewer(s)%s", iter,
           iter_ms, m->clients.load(), m->paused.load() ? " | PAUSED" : "");
  {
    std::lock_guard<std::mutex> lk(m->mtx);
    m->frame = std::move(f);
    m->fw = gw;
    m->fh = gh;
    m->frame_id++;
    m->info = info;
  }
  m->cv.notify_all();
}

void StreamViewer::wait_for_start() {
  if (!m)
    return;
  {
    std::lock_guard<std::mutex> lk(m->mtx);
    m->info = "waiting for Start...";
  }
  printf("[stream] open http://localhost:%d and press Start\n", m->port);
  fflush(stdout);
  while (m->running && !m->started)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
}

void StreamViewer::throttle() {
  if (!m)
    return;
  while (m->running && m->paused)
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  int d = m->delay_ms.load();
  if (d > 0)
    std::this_thread::sleep_for(std::chrono::milliseconds(d));
}

void StreamViewer::shutdown() {
  if (!m)
    return;
  m->running = false;
  close_sock(m->lsock);
  m->cv.notify_all();
  if (m->acceptor.joinable())
    m->acceptor.join();
  {
    std::lock_guard<std::mutex> lk(m->workers_mtx);
    for (auto &t : m->workers)
      if (t.joinable())
        t.join();
  }
  cudaSetDevice(m->dev);
  cudaFree(m->d_rgb);
#ifdef _WIN32
  WSACleanup();
#endif
  delete m;
  m = nullptr;
}