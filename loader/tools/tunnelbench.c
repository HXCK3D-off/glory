// What `adb reverse` can actually carry, measured from the phone.
//
// Three shapes of the same traffic, so the difference between them is the
// per-request cost and not an opinion:
//
//   once  a fresh TCP connection per range, recv until the server closes
//         (what the loader did: 0.31 MB/s)
//   keep  one connection, keep-alive, exactly Content-Length bytes per range
//   bulk  one range of the whole size, one connection
//
// usage: tunnelbench <host> <port> <path> <mode> <requests> <bytes>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

static double Now(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static int Dial(const char* host, int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  int buf = 4 << 20;
  setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
  struct sockaddr_in a;
  memset(&a, 0, sizeof(a));
  a.sin_family = AF_INET;
  a.sin_port = htons((unsigned short)port);
  if (inet_pton(AF_INET, host, &a.sin_addr) != 1) { close(fd); return -1; }
  if (connect(fd, (struct sockaddr*)&a, sizeof(a)) != 0) { close(fd); return -1; }
  return fd;
}

static int SendAll(int fd, const char* p, size_t n) {
  while (n) {
    ssize_t s = send(fd, p, n, 0);
    if (s <= 0) return 0;
    p += s; n -= (size_t)s;
  }
  return 1;
}

// Reads exactly n bytes.
static long long ReadExact(int fd, unsigned char* p, size_t n) {
  size_t got = 0;
  while (got < n) {
    ssize_t r = recv(fd, p + got, n - got, 0);
    if (r <= 0) return (long long)got;
    got += (size_t)r;
  }
  return (long long)got;
}

// Reads until the peer closes.
static long long ReadUntilClose(int fd, unsigned char* p, size_t cap) {
  size_t got = 0;
  for (;;) {
    ssize_t r = recv(fd, p + got, cap - got, 0);
    if (r <= 0) return (long long)got;
    got += (size_t)r;
    if (got == cap) return (long long)got;
  }
}

// Returns the body length, or -1. `head` receives the response header.
static long long OneRequest(int fd, const char* path, unsigned long long off,
                            unsigned long long len, int keep, unsigned char* buf,
                            size_t cap, char* head, size_t headcap) {
  char req[512];
  int n = snprintf(req, sizeof(req),
                   "GET /%s HTTP/1.1\r\nHost: 127.0.0.1\r\nRange: bytes=%llu-%llu\r\n"
                   "Connection: %s\r\n\r\n",
                   path, off, off + (len ? len - 1 : 0), keep ? "keep-alive" : "close");
  if (!SendAll(fd, req, (size_t)n)) return -1;

  size_t have = 0;
  size_t end = 0;
  for (;;) {
    if (have >= 4) {
      for (size_t i = 0; i + 3 < have; ++i) {
        if (buf[i] == '\r' && buf[i + 1] == '\n' && buf[i + 2] == '\r' && buf[i + 3] == '\n') {
          end = i + 4;
          break;
        }
      }
      if (end) break;
    }
    if (have == cap) return -1;
    ssize_t r = recv(fd, buf + have, cap - have, 0);
    if (r <= 0) return -1;
    have += (size_t)r;
  }
  size_t hcopy = end < headcap ? end : headcap - 1;
  memcpy(head, buf, hcopy);
  head[hcopy] = 0;

  long long content = -1;
  for (char* line = strstr(head, "Content-Length:"); line; line = NULL) {
    content = atoll(line + 15);
  }
  if (content < 0) return -1;

  size_t body_have = have - end;
  if ((long long)body_have > content) body_have = (size_t)content;
  size_t need = (size_t)content - body_have;
  if (need) {
    long long extra = ReadExact(fd, buf + have, need);
    if (extra < 0 || (size_t)extra != need) return -1;
  }
  return content;
}

int main(int argc, char** argv) {
  if (argc < 7) {
    fprintf(stderr, "usage: %s <host> <port> <path> <once|keep|bulk> <requests> <bytes>\n", argv[0]);
    return 2;
  }
  const char* host = argv[1];
  int port = atoi(argv[2]);
  const char* path = argv[3];
  const char* mode = argv[4];
  int requests = atoi(argv[5]);
  unsigned long long bytes = strtoull(argv[6], NULL, 10);

  const size_t cap = (size_t)bytes + 65536;
  unsigned char* buf = malloc(cap);
  char head[4096];
  if (!buf) return 3;

  int keep = strcmp(mode, "once") != 0;
  int fd = Dial(host, port);
  if (fd < 0) { fprintf(stderr, "connect failed\n"); return 4; }

  double begin = Now();
  unsigned long long moved = 0;
  int failures = 0;
  double worst = 0;
  for (int i = 0; i < requests; ++i) {
    unsigned long long off = (unsigned long long)i * bytes;
    double t0 = Now();
    long long got = OneRequest(fd, path, off, bytes, keep, buf, cap, head, sizeof(head));
    double dt = Now() - t0;
    if (dt > worst) worst = dt;
    if (got < 0) {
      failures++;
      close(fd);
      fd = Dial(host, port);
      if (fd < 0) break;
      continue;
    }
    moved += (unsigned long long)got;
    if (!keep) {
      close(fd);
      fd = Dial(host, port);
      if (fd < 0) break;
    }
  }
  double elapsed = Now() - begin;
  if (fd >= 0) close(fd);

  printf("mode=%s path=%s requests=%d bytes_per_request=%llu moved=%llu elapsed=%.3fs "
         "rate=%.2f MB/s mean_request=%.1f ms worst_request=%.1f ms failures=%d\n",
         mode, path, requests, bytes, moved, elapsed,
         elapsed > 0 ? (double)moved / elapsed / 1e6 : 0.0,
         requests ? elapsed / requests * 1000.0 : 0.0, worst * 1000.0, failures);
  free(buf);
  return failures ? 5 : 0;
}
