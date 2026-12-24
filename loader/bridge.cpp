// The bridge between this loader and an Android host that owns the window.
//
// The host is a shared library of its own (the app's `libvictory_android.so`), so
// the boundary has to be plain C with no C++ types crossing it: a table of function
// pointers in, and two calls out. Everything the title does stays inside this
// library; the only thing that leaves is the moment it wants a frame shown.
//
//   victory_loader_start(game, argc, argv, host)
//       Runs the title on the calling thread until it stops. `host` may outlive the
//       call; every entry in it is optional.
//   victory_loader_stop()
//       Asks the run to stop. Not implemented yet: the run ends when the title
//       stops or faults, which is what the harness relies on today.
//
// The host table is copied, not referenced, so the host may free its own storage
// after the call returns.

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>

struct VictoryLoaderHost {
  void* user;
  // A frame was presented. `width` and `height` are what the title's swap chain
  // was made for; there is no pixel buffer yet, because nothing here renders.
  void (*present)(void* user, uint32_t width, uint32_t height);
  // One line of the loader's own log, for the host's logcat.
  void (*log_line)(void* user, const char* text);
  // The colour the title asked its first render target to be cleared to, in the
  // frame it last recorded. Null until the loader has seen one: the title names
  // it, so this is the first thing about the picture that comes from the title
  // rather than from this host.
  void (*clear)(void* user, float red, float green, float blue, float alpha);
  // A resource the title committed: its D3D12 description as the title wrote it,
  // the memory this process owns for it, and how much of it there is. The host
  // builds its own picture of every resource from these, and never has to guess
  // a size or a format.
  void (*resource)(void* user, uint64_t handle, const uint8_t* description, uint64_t address,
                   uint64_t bytes);
  // A pipeline state: the title's own creation description, byte for byte, so a
  // host builds the pipeline the title named rather than a stand-in.
  void (*pipeline)(void* user, uint64_t handle, const uint8_t* description, uint32_t bytes);

  // The same call, answering what this host's own walk of the description found:
  // 1 both program pairs name a `DXBC` envelope, 2 exactly one does, 3 neither does,
  // 0 nothing was checked. The loader refuses a description it cannot walk, and the
  // title learns what D3D12 tells it at the call rather than at its first draw.
  uint32_t (*pipeline_kind)(void* user, uint64_t handle, const uint8_t* description,
                            uint32_t bytes, uint32_t kind);

  // A shader-visible descriptor heap: the span of placed memory it owns and how many descriptors it holds. The host
  // needs it because a heap is not a resource: no resource line can say whether an address a state names is inside one.
  void (*descriptor_heap)(void* user, uint64_t handle, uint64_t base, uint64_t descriptors, uint32_t flags);
};

int LoaderMain(int argc, char** argv);

namespace {
VictoryLoaderHost GHost {};
bool GHostSet = false;

// The loader says everything it has to say with `printf`, and a process an Android
// activity starts has nowhere for fd 1 to go: whatever it writes there is dropped.
// Under the bridge, fd 1 and fd 2 become a pipe this file drains into the host's
// log, so every line the loader prints in the harness reaches logcat.
//
// A thread drains it rather than a stream writing straight to the log, because
// bionic has no `fopencookie` to replace `stdout` with. The cost of the thread is
// that a line can still be in the pipe when the process ends, and the lines that
// matter most are the ones printed just before the end: a guest fault prints its
// registers and exits. So the exit paths ask for the log to be flushed first, and
// `VictoryLoaderLogFlush` waits until a marker it wrote has come out the other end.
int GLogReadEnd = -1;
std::atomic<uint64_t> GFlushAsked {0};
std::atomic<uint64_t> GFlushSeen {0};

bool IsFlushMarker(const std::string& line, uint64_t* sequence) {
  constexpr char kMarker[] = "@flush ";
  const size_t length = sizeof(kMarker) - 1;
  if (line.compare(0, length, kMarker) != 0) {
    return false;
  }
  *sequence = strtoull(line.c_str() + length, nullptr, 10);
  return true;
}

void DrainHostLog(int readEnd) {
  char chunk[4096];
  std::string pending;
  for (;;) {
    const ssize_t got = read(readEnd, chunk, sizeof(chunk));
    if (got <= 0) {
      break;
    }
    pending.append(chunk, static_cast<size_t>(got));
    size_t newline = 0;
    while ((newline = pending.find('\n')) != std::string::npos) {
      std::string line = pending.substr(0, newline);
      pending.erase(0, newline + 1);
      uint64_t sequence = 0;
      if (IsFlushMarker(line, &sequence)) {
        GFlushSeen.store(sequence, std::memory_order_release);
        continue;
      }
      GHost.log_line(GHost.user, line.c_str());
    }
  }
  if (!pending.empty()) {
    GHost.log_line(GHost.user, pending.c_str());
  }
}

void AttachHostLog() {
  if (GHost.log_line == nullptr) {
    return;
  }
  int fds[2];
  if (pipe(fds) != 0) {
    return;
  }
  // Line buffered, because the point is to see a line as it is printed rather than
  // when four kilobytes have accumulated.
  setvbuf(stdout, nullptr, _IOLBF, 0);
  dup2(fds[1], STDOUT_FILENO);
  dup2(fds[1], STDERR_FILENO);
  close(fds[1]);
  GLogReadEnd = fds[0];
  std::thread(DrainHostLog, fds[0]).detach();
}
} // namespace

// Called from the loader's exit paths: gets every line the loader has printed as
// far as the host's log before the process goes away.
extern "C" void VictoryLoaderLogFlush() {
  if (GLogReadEnd < 0) {
    return;
  }
  const uint64_t sequence = GFlushAsked.fetch_add(1) + 1;
  printf("@flush %llu\n", static_cast<unsigned long long>(sequence));
  fflush(stdout);
  // A second is far more than a drain needs, and this only runs on the way out.
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (GFlushSeen.load(std::memory_order_acquire) < sequence) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
}

// Called from the loader's own code, not from the host.
extern "C" void VictoryLoaderPresent(uint32_t width, uint32_t height) {
  if (GHostSet && GHost.present != nullptr) {
    GHost.present(GHost.user, width, height);
  }
}

extern "C" void VictoryLoaderDescriptorHeap(uint64_t handle, uint64_t base, uint64_t descriptors, uint32_t flags) {
  if (GHostSet && GHost.descriptor_heap != nullptr) {
    GHost.descriptor_heap(GHost.user, handle, base, descriptors, flags);
  }
}

extern "C" void VictoryLoaderResource(uint64_t handle, const uint8_t* description, uint64_t address,
                                      uint64_t bytes) {
  // Counted here as well as at the host: a resource the loader says it committed
  // and this line never sees is a loss before the bridge, and one this line sees
  // and the host does not is a loss in the callback itself.
  static std::atomic<int> arrived {0};
  const int seen = arrived.fetch_add(1);
  if (seen < 64) {
    printf("bridge: resource reached the bridge: 0x%llx, %llu bytes, host %s\n",
           static_cast<unsigned long long>(handle), static_cast<unsigned long long>(bytes),
           (GHostSet && GHost.resource != nullptr) ? "set" : "unset");
    fflush(stdout);
  }
  if (GHostSet && GHost.resource != nullptr) {
    GHost.resource(GHost.user, handle, description, address, bytes);
  }
}

extern "C" void VictoryLoaderPipeline(uint64_t handle, const uint8_t* description, uint32_t bytes) {
  if (GHostSet && GHost.pipeline != nullptr) {
    GHost.pipeline(GHost.user, handle, description, bytes);
  }
}

// The same bytes with the form they arrived in: 1 is the canonical graphics
// description, 2 is a subobject stream, 0 is "this loader did not say". A host
// that predates the entry still gets the bytes through `pipeline`, which is the
// table it knows.
extern "C" uint32_t VictoryLoaderPipelineKind(uint64_t handle, const uint8_t* description,
                                              uint32_t bytes, uint32_t kind) {
  if (!GHostSet) {
    return 0;
  }
  if (GHost.pipeline_kind != nullptr) {
    return GHost.pipeline_kind(GHost.user, handle, description, bytes, kind);
  }
  if (GHost.pipeline != nullptr) {
    GHost.pipeline(GHost.user, handle, description, bytes);
  }
  return 0;
}

extern "C" void VictoryLoaderClear(float red, float green, float blue, float alpha) {
  if (GHostSet && GHost.clear != nullptr) {
    GHost.clear(GHost.user, red, green, blue, alpha);
  }
}

extern "C" int victory_loader_start(const char* game, int argc, char** argv, const VictoryLoaderHost* host) {
  if (host != nullptr) {
    GHost = *host;
    GHostSet = true;
    AttachHostLog();
  }
  if (game == nullptr) {
    return 2;
  }
  // The loader takes the title's path as its first argument, the way the harness
  // runs it on the phone today.
  static char* arguments[64];
  static char name[] = "victoryloader";
  if (argc > 62) {
    argc = 62;
  }
  arguments[0] = name;
  arguments[1] = const_cast<char*>(game);
  for (int i = 0; i < argc; ++i) {
    arguments[i + 2] = argv[i];
  }
  // The loader counts its own name, so the title is the second argument and the
  // count is the program name, the title, and whatever the host passed.
  return LoaderMain(argc + 2, arguments);
}

extern "C" int victory_loader_stop() {
  return 0;
}
