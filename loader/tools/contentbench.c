// Drives the loader's own content path, in the loader's own library, without the
// title and without the APK.
//
//   contentbench <mode> <path> <count> <bytes> [out]
//
//   bench   read `count` ranges of `bytes` forward from zero, through FileRange
//   dump    read one range and write it to `out`, so it can be compared with the
//           file it came from
//
// The content source comes from the environment, the way the launcher sets it:
//   GDK_CONTENT_MODE   local | stream | fallback
//   GDK_CONTENT_HOST   default 127.0.0.1
//   GDK_CONTENT_PORT   default 7137
//   GDK_CONTENT_DIR    the phone's own copy of the dump, for `local`
//
// `victory_loader_start` takes the title's path as the loader's argv[1], so the
// mode word goes there and the rest follows it.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int victory_loader_start(const char* game, int argc, char** argv, const void* host);
extern void CapySetContentSource(int mode, const char* directory, const char* host, int port);

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s <bench|dump> <path> <count> <bytes> [out]\n", argv[0]);
    return 2;
  }
  const char* mode = argv[1];
  const char* path = argv[2];
  const char* count = argv[3];
  const char* bytes = argv[4];

  const char* where = getenv("GDK_CONTENT_MODE");
  const int source = where != NULL && strcmp(where, "stream") == 0 ? 1
                   : where != NULL && strcmp(where, "fallback") == 0 ? 2
                                                                        : 0;
  const char* host = getenv("GDK_CONTENT_HOST");
  const char* port = getenv("GDK_CONTENT_PORT");
  const char* directory = getenv("GDK_CONTENT_DIR");
  CapySetContentSource(source, directory, host != NULL ? host : "127.0.0.1",
                       port != NULL ? atoi(port) : 7137);

  char* arguments[8];
  int passed = 0;
  arguments[passed++] = (char*)path;
  arguments[passed++] = (char*)count;
  arguments[passed++] = (char*)bytes;
  if (strcmp(mode, "dump") == 0) {
    if (argc < 6) {
      fprintf(stderr, "dump needs an output path\n");
      return 2;
    }
    arguments[passed++] = argv[5];
  }
  const char* word = strcmp(mode, "dump") == 0 ? "--content-dump" : "--content-bench";
  return victory_loader_start(word, passed, arguments, NULL);
}
