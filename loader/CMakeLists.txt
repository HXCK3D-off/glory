add_executable(fexprobe main.cpp)
target_include_directories(fexprobe PRIVATE
  ${PROJECT_SOURCE_DIR}/External/fmt/include
  ${PROJECT_SOURCE_DIR}/FEXCore/include
  ${CMAKE_BINARY_DIR}/include)
target_link_libraries(fexprobe PRIVATE FEXCore FEXCore_Base JemallocDummy fmt::fmt Threads::Threads)

add_executable(fexloader loader.cpp)
# The same reason as `victoryloader` below: the log ring installs itself over
# `stdout` with `funopen`, and bionic only declares that under `__USE_BSD`.
target_compile_definitions(fexloader PRIVATE _GNU_SOURCE=1)
target_include_directories(fexloader PRIVATE
  ${PROJECT_SOURCE_DIR}/External/fmt/include
  ${PROJECT_SOURCE_DIR}/FEXCore/include
  ${CMAKE_BINARY_DIR}/include)
target_link_libraries(fexloader PRIVATE FEXCore FEXCore_Base JemallocDummy fmt::fmt Threads::Threads z)

# The same loader, built as the library an Android host loads. Everything the title
# does stays in here; the only thing that crosses the boundary is the host table in
# and the moment a frame is presented out (see bridge.cpp).
add_library(victoryloader SHARED loader.cpp bridge.cpp)
set_target_properties(victoryloader PROPERTIES OUTPUT_NAME "victoryloader" POSITION_INDEPENDENT_CODE ON)
# `_GNU_SOURCE` has to be on the command line: the toolchain's forced headers are
# read before the first line of any source file, and they are what pulls in
# `stdio.h`, so a definition inside the file arrives too late for `fopencookie`.
target_compile_definitions(victoryloader PRIVATE VICTORY_BRIDGE=1 _GNU_SOURCE=1)
# Android packages map these straight out of the APK, and every page-size check
# from Android 15 on wants them aligned for the 16 KB pages the phone uses.
target_link_options(victoryloader PRIVATE -Wl,-z,max-page-size=16384)
target_include_directories(victoryloader PRIVATE
  ${PROJECT_SOURCE_DIR}/External/fmt/include
  ${PROJECT_SOURCE_DIR}/FEXCore/include
  ${CMAKE_BINARY_DIR}/include)
target_link_libraries(victoryloader PRIVATE FEXCore FEXCore_Base JemallocDummy fmt::fmt Threads::Threads z)
