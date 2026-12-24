# The SpacemiT OHOS toolchain targets a Linux kernel with a musl sysroot.
include("${CMAKE_CURRENT_LIST_DIR}/riscv64.toolchain.cmake")
set(CMAKE_C_COMPILER "${RISCV_TOOLCHAIN_ROOT}/bin/clang")
set(CMAKE_ASM_COMPILER "${CMAKE_C_COMPILER}")
set(CMAKE_CXX_COMPILER "${RISCV_TOOLCHAIN_ROOT}/bin/clang++")
set(CMAKE_STRIP "${RISCV_TOOLCHAIN_ROOT}/bin/llvm-strip")

# The OHOS musl sysroot does not provide the strtoull_l/strtoll_l used by FlatBuffers.
add_compile_definitions(__OHOS__ FLATBUFFERS_LOCALE_INDEPENDENT=0)

set(spacemit_arch "-march=rv64gcv_zfh_zvfh_zba_zicbop_zihintpause_xsmtvdotii -mabi=lp64d")
set(spacemit_link "-fuse-ld=lld -Wl,-z,stack-size=16777216")
set(spacemit_libcxx "-stdlib=libc++ -static-libstdc++ -Wl,--push-state,-Bstatic -lc++ -lc++abi -Wl,--pop-state")
set(CMAKE_C_FLAGS_INIT "${spacemit_arch} -Wno-unused-command-line-argument")
set(CMAKE_CXX_FLAGS_INIT "${CMAKE_C_FLAGS_INIT} ${spacemit_libcxx}")
set(CMAKE_SHARED_LINKER_FLAGS_INIT "${spacemit_link} -static-libgcc -Wl,--push-state,-Bstatic -lgcc -lc++ -lc++abi -Wl,--pop-state -lm")
set(CMAKE_EXE_LINKER_FLAGS_INIT "${spacemit_link} -latomic -lm")
set(CMAKE_MODULE_LINKER_FLAGS_INIT "${spacemit_link}")
