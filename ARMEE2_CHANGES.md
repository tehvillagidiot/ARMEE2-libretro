# ARMEE2 Changes vs. Upstream `pcee2-libretro`

> **Status: Experimental** — This fork focuses on ARM64 performance optimizations and is still actively tested. Behavior and stability may vary across games and hardware.

**Upstream Base:** [`WizzardSK/pcee2-libretro`](https://github.com/WizzardSK/pcee2-libretro) (`libretro` branch, commit `e59d989`)  
**Target Repo:** [`tehvillagidiot/ARMEE2-libretro`](https://github.com/tehvillagidiot/ARMEE2-libretro)  
**Credits:** Built on top of the [PCSX2](https://github.com/PCSX2/pcsx2) codebase (GPL-3.0+), the [`WizzardSK/pcee2-libretro`](https://github.com/WizzardSK/pcee2-libretro) libretro frontend/ARM64 port, and [libretro](https://www.libretro.com/).  
**Test Hardware:** Odroid N2 (`aarch64`, Amlogic S922X: 2× Cortex-A53 + 4× Cortex-A73 @ 2.11–2.21 GHz, Mali-G52 MC2 @ 1080 MHz, Wayland, Mesa 26.2.4 Panfrost GLES 3.1, Clang 21.1.8)  

---

## Performance Gains Summary ("Up To")

Measured on Odroid N2 using *NASCAR Thunder 2004 (USA)* (`SLUS-20824`, 3D demo race savestate + cold-boot FMV intro), comparing **ARMEE2** against a fresh build of unmodified upstream **`WizzardSK/pcee2-libretro` (`e59d989`, `-march=armv8-a`)**:

| Workload | Clean Upstream Base (`e59d989`) | ARMEE2 Generic (`-march=armv8-a`, no PGO) | ARMEE2 Targeted (`cortex-a73` + PGO) | Improvement ("up to") |
| --- | --- | --- | --- | --- |
| **3D Demo FPS** | `7.22–9.01 FPS` (`12–15%`)* | **`50.88–51.56 FPS`** (`85–86%`) | **`56.55–57.04 FPS`** (`94–95%`, no-vsync)† | **Up to `6.3×–7.9×` FPS** |
| **3D Demo Frame Avg** | `110.97–138.50 ms` | `~19.4–19.7 ms` | **`~17.5–17.7 ms`** | **Up to −87% frame time** |
| **EE Thread Time** (`CPU Thread`) | `37.13–43.07 ms` | `16.40 ms` | **`14.59–14.85 ms`** | **Up to −66% EE time** |
| **GS Thread Time** | `88.47–116.28 ms` | `12.36 ms` | **`8.70–9.21 ms`** | **Up to −93% GS time** |
| **VU Thread Time** (`MTVU`) | `27.42–35.50 ms` | `10.17 ms` | **`9.73–10.32 ms`** | **Up to −73% VU time** |
| **Hash Cache Size** (same Demo) | `419–423 MB` | `~60–70 MB` | **`~60–70 MB`** | **Up to −85% VRAM** |
| **GLWorker Sync (`GLSync`)** | — *(no GLWorker)* | **`112.0–114.8 ms / 500 ms`** | **`129.1–131.7 ms / 500 ms`** | `rhw` syncs `28.2 → 0.0`, `oth` syncs `70.4 → 26.4–29.3` |
| **Intro FMV** | `17.84 FPS` (`60%`)‡ | — | **`29.84–29.92 FPS`** (`100%`) | **Up to +68% (full 30 FPS)** |
| **Menus & Loading Screens** | Sub-realtime / stuttery | **`59.69 FPS`** (`100%`) | **`59.6–61.7 FPS`** (`100%`) | **Full speed** |

*\*Measured via on-screen overlay on the exact same Demo savestate at `t=18s` (`32.6k PRIM`, `934 DRW`, `7.22 FPS`) and `t=30s` (`28.5k PRIM`, `790 DRW`, `9.01 FPS`). (An earlier in-progress Iter 15 build baseline was `23.86 FPS`.)*  
*†Fresh zero-hash-mismatch PGO capture (`45s` cold-boot FMV + `120s` Demo savestate), `49 MB` binary (`releases/armee2_libretro-odroid-n2-cortex-a73-pgo.so.gz`). Benchmarked with `video_vsync = "false"` to bypass Wayland DPMS blanking.*  
*‡Prior FMV baseline measured before the final NEON IPU/GS/SPU2Worker optimizations.*

> **Note:** Performance gains vary by game, renderer settings, CPU microarchitecture, and whether Clang IR PGO (`-fprofile-use`) is enabled. Generic `-march=armv8-a` builds retain all runtime/JIT/threading improvements without Cortex-A73-specific scheduling or PGO.

---

## Summary of Changes (64 Files Modified, `+7,636 / -1,373` lines)

### 1. ARM64 R5900 EE Recompiler (`pcsx2/arm64/aR5900*`)
- Expanded per-block GPR caching and constant propagation across `aR5900.cpp`, `aR5900Arith.cpp`, `aR5900Branch.cpp`, `aR5900FPU.cpp`, `aR5900LoadStore.cpp`, and `aR5900MultDiv.cpp`.
- Direct block-to-block `B` branch chaining (`s_blockLinks`) with safe `recClear` unlinking.
- Cached-GPR branch compares and delay-safe `two_way` tail dispatch (`w15` taken flag, eliminating redundant PC reloads/compares).
- L1 EE jump cache (`s_eeJumpCache`, 1024 entries / 16 KB — empirically verified optimal on Cortex-A73 over 12/24/32/64 KB).
- Native ARM64 NEON `QFSRV` (`TBL`), `MTSAB`/`MTSAH`/`MFSA`/`MTSA`, native `MFC0`/`MTC0`, `ERET`, direct `SYSCALL`, and no-op `CACHE` (`0x2F`) matching x86 rec behavior.
- 8-register EE scalar FPR cache (`s8–s15` + `ACC`) and cached `ABS_S` / `Cset` / `Bfi` codegen.
- Manual block-protection checksum optimization using 16B `Ldp` loads.
- Shortcut fast-paths across ALU, shifts, `SLT`/`SLTU`, `MTHI`/`MTLO`, `Msub`, `$0`, `rs == rt`, and `sa == 0` cases.

### 2. ARM64 R3000A IOP Recompiler & BIOS (`pcsx2/arm64/aR3000A.cpp`, `pcsx2/IopBios.cpp`)
- Pinned base registers (`x19 = &psxRegs`, `x20 = iopMem->Main`, `x21 = recRAM`, `x22 = s_iopJumpCache`) across `IopEnter` / `IopDispatcher` / `IopExit`.
- **5-slot per-block IOP GPR register cache** (`w23–w27`), saved/restored once in `IopEnter`/`IopExit`, flushed/killed on block exit and before interpreter/helper/unaligned ops.
- L1 IOP jump cache (`s_iopJumpCache`, 1024 entries / 16 KB) with kseg0/kseg1 mask (`& 0x1FFFFFFFu`), inline SMC invalidation on dirty `recRAM` stores, and cold-boot safety fixes.
- Inline IOP physical RAM (`< 2 MB`) fast-paths in `iopEmitLoad`, `iopEmitStore`, `iopEmitLWL`/`LWR`/`SWL`/`SWR`.
- Dirty-only `recClearIOP` page clearing and hoisted `!ps1_mode` fast execution loop.
- 512-entry caches in `IopBios.cpp` for `irxImportTableAddr()` and `irxImportExec()`, with `irxImportFuncname()` gated behind `PCSX2_DEVBUILD`.

### 3. ARM64 VU0/VU1 Recompiler & MTVU (`pcsx2/arm64/aVU*`, `pcsx2/MTVU.cpp`, `pcsx2/Vif*`)
- Expanded VU IR/allocator/lower/upper/branch/flag/clamp codegen (`aVU.cpp`, `aVU.h`, `aVU_Alloc.inl`, `aVU_Branch.inl`, `aVU_Clamp.inl`, `aVU_Compile.inl`, `aVU_Flags.inl`, `aVU_IR.h`, `aVU_Lower.inl`, `aVU_Upper.inl`).
- `MTVU::KickStart()` batching (`MTVU.cpp`): removed per-packet `semaEvent.NotifyOfWork()` from `VifUnpack`, `WriteMicroMem`, `WriteDataMem`, `WriteVIRegs`, `WriteVFRegs`, `WriteCol`, and `WriteRow`; kept wakeups in `ExecuteVU` / `ReserveSpace` and guarded `WaitVU` with `if (!IsDone()) KickStart()`.
- Hoisted VIF command handlers in `Vif_Transfer.cpp` and `Vif1_Dma.cpp` optimizations.
- Relaxed `Get_vuCycles` ordering and guarded `vifExecQueue`.

### 4. GS OpenGL Renderer, `GLWorker` Thread & `GLSync` Cuts (`pcsx2/GS/`, `bin/resources/shaders/opengl/`)
- Dedicated **`GLWorker` thread** (`GSDeviceOGL.{h,cpp}`, `GSTextureOGL.{h,cpp}`, `GSDevice.{h,cpp}`) with a lock-free command ring buffer, removing OpenGL/Mesa calls from the GS thread (`GS -45%` to `-71%`).
- Race-free **`EnqueuePendingClear`** (`use_write_fbo=true` everywhere) — eliminated all `RenderHW` sync stalls (`rhw: 28.2 → 0.0`).
- Serialized `DoMerge` `sTex[0..2]` clears (fixed FMV intro flicker) and preserved `State::Dirty` guards on `PresentRect` / `DoInterlace` (fixed rare ~30s black screen flicker).
- Async depth-stencil `CopyRect` and raised `DrawMultiStretchRects` async batch threshold `16 → 64` (cut `oth` syncs `37.9 → 28.4`, **−25%**).
- Persistent `GL_MAP_FLUSH_EXPLICIT_BIT` streaming buffers with VAO-safe deferred `FlushPendingStreamBuffers()` (`GLStreamBuffer.{h,cpp}`).
- Inline `GLState` guards (`vao`, `wrgba`, `tex_unit`, `ps_ss`, `OMSetBlendState`, `CommitClear`) and 4-entry MRU shader cache.
- ARM64 NEON optimizations in `GSVertexTraceFMM.cpp` (`vminnmq`/`vmaxnmq`), `GSState.cpp` (2-op `uzp1` RGBA pack), `GSDevice.h` (16B UBO compare), and `GSLocalMemoryMultiISA.cpp` (24-bit `ReadImageX` fast-path).
- OpenGL shader tweaks (`imgui.glsl`, `interlace.glsl`, `merge.glsl`, `present.glsl`, `shadeboost.glsl`, `tfx_fs.glsl`, `tfx_vgs.glsl`).
- Small `GSDeviceVK.cpp` parity update.

### 5. Texture Cache & Hash Cache (`pcsx2/GS/Renderers/HW/GSTextureCache.cpp`, `GSRendererHW.cpp`)
- 4-way parallel CRC32 texture hashing with prefetching and `ARMEE2_FAST_HASH` support.
- `AgeHashCache()` hitch reduction: replaced full $O(N \log N)$ `std::sort` with **`std::partial_sort`**, and capped normal overflow evictions at **16 textures/frame** (unlimited if over byte limit).
- Tuned defaults to `MAX_HASH_CACHE_SIZE = 1200` and `MAX_HASH_CACHE_BYTES = 512 MB` (`640 MB` kill threshold in `GSRendererHW.cpp`), overridable via `ARMEE2_HC_SIZE`, `ARMEE2_HC_AGE`, and `ARMEE2_HC_MB`.

### 6. IPU / FMV NEON Acceleration (`pcsx2/IPU/`)
- Full ARM64 NEON 8×8 `IDCT_Block` (`transpose8x8` + `int32x4_t` butterflies + `vshrn_n_s32`) and NEON `IDCT_Copy` (`vqmovun_s16`).
- Zero-column / zero-row block skips and direct `IPU0`/`IPU1` DMA fast-paths in `ipuCSC()` and `mpeg2_slice()`.
- `yuv2rgb.cpp`: `vqrshrun_n_s16` + interleaved `vst4q_u8` RGBA store.

### 7. SPU2 Worker Thread (`pcsx2/SPU2/`)
- Offloaded `spu2MixCoreBody` to a dedicated **`SPU2Worker`** thread (2048-slot lock-free SPSC ring, pinned to a LITTLE/A53 core on big.LITTLE SoCs) with `SPU2SyncMixWorker()` safety barriers on KeyOn/KeyOff/register/freeze/reset/close paths.
- Fast-skipped stopped/silent voices when `!IRQEnable`, replaced 14× `udiv` in `Reverb.cpp` with 1× modulo + inline wrap, and unchecked `ADSR` phase lookup.

### 8. Platform, Core Options & Build (`cmake/BuildParameters.cmake`, `pcsx2/VMManager.cpp`, `armee2-libretro/`)
- Topology-aware ARM64 thread pinning (`Armee2PinThreadForRole`: pins `EE`, `MTVU`, `GLWorker`, `GS/RetroArch`, and `SPU2Worker` appropriately across 6-core big.LITTLE topologies like S922X).
- Updated and wired all 61 libretro core options in `libretro_core_options.h` and `Libretro.cpp`.
- Portable Linux ARM64 default restored to **`-march=armv8-a -moutline-atomics`** in `cmake/BuildParameters.cmake`; pass `-DARMEE2_ARM64_CPU=cortex-a73` (or another CPU) to build board-tuned binaries with inline LL/SC atomics.

---

## Build Instructions

### Portable Generic ARM64 (`-march=armv8-a`)
```bash
cmake -S . -B build-armv8a -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld" \
  -DENABLE_LIBRETRO=ON -DENABLE_QT_UI=OFF -DUSE_OPENGL=ON -DUSE_VULKAN=ON -DENABLE_TESTS=OFF
cmake --build build-armv8a -j$(nproc)
```

### Board-Tuned Build (e.g., Odroid N2 Cortex-A73)
```bash
cmake -S . -B build-n2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DARMEE2_ARM64_CPU=cortex-a73 \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld" \
  -DENABLE_LIBRETRO=ON -DENABLE_QT_UI=OFF -DUSE_OPENGL=ON -DUSE_VULKAN=ON -DENABLE_TESTS=OFF
cmake --build build-n2 -j$(nproc)
```
Optional: add Clang IR PGO via `-DCMAKE_C_FLAGS="-fprofile-use=/path/to/armee2.profdata ..."` and matching `CMAKE_CXX_FLAGS` / `CMAKE_SHARED_LINKER_FLAGS`.
