# ARMEE2 — ARM64-Optimized PCSX2 Libretro Core (`v0.8.0`)

![Libretro Core Builds](https://img.shields.io/github/actions/workflow/status/tehvillagidiot/ARMEE2-libretro/libretro_builds.yml?branch=main&label=core%20builds)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-tehvillagidiot-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/tehvillagidiot)

**ARMEE2** is an ARM64-optimized [libretro](https://www.libretro.com/) core for PlayStation 2 emulation, **specifically optimized for OpenGL / OpenGL ES on Mali GPUs**, forked from [`WizzardSK/pcee2-libretro`](https://github.com/WizzardSK/pcee2-libretro) (base commit `e59d989`, upstream [PCSX2](https://github.com/PCSX2/pcsx2) `v2.9.138`, GPL-3.0+).

It targets **strictly ARMv8.0-A + CRC32** compatibility while keeping upstream PCSX2 architecture, savestate compatibility, and GameDB per-game fixes intact.

> **Code Delta vs. Base (`e59d989`):** **149 files changed (`+15,097 / -3,125` lines)** overall (**110 core, shader, and libretro files; `+19,834 / -2,842` lines**).

This project is not affiliated with or endorsed by the PCSX2 team, libretro, or WizzardSK.

---

## Major Module Optimizations

- **GS & OpenGL / Mali `GLWorker` Pipeline (`pcsx2/GS/Renderers/OpenGL/`):**
  - Offloads OpenGL/GLES draw, clear, texture upload, and present calls to a dedicated **`GLWorker`** thread via a lock-free command ring buffer and tagged zero-alloc `GLCmdSlot` POD union (`GS` thread time reduced **48.79 ms → 9.67 ms**).
  - Race-free `EnqueuePendingClear`, async `~GSTextureOGL()` + `OMUnbindTextureByID`, pipelined async `EndPresent()` with double-buffered ImGui snapshots, 16-entry LRU FBO cache pool, unified 16 MB `GL_UNIFORM_BUFFER` stream ring, and persistent `GL_MAP_FLUSH_EXPLICIT_BIT` streaming buffers with batched flushing (`pcsx2_gl_batch_flush`) tuned for unified-memory Mali/Panfrost GPUs.
  - Inline `GLState` guards, 8-entry MRU shader cache, canonicalized Z-only draw fast paths, `mediump` FP16 GLES fragment precision (`pcsx2_gles_fp16`), and NEON vertex/RGBA/UBO helpers (`vminnmq`/`vmaxnmq`, `uzp1`, `vbslq`).
- **Emotion Engine (`EE` / R5900 ARM64 JIT, `pcsx2/arm64/aR5900*`):**
  - Expanded per-block GPR/FPR caching (`s8–s15` + cached `±fmax` in `s25`/`s26`) and constant propagation across ALU, shifts, branches, load/store, and MMI ops.
  - Direct block-to-block `B` branch chaining (`s_blockLinks`), delay-safe `two_way` tail dispatch, forward side-exit superblocks (`kMaxSideExits=4`), compact 8-byte L1 jump cache (`s_eeJumpCache`) + 4096-entry mono inline cache (`s_eeMonoIC`) with NEON sweep.
  - Direct 32-bit FP and unaligned scalar fastmem, fused `Fmadd`/`Fmsub` (`pcsx2_fast_fpu`), canonical 32-bit sign-extension tracking, and NEON-vectorized MMI (`PMFHL`, `PHMADH`/`PHMSBH`, `PMULTW`/`PMULTUW`, `PMADDUW`, `PROT3W`, `PEXT5`/`PPAC5`, `QFSRV`).
- **IOP / R3000A ARM64 JIT & BIOS (`pcsx2/arm64/aR3000A.cpp`, `pcsx2/IopBios.cpp`):**
  - Pinned base registers (`x19–x22`) and a 6-slot per-block IOP GPR cache (`w23–w28`), intra-block `IopConstState` folding, inline `< 2 MB` IOP RAM fast paths, `SLT*+BEQ/BNE` fusion, and forward-branch superblocks with backpatched direct block links.
  - Compact 8-byte L1 jump cache + `s_iopMonoIC` with per-512B-line SMC invalidation, `CP0.Status.IsC` isolation handling without wiping the 32 MB JIT cache, and 512-entry `irxImportTableAddr` / `irxImportExec` caches.
- **VU0/VU1 & `MTVU` (`pcsx2/arm64/aVU*`, `pcsx2/MTVU.cpp`, `pcsx2/Vif*`):**
  - Pinned `v25–v28` constants in micro mode (`±FLT_MAX`, `{1,2,4,8}`, `{8,4,2,1}`), pinned `x28` (`RMVUMEM`), direct `St1` program exits, inline jump-cache fast paths, and `O(dirty)` `mVUclear()` tracking.
  - Batched `MTVU::KickStart()` wakeups, hot control fields placed before the 16 MB `buffer[]` for single-instruction offsets, inline `vifTransferLoop` command handlers, and NEON `Vif_UnpackNEON` (`xUPK_V4_5`).
- **GS Texture Cache & Hardware CRC32 Hashing (`pcsx2/GS/Renderers/HW/GSTextureCache.cpp`):**
  - 4-lane independent hardware **ARMv8 CRC32** texture hashing (`__crc32cd`/`__crc32d`, `pcsx2_crc_hash`) with configurable stride (`pcsx2_fast_texture_hash`), splitmix64 finalizer, and `LDNP` streaming loads.
  - `std::partial_sort` + capped overflow evictions in `AgeHashCache()`, plus default skip/lagged depth-readback caching (`pcsx2_skip_depth_readback`, `pcsx2_lagged_depth_readback`) that removes the ~9–11 ms/frame `WaitGS` stall.
- **SPU2 Audio Offload (`pcsx2/SPU2/`):**
  - Offloads `spu2MixCoreBody` to a dedicated **`SPU2Worker`** thread (2048-slot lock-free SPSC ring) with `SPU2SyncMixWorker()` safety barriers, NEON `GetVoiceValues()` and 4-tap `Reverb`, exact `double` sample scaling, and batched `s_mix_head`/`s_mix_tail` updates.
- **IPU / FMV NEON Acceleration (`pcsx2/IPU/`):**
  - Full ARM64 NEON 8×8 `IDCT_Block` / `IDCT_Copy`, zero-column/row skips, direct `IPU0`/`IPU1` DMA fast paths with bounds/DMAC-enable checks, and NEON `yuv2rgb` (`vmull_u8` + `vqrshrun_n_s16` + `vst4q_u8`).
- **Dynamic big.LITTLE Thread Affinity (`pcsx2/VMManager.cpp`):**
  - Reads Linux sysfs CPU topology (`cpu_capacity`, `midr_el1`, `max_freq`) to pin `EE`, `MTVU`, `GLWorker`, and `GS/RA` onto performance cores and `SPU2Worker` / `CDVD` onto LITTLE cores across any ARM64 core count (`pcsx2_thread_pinning`).

---

## Benchmarks (Odroid-N2, *NASCAR Thunder 2004* `SLUS-20824`)

### Tuning Process
ARMEE2 was tuned through an iterative loop combining **guided microarchitectural optimization** (targeting Cortex-A73 / Mali-G52 constraints), **automated benchmarking and series-bisection scripts** (to isolate regressions cleanly), **live performance profiling** (`linux-perf`, per-thread `[STATS]`/`[STALL]` telemetry, and `BIFROST_MESA_DEBUG=shaderdb`), and **fresh Clang IR PGO** captures (`35s` cold-boot + `360s` gameplay).

Measured on **Odroid-N2** (`4× Cortex-A73 @ 2.21 GHz + 2× Cortex-A53 @ 2.11 GHz`, **Mali-G52 MC2 @ 1.08 GHz**, Wayland, Mesa `26.2.4` Panfrost GLES 3.1, Clang `21.1.8` + ThinLTO + IR PGO).

### 3D Racing Demo (`EE` / `GS` / `VU` Module Times & `min / avg / max` FPS)

| Core / Mode | FPS (`min / avg / max`) | Speedup vs Stock | `EE` (ms) | `GS` (ms) | `VU` (ms) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Stock `PCEE2`** (`2 RB` accurate) | `17.11` / **`21.91`** / `30.71` | *baseline* | `21.77` | `48.79` | `18.78` | `Hash Cache: 424 MB` |
| **Optimized `PCEE2`** (`0 RB` unsync) | `27.97` / **`36.27`** / `53.69` | `+65.5%` | `18.54` | `21.57` | `10.22` | `Hash Cache: 62 MB`; graphical corruption (missing leaderboard text) |
| **Patched `LRPS2`** (`a28c11ea`) | *N/A* | *N/A* | *N/A* | *N/A* | *N/A* | Won't start with OpenGL ES on this build without patching its versioned GLES 3.1 check (`libretro/main.c:2504–2519`); `SR2P` savestates incompatible |
| **`ARMEE2 v0.8.0`** (strict `2 RB`) | `21.06` / **`38.21`** / `47.35` | **`+74.4%`** (`1.74×`) | `12.04` | `11.92` | `9.36` | `Hash Cache: 169–439 MB`, `Pool: 300 MB`, **`VRAM: 473 MB`** (fixed CRC32); exact `2 RB` apples-to-apples |
| **`ARMEE2 v0.8.0`** (default `0 RB`*) | `43.13` / **`57.49`** / `66.21` | **`+162.4%`** (`2.62×`) | **`13.41`** | **`9.67`** | **`9.63`** | Optimized Hash Cache (`~20–68 MB`, 4-lane CRC32 + `std::partial_sort`); `0` GL sync stalls, clean UI (**`+58.5%`** vs Optimized `PCEE2`) |

*\*Includes all 31 audited diff bug fixes, non-cancelling 4-lane hardware CRC32, dynamic big.LITTLE pinning, and `pcsx2_gl_batch_flush` toggle.*

**Intro FMV Speedup:** In cold-boot heavy FMV scenes, `ARMEE2 v0.8.0` runs at **full speed (`60.12 FPS`)**—**`1.54×` faster** than Stock `PCEE2` (`39.03 FPS`) and **`1.81×` faster** than Patched `LRPS2` (`33.18 FPS`).

```mermaid
xychart-beta
    title "3D Racing Demo Thread Time (ms, Lower is Better)"
    x-axis ["EE Thread", "GS Thread", "VU Thread"]
    y-axis "Milliseconds / Frame" 0 --> 52
    bar [21.77, 48.79, 18.78]
    bar [18.54, 21.57, 10.22]
    bar [13.41, 9.67, 9.63]
```
*(Bar order: **Stock `PCEE2` (`2 RB`)**, **Optimized `PCEE2` (`0 RB`)**, **`ARMEE2 v0.8.0` (`0 RB`)**.)*

### Multithreading & Per-Core CPU Distribution

Instead of leaving OpenGL calls, audio mixing, and emulation threads contending on the OS scheduler, **ARMEE2** separates work into dedicated lock-free pipelines and pins threads dynamically using Linux sysfs topology (`cpu_capacity`, `midr_el1`, `max_freq`):

- **`GLWorker` offload** moves Mesa/Panfrost GLES calls off the `GS` thread onto its own A73 core (`GS` dropped **48.79 ms → 9.67 ms**), using batched wakeups and zero-alloc POD command slots with **`0` gameplay `GLSync` stalls**.
- **`SPU2Worker` offload** moves audio mixing onto a dedicated LITTLE core (`CPU1`), avoiding contention with `GS`/`RetroArch` on `CPU2` (which cut `GLWorker` sleeps **`-32%`** and `RAWait` **`-28.3 ms`** in A/B testing).
- **`CDVD` isolation** keeps disc I/O and host IRQs on `CPU0`, leaving all 4 Cortex-A73 cores dedicated to `EE`, `MTVU`, `GLWorker`, and `GS/RA`.

```mermaid
xychart-beta
    title "ARMEE2 v0.8.0 Average A73 Core Utilization (3D Demo, Odroid-N2)"
    x-axis ["CPU5: EE (A73)", "CPU4: MTVU (A73)", "CPU3: GLWorker (A73)", "CPU2: GS + RA (A73)"]
    y-axis "Core Utilization (%)" 0 --> 100
    bar [76.4, 54.6, 74.1, 65.2]
```
*(`CPU2` combines `GS 54.8%` + `RA present 10.4%`. `CPU1` (`SPU2Worker`, A53) and `CPU0` (`CDVD`, A53) are not included in `[STATS]`/`[STALL]` sampling.)*

---

## Performance Toggles

All ARM64 optimizations that trade strict accuracy/GL compliance for speed are **enabled by default** and **user-toggleable** in RetroArch's **Core Options → Performance** menu (with environment-variable overrides for testing):

| Core Option | Default | Toggle / Accuracy Mode | What It Does |
| --- | --- | --- | --- |
| `pcsx2_gl_thread` | `enabled` | `disabled` | Offloads OpenGL/GLES draw & upload calls to a dedicated **`GLWorker`** thread via a lock-free command ring buffer (huge speedup on multi-core ARM SoCs). |
| `pcsx2_skip_depth_readback` | `enabled` | `disabled` (Accurate) | Skips GPU→CPU depth-buffer readbacks in the GS texture cache (major speedup on tiler GPUs). |
| `pcsx2_lagged_depth_readback` | `enabled` | `disabled` (Accurate) | Serves GS depth `ReadFIFO` requests from a race-free 4-slot 1-frame-lagged cache refreshed on the GS thread (eliminates ~9–11 ms/frame EE stall). |
| `pcsx2_fast_texture_hash` | `1` (64B stride) | `disabled` (Full) / `2` / `3` | Samples fewer bytes per block when hashing GS textures. |
| `pcsx2_crc_hash` | `enabled` | `disabled` (XXH3) | Uses **ARMv8 hardware CRC32** instructions (`__crc32cd`/`__crc32d`) for GS texture hashing. |
| `pcsx2_fast_fpu` | `enabled` | `disabled` (Exact) | Relaxes rare IEEE/PS2 edge-case clamping in the ARM64 EE FPU recompiler. |
| `pcsx2_gl_batch_flush` | `enabled` | `disabled` (Strict GL) | Defers `glFlushMappedBufferRange` to batch boundaries on unified-memory mobile GPUs (Mali/Panfrost). Disable for strict GL 4.4 / ES 3.1 explicit-flush compliance. |
| `pcsx2_gles_fp16` | `enabled` | `disabled` (FP32) | Uses `mediump` (FP16) color math in GLES fragment shaders to improve tiler GPU throughput. |
| `pcsx2_thread_pinning` | `enabled` | `disabled` (OS Scheduler) | Reads Linux sysfs topology (`cpu_capacity`, `midr_el1`, `max_freq`) to pin `EE`, `MTVU`, `GLWorker`, and `GS/RA` onto performance cores and `SPU2` onto a LITTLE/slowest core on any ARM64 core count. |

---

## Compatibility & Accuracy Efforts

- **31 Audited Diff Bug Fixes (during iteration):** Completed a 3-pass sequential audit across EE/VU/VIF/GIF/MTVU, IOP/SPU2/IPU/DMA/Peripherals, and GS/OpenGL/GLWorker/Shaders/Common against upstream `e59d989`, catching and fixing all 31 confirmed unintentional regressions during iteration (including `FlushCache` ordering, `MFC0 $24`, `Vif_Transfer` `STROW`/`STCOL`, `iopDIV`/`iopDIVU` ÷0 & `0/0`, unaligned `SWL`/`SWR`/`LWL`/`LWR` MMIO safety, per-512B-line IOP SMC invalidation, `IopBios::ClearImportCache()`, SPU2 worker sync barriers & exact `double` sample scaling, `IPU` direct-DMA bounds & DMAC-enable guards, `GSDeviceOGL` `m_main_fbo_*` tracking, `ExecutePendingClear` state restoration, and `OMSetRenderTargets` `ds_as_rt` checks).
- **Non-Cancelling 4-Lane Hardware CRC32:** Fixed CRC linearity cancellation in `BlockHashCrc256`/`BlockHashCrcUpdateRegs` with 4 independent live CRC32 lanes + splitmix64 finalizer (`0` synthetic collision failures across 4,096 1-bit flips and 64 tail lengths).
- **Local ARMv8.0-A Differential Fuzz Tests:** Verified **`0` mismatches** between NEON/SIMD fast paths and scalar references for `IDCT_Block` (200k blocks), `Vif_UnpackNEON xUPK_V4_5` (65,536 exhaustive), `GSLocalMemoryMultiISA ReadImageX` 24-bit (2,000 random rects), `SPU2::GetVoiceValues` (100k vectors), and `aR5900MMI` (`PMFHL.SLW`, `PHMADH`/`PHMSBH`, `PMULTW`/`PMULTUW`, `PROT3W`, `PEXT5`/`PPAC5`).
- **Strictly ARMv8.0-A + CRC32:** No ARMv8.1+ LSE / v8.2+ FP16/DotProd / SVE instructions required.
- **Full Diagnostics & Safe Fallbacks:** Every optimization that can affect rendering or strict GL/IEEE compliance has a core option toggle to revert to exact/accurate behavior.

See [ARMEE2_CHANGES.md](ARMEE2_CHANGES.md) for the complete technical changelog.

---

## Setup

1. Put a PS2 BIOS dump into `<retroarch system dir>/pcsx2/bios/`.
2. Optional: copy `bin/resources` to `<retroarch system dir>/pcsx2/resources/`. Required shaders, fonts, `GameIndex.yaml`, and built-in game patches are compiled into the core; `ARMEE2_EXTERNAL_RESOURCES=1` lets on-disk copies override them.
3. Load a disc image (`.iso`, `.chd`, `.cso`, `.gz`, `.bin`, `.mdf`, `.nrg`, `.elf`), or start the core without content to open the PS2 BIOS / System Menu.
4. Optional: place your standalone `PCSX2.ini` in `<retroarch system dir>/pcsx2/inis/PCSX2.ini` as a baseline (core options override matching settings).

Memory cards live in `<retroarch save dir>/pcsx2/memcards/` (or `<retroarch system dir>/pcsx2/memcards/` with Memory Card Folder = System).

### Namco System 246 / 256

`.acgame` arcade images use the board BIOS (`r27v1602f.7d` + `.mec` + `.nvm`, zone COH-H) in `<retroarch system dir>/pcsx2/bios/`. The game dongle is copied into the memory card folder on start and restored on exit. Select inserts a coin, Start starts, L3 is service, R3 toggles test.

---

## Building (Linux)

```sh
# dependencies
sudo apt install -y cmake ninja-build clang lld liblz4-dev libwebp-dev \
  libcurl4-openssl-dev libpcap-dev libfontconfig-dev libudev-dev \
  libx11-dev libxrandr-dev extra-cmake-modules libwayland-dev libegl-dev libdbus-1-dev

# static deps (SDL3, plutovg, plutosvg, rapidyaml, libbacktrace, shaderc)
bash armee2-libretro/scripts/build-deps-linux.sh "$PWD/deps"
```

### Optimized ARM64 Build (Cortex-A73 / ARMv8.0-A + CRC32 + optional Clang IR PGO)
```sh
cmake -S . -B build-n2 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DARMEE2_ARM64_CPU=cortex-a73 \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld" \
  -DENABLE_LIBRETRO=ON -DENABLE_QT_UI=OFF -DUSE_OPENGL=ON -DUSE_VULKAN=ON -DENABLE_TESTS=OFF \
  -DCMAKE_PREFIX_PATH="$PWD/deps" \
  -DSHADERC_STATIC=ON -DSHADERC_LIBRARY="$PWD/deps/lib/libshaderc_combined.a"
ninja -C build-n2 armee2_libretro
```

### Clang IR PGO (Manual Gameplay Profile Capture)

The published `v0.8.0` Linux ARM64 core is built with Clang IR PGO (`33.68B` counts, `0` hash mismatches). To generate your own profile when building from source:

```sh
# 1. Configure & build an instrumented core
cmake -S . -B build-pgo-gen -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DARMEE2_ARM64_CPU=cortex-a73 \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_FLAGS="-fprofile-generate" \
  -DCMAKE_CXX_FLAGS="-fprofile-generate" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld -fprofile-generate" \
  -DENABLE_LIBRETRO=ON -DENABLE_QT_UI=OFF -DUSE_OPENGL=ON -DUSE_VULKAN=ON -DENABLE_TESTS=OFF \
  -DCMAKE_PREFIX_PATH="$PWD/deps" \
  -DSHADERC_STATIC=ON -DSHADERC_LIBRARY="$PWD/deps/lib/libshaderc_combined.a"
ninja -C build-pgo-gen armee2_libretro

# 2. Capture profiles during manual gameplay (FMVs, menus, and heavy 3D scenes; ~5-10 min total)
mkdir -p pgo_raw
LLVM_PROFILE_FILE="$PWD/pgo_raw/run_%p.profraw" \
  retroarch -L build-pgo-gen/bin/armee2_libretro.so "/path/to/your_game.iso"
# Close RetroArch cleanly so the .profraw file is flushed to disk.

# 3. Merge raw profiles (use the same LLVM version as clang)
llvm-profdata-21 merge -output="$PWD/armee2.profdata" pgo_raw/*.profraw

# 4. Rebuild with PGO applied (pass -fprofile-use to C/CXX/linker flags)
cmake -S . -B build-pgo-use -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DARMEE2_ARM64_CPU=cortex-a73 \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_FLAGS="-fprofile-use=$PWD/armee2.profdata -Wno-profile-instr-unprofiled" \
  -DCMAKE_CXX_FLAGS="-fprofile-use=$PWD/armee2.profdata -Wno-profile-instr-unprofiled" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fuse-ld=lld -fprofile-use=$PWD/armee2.profdata" \
  -DENABLE_LIBRETRO=ON -DENABLE_QT_UI=OFF -DUSE_OPENGL=ON -DUSE_VULKAN=ON -DENABLE_TESTS=OFF \
  -DCMAKE_PREFIX_PATH="$PWD/deps" \
  -DSHADERC_STATIC=ON -DSHADERC_LIBRARY="$PWD/deps/lib/libshaderc_combined.a"
ninja -C build-pgo-use armee2_libretro
```

*(Note: `.profdata` files are tied to the exact Clang version and source tree, so they are not committed to the repo. Capture with representative games covering FMVs, menus, and 3D gameplay for best results.)*

---

## Architecture Notes

- **Frontend (`armee2-libretro/Libretro.cpp`):** Dedicated CPU thread running `VMManager::Execute()`, paced 1:1 with `retro_run()` via `Host::PumpMessagesOnCPUThread()`.
- **`GLWorker` Pipeline (`pcsx2/GS/Renderers/OpenGL/`):** Lock-free command ring buffer and tagged POD command slots offload GL/GLES draws, clears, texture uploads, and presents off the GS thread.
- **Vulkan Output (`VKLibretro.cpp`):** Zero-copy `VkImage` handoff via libretro context negotiation; OpenGL/Software/D3D fall back to double-buffered readback.
- **Dynamic Threading (`pcsx2/VMManager.cpp`):** Sysfs big.LITTLE topology detection pins `EE`, `MTVU`, `GLWorker`, and `GS/RA` across performance cores and `SPU2Worker` / `CDVD` onto LITTLE cores.
- **Audio & Savestates:** Custom `AudioStream` via `SPU2::CustomOutputStreamFactory`; in-memory zip savestates via `SaveState_ZipToBuffer` / `SaveState_UnzipFromBuffer`.

---

## Upstream Sync & Versioning

`armee2-libretro/upstream.version` tracks the upstream PCSX2 release (`v2.9.138`) reported to RetroArch and stamped into savestates.

```sh
git remote add pcsx2up https://github.com/PCSX2/pcsx2.git   # once
git fetch pcsx2up master --tags
git merge pcsx2up/master
```

## License

GPL-3.0+, same as PCSX2. All core emulation code is the work of the [PCSX2 team and contributors](https://github.com/PCSX2/pcsx2/graphs/contributors) and the [`WizzardSK/pcee2-libretro`](https://github.com/WizzardSK/pcee2-libretro) upstream port.
