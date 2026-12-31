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
| **3D Demo FPS** | `7.22–9.01 FPS` (`12–15%`)* | **`50.88–51.56 FPS`** (`85–86%`) | **`57.00–57.22 FPS`** (`95%`, 60s no-vsync)† | **Up to `6.3×–7.9×` FPS** |
| **3D Demo Frame Avg** | `110.97–138.50 ms` | `~19.4–19.7 ms` | **`~17.5 ms`** | **Up to −87% frame time** |
| **EE Thread Time** (`CPU Thread`) | `37.13–43.07 ms` | `16.40 ms` | **`14.06–14.25 ms`** | **Up to −67% EE time** |
| **GS Thread Time** | `88.47–116.28 ms` | `12.36 ms` | **`8.70–9.21 ms`** | **Up to −93% GS time** |
| **VU Thread Time** (`MTVU`) | `27.42–35.50 ms` | `10.17 ms` | **`9.73–10.32 ms`** | **Up to −73% VU time** |
| **Hash Cache Size** (same Demo) | `419–423 MB` | `~60–70 MB` | **`~60–70 MB`** | **Up to −85% VRAM** |
| **GLWorker Sync (`GLSync`)** | — *(no GLWorker)* | **`112.0–114.8 ms / 500 ms`** | **`129.1–131.7 ms / 500 ms`** | `rhw` syncs `28.2 → 0.0`, `oth` syncs `70.4 → 26.4–29.3` |
| **Intro FMV** | `17.84 FPS` (`60%`)‡ | — | **`29.84–29.92 FPS`** (`100%`) | **Up to +68% (full 30 FPS)** |
| **Menus & Loading Screens** | Sub-realtime / stuttery | **`59.69 FPS`** (`100%`) | **`59.6–61.7 FPS`** (`100%`) | **Full speed** |

*\*Measured via on-screen overlay on the exact same Demo savestate at `t=18s` (`32.6k PRIM`, `934 DRW`, `7.22 FPS`) and `t=30s` (`28.5k PRIM`, `790 DRW`, `9.01 FPS`). (An earlier in-progress Iter 15 build baseline was `23.86 FPS`.)*  
*†Iter 75b (Top 40 EE/IOP optimizations + `MTVU::WaitOnSize()` ring-wrap fix + clean **11m 15s real-gameplay IR PGO** `armee2_v3.profdata`, 72.2B samples, **0 hash mismatches**). Back-to-back 60s no-vsync benchmark (`n=106` steady-state windows) improved EE thread time `14.51 → 14.06 ms` (`−1.06 ms / −7.0%` vs `pgo_v2`'s `15.12 ms`!), FPS `56.39 → 57.21` (`p10: 47.73 → 51.16`), and `GLSync` `140.9 → 131.7 ms` (`125.7 ms` on 30s slice).*  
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
- **Iter 75 EE JIT & runtime additions (ARMv8.0-A + CRC32 / Cortex-A73):** `DispatcherRegDirect` (cold `cpuRegs.pc` store on `JITCompile`/`Unmapped` only) + `JR`/`JALR` `w15` direct dispatch + 12B compact fallback stubs (`fallbacks[16]`); expanded `recDelayOpCannotRedirectPc` (aligned fastmem loads/stores excluding unaligned/sync ops, pure fast-FPU, native MMI); `v8–v15` gated in `microRegAlloc` macro mode to keep EE FPR cache live across safe COP2 ops; cached `+fmax`/`-fmax` (`s25`/`s26`) with `armFprInvalidateFmax()` safety guard; FPR cache kept live across fast-FPU `DIV_S`/`SQRT_S`/`RSQRT_S`; partial GPR flushes for all `opcode == 0x1C` MMI/pipeline-1 ops; NEON vectorized `PMULTH`/`PMADDH`/`PMSUBH`/`PHMADH`/`PHMSBH`/`PADSBH`/`PMFHL`/`PINTEH`/`PINTH`/`PEXT5`/`PPAC5`; `SMADDL`/`UMADDL` `emitMadd` + branchless `emitDivS`/`emitDivU`; single-pass `has_cop2` in `recScanBlockEnd` (skipping `s_instCache` memset when unused); unconditional forward-jump superblock continuation + branch-likely NOP delay skip; `armStartBlock(8)` L1I alignment; inline `WriteCP0Config`, constant `LQ`/`SQ` `& ~0x0F` fold, `SQ $0` `Movi 0`, `recCFC2`/`recCTC2` cleanups; flat sorted `std::vector` for `LoadstoreBackpatchInfo`; power-of-2 shift in `rcntSyncCounter()`; cache-line aligned `mtvuInterrupts` + EE-local `m_cached_read_pos` + 2-segment `VU_Thread::VifUnpack` + inline `vifX.cmd == 0` NOP fast-path.

### 2. ARM64 R3000A IOP Recompiler & BIOS (`pcsx2/arm64/aR3000A.cpp`, `pcsx2/IopBios.cpp`)
- Pinned base registers (`x19 = &psxRegs`, `x20 = iopMem->Main`, `x21 = recRAM`, `x22 = s_iopJumpCache`) across `IopEnter` / `IopDispatcher` / `IopExit`.
- **5-slot per-block IOP GPR register cache** (`w23–w27`), saved/restored once in `IopEnter`/`IopExit`, flushed/killed on block exit and before interpreter/helper/unaligned ops.
- L1 IOP jump cache (`s_iopJumpCache`, 1024 entries / 16 KB) with kseg0/kseg1 mask (`& 0x1FFFFFFFu`), inline SMC invalidation on dirty `recRAM` stores, and cold-boot safety fixes.
- Inline IOP physical RAM (`< 2 MB`) fast-paths in `iopEmitLoad`, `iopEmitStore`, `iopEmitLWL`/`LWR`/`SWL`/`SWR`.
- Dirty-only `recClearIOP` page clearing and hoisted `!ps1_mode` fast execution loop.
- 512-entry caches in `IopBios.cpp` for `irxImportTableAddr()` and `irxImportExec()`, with `irxImportFuncname()` gated behind `PCSX2_DEVBUILD`.
- **Iter 75 IOP JIT & runtime additions:** 6-slot IOP GPR cache (`w23–w28`), intra-block `IopConstState` + `LUI + LW/SW` folding, page-level `s_iopCodePages` bitmap (`x21`) + collapsed `s_iopStoreLimit`, out-of-line cold stubs (`std::deque<IopColdStub>`), direct block-to-block `B` chaining (`s_iopBlockLinks`), compile-time IRX import stub resolution, inline ARM64 idle-loop fast-forward, `SLT*`+`BEQ`/`BNE` fusion, native `MFC0`/`MTC0`/`RFE`/`SYSCALL`/`BREAK`, fused `LWL+LWR`/`SWL+SWR`, `IopDispatcherDirect` + fold-hash (16 KB), `SXTH`/`SXTB`/`UXTH`/`UXTB` peephole, `ArmConstantPool::GetLiteral()` leak fix, `iopWaitCycles=768`, `psxRcntSync` power-of-2 shifts, `SPU2CanBatchTicks()` (`4×` tick batching) + hoisted `SPU2NotifyMixWorker()` + flat `pcm_cache_valid[]` + idle `ReadInput()` fast-return, gated `DEV9async`/`USBasync`, bulk `psxDma11`/`psxDma12` & direct `Sif0`/`Sif1` fast-paths, contiguous `Sio2Fifo`, and cached `cdvdReadDvdDualInfo` / hoisted `mechaDecryptBytes`.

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
- 4-way parallel CRC32 texture hashing with prefetching and `PCEE2_FAST_HASH` support.
- `AgeHashCache()` hitch reduction: replaced full $O(N \log N)$ `std::sort` with **`std::partial_sort`**, and capped normal overflow evictions at **16 textures/frame** (unlimited if over byte limit).
- Tuned defaults to `MAX_HASH_CACHE_SIZE = 1200` and `MAX_HASH_CACHE_BYTES = 512 MB` (`640 MB` kill threshold in `GSRendererHW.cpp`), overridable via `PCEE2_HC_SIZE`, `PCEE2_HC_AGE`, and `PCEE2_HC_MB`.

### 6. IPU / FMV NEON Acceleration (`pcsx2/IPU/`)
- Full ARM64 NEON 8×8 `IDCT_Block` (`transpose8x8` + `int32x4_t` butterflies + `vshrn_n_s32`) and NEON `IDCT_Copy` (`vqmovun_s16`).
- Zero-column / zero-row block skips and direct `IPU0`/`IPU1` DMA fast-paths in `ipuCSC()` and `mpeg2_slice()`.
- `yuv2rgb.cpp`: `vqrshrun_n_s16` + interleaved `vst4q_u8` RGBA store.

### 7. SPU2 Worker Thread (`pcsx2/SPU2/`)
- Offloaded `spu2MixCoreBody` to a dedicated **`SPU2Worker`** thread (2048-slot lock-free SPSC ring, pinned to a LITTLE/A53 core on big.LITTLE SoCs) with `SPU2SyncMixWorker()` safety barriers on KeyOn/KeyOff/register/freeze/reset/close paths.
- Fast-skipped stopped/silent voices when `!IRQEnable`, replaced 14× `udiv` in `Reverb.cpp` with 1× modulo + inline wrap, and unchecked `ADSR` phase lookup.

### 8. Platform, Core Options & Build (`cmake/BuildParameters.cmake`, `pcsx2/VMManager.cpp`, `pcee2-libretro/`)
- Topology-aware ARM64 thread pinning (`Pcee2PinThreadForRole`: pins `EE`, `MTVU`, `GLWorker`, `GS/RetroArch`, and `SPU2Worker` appropriately across 6-core big.LITTLE topologies like S922X).
- Updated and wired all 61 libretro core options in `libretro_core_options.h` and `Libretro.cpp`.
- Optimized ARM64 builds pass `-DARMEE2_ARM64_CPU=cortex-a73` (strictly ARMv8.0-A + CRC32) with inline LL/SC atomics in `cmake/BuildParameters.cmake`.

---

## Build Instructions

### Optimized ARM64 Build (Cortex-A73 / ARMv8.0-A + CRC32)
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
Optional: add Clang IR PGO via `-DCMAKE_C_FLAGS="-fprofile-use=/path/to/pcee2.profdata ..."` and matching `CMAKE_CXX_FLAGS` / `CMAKE_SHARED_LINKER_FLAGS`.

## Recent Async GL & ReadFIFO Optimizations (Iter 77b)

- **Async `~GSTextureOGL()` + `OMUnbindTextureByID(GLuint)`** (`GLState.h/.cpp`, `GSDeviceOGL.h/.cpp`, `GSTextureOGL.cpp`): tracks attached GL texture IDs (`current_rt_id`, `current_ds_as_rt_id`, `current_ds_id`) and deletes textures asynchronously via `EnqueueAsyncFn` instead of blocking `RunOnGLThread(..., 3)`.
- **Extended Render-Target Pool Age** (`GSDevice.cpp`): raised render-target `max_age` from `60` to `300` frames to reduce mid-scene surface eviction/recreation stalls.
- **Pipelined Async `EndPresent()` with Double-Buffered ImGui Snapshot** (`GSDeviceOGL.h/.cpp`): runs `ImGui::Render()` + `UpdateImGuiTextures()` on the GS thread, copies the draw lists into `m_imgui_snap[2]`, and dispatches `EndPresentLibretroAsync()` on GLWorker (bounded to 1 frame in-flight across 3 backbuffers, sync fallback only for `UserCallback` or timing queries). Adds `GLLibretro::AbortPacing()` before shutdown drain in `Destroy()` and `EnqueuePendingClear` in `PresentRect()`.
- **Lock-Free Double-Buffered `ReadFIFO` Depth Cache** (`Vif1_Dma.cpp`): replaced `std::mutex` with lock-free `buf[2]` + `std::atomic<u32> read_idx`, and throttled redundant `GSReadLocalMemoryUnsync` refreshes to every 16 frames when `g_armee2_skip_depth_rb` is enabled.
- **Reverted experimental `VifRawStream` (`MTVU_VIF_RAW_STREAM`)** while retaining the MTVU ring-wrap cache invalidation fix and Iter 76a-v2 cleanups.
- **Measured Result (60s demo, `ARMEE2_STALL_PROF=1`, aligned `[10:117]`):** `GLSync` dropped `136.1 -> 75.1 ms` (`-44.8%`, sync count `33.5 -> 11.5`, `ep_im=60 -> 0`), `RAPres` dropped `62.2 -> 48.0 ms`, `sp17` spikes dropped `6 -> 2` (`0` in 30s window), and avg FPS rose `56.19 -> 57.92` (`>=58.0 FPS`: `43.9% -> 53.3%`, late window `61.2%`).

## Non-Blocking Clears & Full GLWorker State Isolation (Iter 77c)

- **Zero-Wait `ClearRenderTarget` / `ClearDepth` / `InvalidateRenderTarget`** (`GSDevice.h/.cpp`, `GSDeviceOGL.h/.cpp`): added `virtual bool ClearNeedsInFlightWait() const` (default `true`, overridden to `!m_gl_worker_enabled` in `GSDeviceOGL`) so clears no longer spin and trigger `FlushGLWorker()`.
- **GLWorker Clear-State Isolation** (`GSDeviceOGL.cpp`, `GSTextureOGL.cpp`): `CommitClear()` returns early when `m_gl_worker_enabled`; added `ClearRenderTargetNow()` for `DoMerge` internal clears; enqueued clears by value on the GS thread for `DoMerge`, `DoInterlace`, `PresentRect`, `RenderHW` (async + fallback), and texture `Update`/`Map`/`CopyFromTexture` fallbacks; removed `WaitForTextureNotInFlight()` from `~GSTextureOGL()`; guarded `OMSetRenderTargets`, `RenderHWImpl`, and `CopyRect` against reading/writing `GSTexture::m_state` on GLWorker.
- **Measured Result (60s demo, `ARMEE2_STALL_PROF=1`, aligned `[10:122]`):** `GLSync` dropped **`74.2 -> 8.2 ms`** (`oth=7.7 -> 0.0`, **`-94.0%` vs Iter 75b `136.1 ms`**), `EE` improved `14.38 -> 14.23 ms` (`-0.15 ms`), `>=58.0 FPS` rose `58.0% -> 61.6%` (`66.7%` late), and `CPUPark` rose `32.3 -> 35.6 ms`.

### Iteration 79 — R5900 ARM64 JIT Optimization Pass
- **Direct 32-bit FP Fastmem (`aR5900.h`, `aR5900.cpp`, `RecStubs.cpp`, `aR5900FPU.cpp`):** Added `armTryEmitFastmemFpr32()` emitting a single 4-byte `Ldr`/`Str sreg.S(), [x28, addr]` and `size_in_bits == 32 && is_fpr` backpatch handling in `vtlb_DynBackpatchLoadStore()` (with `x15` preserved across C++ calls), removing the Cortex-A73 int↔FP cross-domain stall for `LWC1` and cached `SWC1`.
- **Fused `Fmadd`/`Fmsub`, Cached `+/-fmax`, Pure VFP Converts (`aR5900FPU.cpp`):** Replaced 2-op `Fmul`+`Fadd`/`Fsub` in fast-FPU `emitFpuMulAcc` with single-instruction fused `Fmadd`/`Fmsub` (`8c -> 4c`) and added `pin_c` to `fprCacheAlloc`/`fprCacheWrite` (also pinned `fs, ft` in `emitFpuBinary`). Reused cached `s25`/`s26` in `armEmitABS_S`, extracted `ensureFmaxLoaded()` and hoisted it before internal branches in fast-FPU `DIV.S`/`SQRT.S`/`RSQRT.S` (resetting `s_fmaxLoaded` on slow-path merges), and switched fast-FPU `CVT.W`/`CVT.S` to direct VFP `Fcvtzs`/`Scvtf`.
- **Superblock Continuation & Inline CP0 Config (`aR5900.cpp`):** Allowed unconditional and conditional forward superblock branch-inlining after COP2 exits when `!next_has_cop2` (resetting `block_has_cop2 = false` on entry), and inlined `WriteCP0Config` in `armEmitMTC0`.
- **Measured Result (60s demo, `ARMEE2_STALL_PROF=1`, VU-aligned vs Iter 77c):** Steady-state (`VLT`) FPS **`57.84 -> 58.36`** (`+0.52`), p10 **`49.63 -> 51.57`** (`+1.94`), `EE` **`14.07 -> 13.83 ms`** (`-0.24 ms`), `GS` **`8.96 -> 8.60 ms`**, `VU` **`10.30 -> 10.00 ms`**, `GLSync` **`9.3 -> 8.8 ms`** (`oth=0.0`); full aligned (`VUA`) FPS `57.44 -> 57.56`, med `58.73 -> 59.08`, p10 `51.26 -> 51.85`, `>=58.0%`: `54.4% -> 57.0%`.

### PGO v4 Refresh (Real Gameplay, Iter 79)
- **Profile (`armee2_v4.profdata`):** Captured 10m 5s real gameplay (`71.03B` total counts, `24,370` functions, `188,004` blocks; `GLWorkerLoop` `8.02B`). Rebuilt all 721 targets with **`0` hash mismatch warnings**, restoring ~`7.0B` discarded counts from Iter 77c + 78 + 79.
- **Measured Result (60s demo, `ARMEE2_STALL_PROF=1`, VU-aligned vs Iter 79 PGO v3):** `EE` improved **`14.34 -> 14.13 ms`** (`-0.21 ms`; in-race `VUA+1` **`14.23 -> 14.02 ms`**, steady-state `VLT` **`13.81 -> 13.62 ms`**), EE spikes `>15.5 / >17.0 ms` fell **`40/8 -> 34/5`** (heavy `V30` `>17.0 ms`: **`4 -> 1`**), `GS` **`9.09 -> 8.98 ms`**, `>=58.0 FPS` rose **`58.8% -> 60.5%`** (steady-state `VLT` **`71.4%`**, med **`59.47`**), and `GLSync` remained **`8.7 ms`** (`oth=0.0`) in-race.

### Iteration 80 — `MTVU` Hot-Field Layout, 64B `Gif_Path`, `VIF`/`IopCounters`/IOP JC
- **`VU_Thread` Layout (`MTVU.h`):** Moved all hot control fields before the 16 MB `buffer[]` so ARM64 emits single-instruction immediate offsets instead of `mov/movk +0x1000084` across a 16 MB gap.
- **64B Cache-Line Alignment & Hot Loops (`Gif_Unit.h`, `Vif_Transfer.cpp`, `IopCounters.cpp`, `aR3000A.cpp`, `RecStubs.cpp`):** Aligned `Gif_Path::buffer` to 64 bytes; cached `vifpacketsize` and `data[0]` in locals inside `vifTransferLoop`; cached `cur_cycle`, fast-skipped stopped counters, and added `_rcntSetActive()` in `psxRcntUpdate()`; checked `s_iopJumpCache` before `recLUT` in `recExecuteBlock()`; preserved `s25`/`s26` (`+/-fmax`) in the free 8 bytes of the cold fault thunk stack frame.
- **Measured Result (60s demo, `ARMEE2_STALL_PROF=1`, vs Iter 79 PGO v4, identical `b0=n0=13`):** In-race (`VUA+1`) `EE` avg **`14.04 -> 13.94 ms`**, `p95` **`17.12 -> 16.70 ms`** (`-0.42 ms`), `p99` **`17.58 -> 17.43 ms`**, **`<=16.67ms`: `93.0% -> 94.7%`** (`V30`: `96.6% -> 98.3%`), `sp15.5/sp17`: **`36/6 -> 30/4`**, `>=58.0 FPS`: **`60.5% -> 62.3%`** (`VLT`: `71.9%`), `GLSync` flat at `8.0 ms` (`oth=0.0`).

### Iteration 81 — Unaligned Fastmem, `fmax` Across Fastmem, `SMULH` MMI & Copy Alignment
- **Unaligned Ops & `s25`/`s26` (`aR5900.h`, `aR5900.cpp`, `aR5900LoadStore.cpp`):** Added `armTryEmitFastmemScalar64` and converted all 8 unpaired unaligned ops (`LWL`/`LWR`/`SWL`/`SWR`/`LDL`/`LDR`/`SDL`/`SDR`) to fastmem with raw address preserved in `w9`. Expanded `fmax_safe_op` to keep `s25`/`s26` (`+/-fmax`) live across fastmem loads/stores (with `armFprInvalidateFmax()` inside `armEmitVtlb{Read,Write,ReadQuad,WriteQuad}`).
- **`SMULH` & Memory Paths (`aR5900MMI.cpp`, `Gif_Unit.h`, `Vif1_Dma.cpp`):** Replaced 64-bit `SDIV` by `0xFFFFFFFF` in `emitPMADDWLane`/`emitPMSUBWLane` with Clang's exact 6-insn `SMULH` sequence (and removed unused `kHalfwordMacOff`); added inline `16`/`32`/`48`/`64`-byte `std::memcpy` fast paths in `CopyGSPacketData()`; switched `LaggedDepthSlot::buf[2]` to 64-byte aligned buffers.
- **Measured Result (60s demo, `ARMEE2_STALL_PROF=1`, vs Iter 80):** In-race (`VUA+1`) FPS **`58.03 -> 58.28`** (`+0.25`), `Park` **`36.6 -> 39.3 ms`**, `EE` **`13.88 ms`** (`94.7% <= 16.67ms`); steady-state (`VLT`) FPS **`58.08 -> 58.65`** (`+0.57`), med **`59.41 -> 59.69`**, p10 **`51.39 -> 52.48`**, `>=58.0%`: **`66.1% -> 69.6%`**, `EE p99`: **`18.21 -> 17.31 ms`** (`-0.90 ms`), `Park` **`41.9 -> 46.9 ms`**.

### Iteration 83 — MTVU Pinned Constants (`v25–v28`), `divFlag`, `compareState` & `quickDirtyMask`
- **MTVU JIT (`aVU_IR.h`, `aVU_Misc.inl`, `aVU_Clamp.inl`, `aVU_Upper.inl`, `aVU_Lower.inl`, `aVU_Branch.inl`, `aVU.cpp`, `aVU.h`):** Pinned `±FLT_MAX`, `{1,2,4,8}`, and `{8,4,2,1}` in `v25–v28` for micro mode (`!mVU.cop2`) with reloads at dispatchers/XGKICK/normJump/waitMTVU and `kBakVecSave = kVecSave = 29` (fixed `mVUwaitMTVU` still saving `25`). Replaced 4-insn `divFlag` immediates with `RMVUFLAGS`-relative stores, inlined 96-byte `u64` `compareState()` with early-out (eliminating `memcmp` PLT), and added `quickDirtyMask[]` for O(dirty) `mVUclear()`.
- **Reverted during bisect:** `FMLA`/`FMLS` fusion in `aVU_Upper.inl` (shared with EE `COP2` macro mode; caused mid-race scene divergence at `k=20`) and the 3-file GS patch (`Transfer<3>`/`GSState::Write` de-inlining + `2.48B` discarded PGO counts caused `GS +0.45 ms`).
- **Measured Result (60s demo, matched `n=114` vs Iter 81, exact scene cadence):** **`VU` (MTVU) improved `10.27 -> 9.52 ms` (`-0.75 ms`, `-7.3%`)**, `GLSync` **`8.4 -> 7.9 ms`**, `GS` `9.03 -> 9.01 ms`, `EE` `13.91 -> 13.94 ms` (`93.0% <= 16.67ms`), `FPS` `58.24` (tied, EE-bound).

### Iterations 84–96 — Lossless EE/IOP/VIF/SPU2/GLWorker Pass & Clean PGO v6 Refresh
- **MTVU, VIF & GIF (`MTVU.h/.cpp`, `Vif_Transfer.cpp`, `Vif_Unpack.cpp`, `Gif.cpp`, `Gif_Unit.h`, `USB.h/.cpp`):** Fixed `WaitOnSize()` `<` → `<=`, inlined `ReserveSpace()` fast path, `4×u64` 30B `VifUnpack` header copy, inline `16/32/48/64B` `VifUnpack` `memcpy`; cached `vifXRegs.cycle.cl`, marked `WRITERING_DMA` `__fi`; inlined `NOP`/`STCYCL`/`OFFSET`/`BASE`/`ITOP`/`STMOD`/`STMASK`/`STROW`/`STCOL` and collapsed `DIRECT`/`DIRECTHL` pass-0 → pass-1 in `vifTransferLoop`; deferred `wl`/`isFill` off MTVU full-transfer fast path in `nVifUnpack()`; inlined `IsUSBConnected()`; converted `TransferGSPacketData()` `if` chain to `switch` with `pMem` prefetch in `CopyGSPacketData()`. *(Reverted scalar `u64` copy loop and `stnp` non-temporal stores after Cortex-A73 shared-L2 tests showed regressions.)*
- **EE R5900 JIT (`aR5900.cpp`):** Added `s_eeMonoIC[1024]` (`16 KB`) + `DispatcherRegDirectMono` (`ee_Dispatcher*` dropped `1.99% → 1.14%`, `-43%`!); added canonical `sext32_mask` tracking (extended to `AND`/`OR`/`XOR`/`NOR`, `DADD`/`DADDU`/`DSUB`/`DSUBU` moves, and `DSRL32`); added 1-entry consecutive fastmem `LQ→SQ` / `LQC2→SQC2` `RQSCRATCH` bypass eliminating store-to-load forwarding stalls; added opt-in `ARMEE2_PERF_MAP=1` JIT symbol map dumper.
- **IOP R3000A JIT (`aR3000A.cpp`):** Inlined 2-level `recLUT` fallback inside `IopDispatcherDirect`; added `s_iopMonoIC[1024]` (`16 KB`) + `IopDispatcherDirectMono`; extended direct `B` chaining to call-free delay slots, `REGIMM` (`BLTZ`/`BGEZ`), and `SLT+BEQ/BNE` fusion; compile-time `s_iop_isc_mode` + deleted dead `s_iopStoreLimit` (only exits `MTC0 Status` if bit 16 flips); converted `s_iopCodeLines` to a 4 KB byte-per-512B table (`3` insns vs `5` insns + variable shift on every dynamic store); cold `IopColdKind::Smc` stub for constant-addr stores. *(Reverted 7-slot `x22` reclaim after regression.)*
- **SPU2 & GLWorker (`IopCounters.cpp`, `Mixer.cpp`, `spu2sys.cpp`, `defs.h`, `GSDeviceOGL.cpp`):** Batched `s_mix_head_local` with producer-local `s_cached_mix_tail`; raised `SPU2CanBatchTicks()` `r6 * 4 → r6 * 16` *(reverted `r6 * 32`)*; inlined `spu2ReadCoreInputFast()`, hoisted `KeyOff`/`KeyOn` out of `TimeUpdate()` tick loop, branchless `OutPos` wrap, single-check early-out in `V_VolumeSlideLR::Update()` (`655M` calls); switched `GLWorkerLoop`'s spin poll to `load(relaxed)` + `atomic_thread_fence(acquire)` on exit. *(Reverted `GSState.cpp` software prefetches and `HwRead.cpp` INTC reorder after Iter 94 regression.)*
- **Clean PGO v6 (`armee2_v6.profdata`):** `30.53B` counts (`24,373` functions, `188,473` blocks) from 30s cold boot + 240s demo savestate. Rebuilt all `722` targets (`49 MB`) with **`0` hash mismatch warnings**.
- **Measured Result (Iter 96, 60s demo, `n=114`, exact cadence vs Iter 83):** **`EE` `13.94 -> 13.68 ms` (`-0.26 ms`)**, **`p95` `16.75 -> 16.53 ms`**, **`p99` `17.25 -> 16.89 ms` (`-0.36 ms`)**, **`<=16.67ms`: `93.0% -> 97.4%` (`+4.4%`)**, **`sp>15.5 / >17.0`: `32/3 -> 25/0` (zero `>17ms` spikes!)**, **`GS` `9.01 -> 8.96 ms`**, **`VU` `9.52 -> 9.47 ms`**, **`CPUPark` `37.7 -> 43.9 ms` (`+6.2 ms`)**. Full `n=135`: `EE=14.01 ms`, `p99=16.91 ms`, `<=16.67ms=94.8% (+6.7%)`, `sp=39/1`, `GS=9.17 ms`.

### Iterations 96b & 99–102 — Cold-Boot `IsC` Fix, IOP Superblocks & Forward-Link Backpatching, Clean PGO v7
- **Cold-Boot `IsC` Flip Fix (Iter 96b, `aR3000A.cpp`):** Called `armEmitCall(&recUpdateIopStoreLimit)` inside the cold `MTC0 Status` bit-16 (`IsC`) flip exit stub (`0` hot-path overhead), fixing a cold-boot hang where BIOS I-cache flush stores wiped IOP RAM. Verified FMV playback (`max GS=1.79`). *(Reverted Iter 97 `2 MB` `Gif_Path` shrink to preserve 100% savestate compatibility, and Iter 98 2-way fold-hash IC after EE regression.)*
- **IOP Forward-Branch Continuation & Side-Exit Superblocks (Iter 99–100, `aR3000A.cpp`):** Added unconditional forward `J`/`BEQ $0,$0`/`NV` continuation within the same 4 KB page (keeping all 6 IOP GPR cache registers + `IopConstState` live) plus up to 8 forward conditional `IopSideExit` superblocks (including `SLT*+BEQ/BNE` fusion, `body_all_nops = false` cleanup, and full `[startpc, max_pc)` `s_iopCodeLines` marking). *(Reverted larger `16`-exit / `192`-insn caps after L1I pressure.)* `EE`: **`13.68 -> 13.53 ms`**, `sp15.5`: **`25 -> 20`**, `GS`: `8.92 ms`.
- **IOP Forward-Link Backpatching & `iopMult` 64-bit Store (Iter 101, `aR3000A.cpp`):** Fixed `recIopEmitChainToPc()` so uncompiled non-ROM forward targets (`cur == 0`) emit a patchable `B` to a cold `ChainFallback` stub, register in `s_iopPendingLinks`, and backpatch all waiting `s_iopBlockLinks[self_slot]` entries to `entry` in `recRecompile()` via `armEmitJmpPtr(..., true)` instead of permanently routing through `s_iopJumpCache`. Replaced `iopMult`'s split `LO`/`HI` stores with a single `Ror(RSCRATCH, RSCRATCH, 32); Str(RSCRATCH, iopHi());`. `EE`: **`13.53 -> 13.25 ms` (`-0.28 ms`)**, **`p95`: `16.38 -> 15.92 ms`**, **`p99`: `16.86 -> 16.33 ms`**, **`<=16.67ms`: `99.1%`**, **`sp`: `10/0`**, **`GS`: `8.89 ms`**.
- **Clean PGO v7 (`armee2_v7.profdata`, Iter 102):** **`35.40B` total counts** (`24,375` functions, `188,550` blocks) captured from 35s cold boot (no inputs, real non-zero FMV counts: `yuv2rgb_neon=7.78M`, `IPU0dma=829K`, `dmaIPU1=342/646`) + 240s demo savestate. Rebuilt all `721` targets (`49 MB`) with **`0` hash mismatch warnings** and **`0` profile warnings**.
- **Measured Result (Iter 102, 60s demo, `n=114`, exact cadence vs Iter 83):** **`EE` `13.94 -> 13.21 ms` (`-0.73 ms`)**, **`p95` `16.75 -> 15.82 ms` (`-0.93 ms`)**, **`p99` `17.24 -> 16.18 ms` (`-1.06 ms`)**, **`<=16.67ms`: `93.0% -> 100.0%` (`full n=124: 100.0%`!)**, **`sp>15.5 / >17.0`: `32/3 -> 9/0` (`-72%` spikes, zero `>17ms`!)**, **`GS` `8.95 ms`**, **`VU` `9.45 ms`**, **`GLS` `8.4 ms`**, **`CPUPark` `44.1 ms`**. **120s verify:** `n=114` **`FPS=58.43`**, **`EE=13.26 ms`**, **`<=16.67ms=99.1%`**, **`sp=12/0`**, **`CPUPark=48.8 ms`**; full `n=240` **`EE=13.63 ms` (`-0.32` vs Iter 96)**, **`<=16.67ms=94.6%` (`+7.2%` vs Iter 96)**, **`sp=59/7` (vs `76/17`)**. **Cold-boot FMV verified:** `max GS=1.78`.

### Iterations 103–106 — `s_iopMonoIC` SMC Fix, Inline `vifUnpackSetup`, IOP `Ubfx` + `Ccmp` Exits & Clean PGO v8
- **SMC Compatibility Fix (`aR3000A.cpp`):** Invalidated matching `s_iopMonoIC` entries inside `recIopSmcInvalidate(u32 paddr)` (`0` hot-path cost). *(Reverted Iter 103 `noinline` experiment after discarding `1.09B` PGO counts in `_cpuEventTest_Shared`.)*
- **VIF & IOP Counters (`Vif_Transfer.cpp`, `IopCounters.cpp`):** Inlined `vifUnpackSetup<idx>` fast path (`unpackcalls < 3 && wl <= cl`) inside `vifTransferLoop` (skipping `~60M` out-of-line calls and `vifX.vifpacketsize` store/reload) + `transferred & 3`; marked `static psxRcntSync` and `static _rcntTestTarget` `__fi` (skipping `~138M` internal calls).
- **IOP JIT Exit Folding (`aR3000A.cpp`):** Replaced 3-insn fold-hash with 1-insn `Ubfx` in `iopJumpCacheIdx`/`IopDispatcherDirect`/`IopDispatcherDirectMono`; hoisted `Ldr(iopCycleEE)` ahead of `Add(cycle)` in `emit_cycle_tail`; folded all **8** IOP dual-branch exit checks (`B.le + Ldr + Cmp + B.pl`) into `Ldr + Ccmp(gt, a64::NoFlag) + B.ge`.
- **Clean PGO v8 (`armee2_v8.profdata`):** **`34.99B` total counts** (`24,373` functions, `188,729` blocks, real non-zero FMV counts: `yuv2rgb_neon=7.78M`, `IPU0dma=829K`, `dmaIPU1=342/646`). Rebuilt all `721` targets (`50 MB`) with **`0` hash mismatch warnings** and **`0` profile warnings**.
- **Measured Result (Iter 106):** **60s demo (`n=114`):** **`FPS=58.31`**, **`>=58 FPS=62.3%`**, **`<=16.67ms=100.0%` (`full n=125: 100.0%`)**, **`EE=13.26 ms`**, **`VU=9.34 ms`**, **`GLS=7.9 ms`**, **`CPUPark=47.0 ms`**. **120s verify (`retest`, all 243 windows):** `n=114` **`EE=13.20 ms`**, **`p95=15.82 ms`**, **`<=16.67ms=100.0%`**, **`sp=10/0`**, **`CPUPark=48.2 ms`**; full `n=243` **`EE=13.50 ms` (`-0.13` vs 102, `-0.45` vs 96)**, **`p95=16.50 ms`**, **`p99=16.99 ms` (`-0.30` vs 102, `-0.99` vs 96)**, **`<=16.67ms=96.7%` (`+2.1%` vs 102, `+9.3%` vs 96)**, **`sp=53/3` (vs `59/7` & `76/17`)**. **Cold-boot FMV verified:** `max GS=1.77`.

### Iterations 108–110 — Bit-Exact NEON (`recClear`, `PHMADH`/`PHMSBH`, `SPU2`) & Cross-Core L2 False-Sharing Fixes
- **VU1 `FMLA`/`FMLS` Tested & Reverted (Iter 108, `aVU_Upper.inl`):** Even gated strictly to `!mVU.cop2` and no-clamp configs, fused `FMLA`/`FMLS` regressed `VU` (`9.34 -> 9.42 ms`), `GLS` (`7.9 -> 21.5 ms`), and `p99` (`16.32 -> 16.86 ms`), and shifted demo rounding/cadence. Non-fused `FMUL`+`FADD` is both faster on Cortex-A73 and more faithful to PS2 VU hardware.
- **NEON `recClear()` & `PHMADH`/`PHMSBH` (Iter 109, `aR5900.cpp`, `aR5900MMI.cpp`):** Added 2-slot `uint64x2_t` NEON sweep (`vld1q_u64`/`vceqq_u64`/`vorrq_u64`) in `recClear()`'s 64 KB fast path; replaced scalar `emitPHMPair()` (~48 cross-domain insns + 8 stores + 2 reloads) with pure NEON `emitPHMVec()` using only `v27–v31` (preserving `v25–v26` FPU `±fmax` cache). `EE`: `13.26 -> 13.22 ms`, `sp15.5`: `15 -> 10` (`-33%`).
- **SPU2 NEON & Cross-Core L2 Isolation (Iter 110, `SPU2/Mixer.cpp`, `GSDeviceOGL.h`, `MTVU.h`):** Vectorized `SPU2::GetVoiceValues()` (`p0 <= 28`) with ARMv8.0-A NEON (`vmovl_s16`/`vmulq_s32`/`vshrq_n_s32`/`vaddvq_s32`, bit-exact). Isolated cross-cluster/cross-core atomics onto dedicated 64-byte cache lines: `s_mix_head`/`s_mix_tail`/producer-local cursors/`s_mix_busy`/`s_mix_sleeping`/`s_mix_flush` (A73↔A53), GS-local `m_gl_arena_head`/`m_gl_arena_tail_cached`/`m_gl_worker_sleeping` (`GS cpu2`↔`GLWorker cpu3`), and `VU_Thread::vuCycles[4]`/`vuCycleIdx`.
- **Measured Result (Iter 110, all-time high FPS):** **60s demo (`n=114`):** **`FPS=58.39` (`full n=124: 58.30`)**, **`<=16.67ms=100.0%` (both)**, **`EE=13.24 ms`**, **`sp=11/0`**, **`GLS=7.9 ms`**, **`CPUPark=47.6 ms`**, **`>=58 FPS=62.3%`**. **120s verify (all 242 windows):** `n=114` **`FPS=58.50`**, **`<=16.67ms=100.0%`**, **`sp=13/0`**, **`>=58 FPS=61.4%`**; full `n=242` **`FPS=57.75`**, **`GS=9.15 ms`**, **`VU=9.76 ms`**, **`GLS=7.6 ms`**, **`<=16.67ms=95.9%`**, **`sp=57/4`**. **Cold-boot FMV verified:** `max GS=1.77`.

### Iterations 111–112b — Shared 1 MB L2 Cache Hierarchy Pass, `MADV_HUGEPAGE` THP & `Gif_Path` Soft-Wrap
- **Cross-Core False-Sharing Elimination (Iter 111, `MTGS.cpp`, `MTVU.h`, `GSDeviceOGL.h`, `SPU2/Mixer.cpp`):** Isolated `s_SignalRingEnable`/`s_SignalRingPosition` and `s_QueuedFrameCount`/`s_VsyncSignalListener` onto dedicated 64B cache lines (keeping EE-only `s_packet_*` with `s_WritePos`) and guarded idle `exchange(false)` calls with `load(relaxed) && exchange(false)`; isolated `VU_Thread::semaEvent`, `VU_Thread::vif`, `GSDeviceOGL::m_gl_worker_mtx`, and `SPU2` `s_mix_mtx` onto dedicated 64B cache lines.
- **Linux 2 MB Transparent Huge Pages (Iter 111, `Memory.cpp`, `MTVU.cpp`, `GSDeviceOGL.cpp`):** Opted `s_code_memory` (`305 MB` JIT cache), `VU_Thread::buffer` (`16 MB`), and `m_gl_arena` (`16 MB`) into `MADV_HUGEPAGE` (guarded by `#if defined(__linux__) && defined(MADV_HUGEPAGE)`), matching kernels configured with `THP=[madvise]`.
- **`Gif_Path` L2-Hot Soft-Wrap & External `g_gifReadAmountHot[3]` (Iter 112b, `Gif_Unit.h/.cpp`, `MTGS.cpp`, `GSLocalMemory.h`):** Kept `Gif_Path` / `Gif_Path_MTVU` binary layout 100% byte-identical for savestates (`FreezeMem`) by moving the per-path atomic counter to an external `alignas(64)` array `g_gifReadAmountHot[3]`; added zero-wait soft-wrap at `512 KB` inside the `9 MB` buffer (when `off >= 256 KB && rem <= 64 KB && gsPack.readAmount == 0 && g_gifReadAmountHot == 0`) to keep producer→consumer handoff L2-hot; relaxed `GSLocalMemory::psm_t` `alignas(128)` → `alignas(64)`.
- **Measured Result (Iter 112b):** **60s demo (`n=114`):** **`EE=13.11 ms` (`-0.83 ms` vs Iter 83, ALL-TIME LOW!)**, **`full n=125: 13.28 ms`**, **`>=58 FPS=66.7%` (`+4.4%` vs 110, ALL-TIME HIGH!)**, **`GS=8.91 ms`**, **`VU=9.36 ms`**, **`GLS=7.9 ms`**, **`p95=15.93 ms`**, **`p99=16.32 ms`**. **120s verify (all 240 windows):** `n=114` **`FPS=58.35`**, **`EE=13.25 ms`**, **`p95=15.89 ms`**, **`<=16.67ms=99.1%`**, **`sp=11/0`**; full `n=240` **`<=16.67ms=97.1%` (ALL-TIME HIGH, `+9.7%` vs 96!)**, **`p95=16.46 ms` (ALL-TIME LOW!)**, **`EE=13.56 ms`**, **`sp=55/5`**. **Cold-boot FMV verified:** `max GS=1.77`.

### ARM64 Cache Hierarchy Completion + Bit-Perfect NEON MMI + PGO v9 (Iter 113–116)
- **`pcsx2/GS/Renderers/OpenGL/GSDeviceOGL.h`:** Reduced `kGLCmdRingSize` from `2048 → 1024` (`~676 KB`, fits inside 1 MB shared L2; verified `GS=8.89 ms` once PGO counts are aligned).
- **`pcsx2/GS/GSClut.h` / `pcsx2/GS/GSClut.cpp`:** Replaced per-instance `m_wc[2][16][64]` (`32 KB`) with shared `static u8 s_wc_idx[2][16][64]` (`2 KB`) + `static const writeCLUT s_wc_fns[13]` (`208 B`).
- **`pcsx2/arm64/aR5900.cpp` & `pcsx2/arm64/aR3000A.cpp`:** Compacted EE & IOP jump caches and MonoIC entries from 16 bytes (`{u32 pc; u64 ptr;}`) to 8 bytes (`{u32 pc; u32 rec_offset;}`), halving L1D footprint from `64 KB → 32 KB`.
- **`pcsx2/arm64/aR5900MMI.cpp`:**
  - Vectorized `PMFHL.LW` (`sa=0x00`) and `PMFHL.UW` (`sa=0x01`) with `Trn1`/`Trn2` (`8 → 4` insns).
  - Vectorized `PMFHL.SLW` (`sa=0x02`) with `Trn1` + `Sqxtn` + `Sxtl` (`24 → 6` insns, bit-exact across full signed 64-bit range).
  - Replaced redundant self-copy `Ins` ops in `PEXEH`/`PEXEW`/`PEXCH`/`PEXCW` with `Mov` + pair swaps; paired GPR loads in `PMTHL` with `Ldp`.
- **Clean PGO v9 (`armee2_v9.profdata`, 0 hash mismatches across 721 targets):** Reclaimed discarded counts (`recResetRaw` IOP `5.73B` / EE `46.1M`, `recClear` `184M`, `GetValidSize` `3.75M`, FMV `yuv2rgb_neon` `7.58M`).
- **Measured Result (Iter 116):** **60s demo (`n=114`):** **`EE=13.02 ms` (ALL-TIME LOW, `-0.92 ms` vs Iter 83!)**, **`p95=15.63 ms`**, **`p99=16.09 ms`**, **`<=16.67ms=100.0%`**, **`sp=8/0`**, **`GS=8.89 ms` (ALL-TIME LOW!)**, **`VU=9.42 ms`**, **`GLS=8.2 ms`**, **`FPS=58.23`**; `full n=126`: **`EE=13.20 ms`**, **`p95=15.95 ms`**, **`<=16.67ms=100.0%`**. **120s verify (`n=244`):** `n=114` **`EE=13.07 ms`**, **`p95=15.58 ms`**, **`<=16.67ms=100.0%`**, **`sp=7/0` (ALL-TIME LOW!)**, **`FPS=58.32`**, **`>=58=61.4%`**; full `n=244` **`EE=13.30 ms`**, **`p95=16.39 ms`**, **`p99=16.94 ms`**, **`<=16.67ms=97.5%` (ALL-TIME HIGH!)**, **`sp=44/6`**. **Cold-boot FMV verified:** `max GS=1.71`.

### Zero-`GLSync` Async OpenGL + IOP `IsC` Fix + `s_frame_mutex` Unlock + Bit-Perfect NEON Batch B + PGO v10 (Iter 117–118)
- **`pcsx2/arm64/aR3000A.cpp`:** Stopped `CP0.Status.IsC` cache-isolation toggles from wiping the 32 MB IOP JIT cache (`1,562 → 8` resets, eliminating `45.8 GB` of `recLutReserve` zero-fills and L2 thrashing); `IsC == 1` steps via `recHelperInterpStep()` (covering both straight-line and delay-slot `MTC0 Status`) and resumes the warm JIT cache when `IsC == 0`; switched `recClearLUT()` to `std::memset`. Added NEON 16B `s_iopCodeLines` OR-reduce, 64B `recClearIOP()` slot skip, and `vld2q_u32` `s_iopMonoIC` sweep.
- **`pcsx2/GS/Renderers/OpenGL/GSTextureOGL.h/.cpp` & `GSDeviceOGL.cpp`:** Made `CreateSurface` 100% async via branchless `std::shared_ptr<GLuint> m_id_box` (with `FlushGLWorker()` guard in `GetNativeHandle()` for ImGui) and FIFO async `Update()`/`Map()` up to `4 MB` (`EnqueuePendingClear` first); reduced `WaitForLibretroPresent()` `cpu2` spin from `4000 → 200` (`RunOnGLThread`: `2,538 → 16` calls, `-99.4%`; `WaitForLibretroPresent` spins: `12.87M → 670K`, `-94.8%`; **0 gameplay `GLSync` stalls**).
- **`armee2-libretro/Libretro.cpp`:** Released `s_frame_mutex` before `OutputAudio()` + `glBlitFramebuffer()` + `s_video_cb()` in `HWRenderActive()` mode so EE never blocks at `WaitForRunToken()` during frontend present.
- **`pcsx2/arm64/aR5900.cpp`, `aR5900MMI.cpp`, `Vif_UnpackNEON.cpp`:** Bit-perfect ARMv8.0-A NEON: 64B cache-line `recClear()` + `s_eeMonoIC` sweep, 32B `LDP Q` (`v27–v31`) `recEmitManualProtection()`, `PMULTW`/`PMULTUW`/`PMADDUW` (`-37%` to `-50%` insns), `PROT3W` (`Ext`+2×`Ins`), and `xUPK_V4_5()` (`14 → 6` insns).
- **Clean PGO v10 (`armee2_v10.profdata`, 0 hash mismatches across 721 targets):**
  - **60s demo (`n=114`):** **`EE=12.94 ms` (SUB-13.00 ms, `-1.00 ms` vs Iter 83!)**, **`FPS=58.35`**, **`GLSync=0.0 ms (0 calls vs 405)`**, **`MaxAvg=31.4 ms` (`-7.3 ms`)**, **`>=58=60.5%`**, **`>=59=53.5%`**.
  - **120s verify (`n=244`):** `n=114` **`FPS=58.58` (ALL-TIME 120s HIGH!)**, **`EE=12.98 ms` (SUB-13.00 ms!)**, **`p99=16.08 ms`**, **`<=16.67=100.0%`**, **`GLSync=0.0 ms (0 vs 405)`**, **`MaxAvg=31.0 ms` (`-6.8 ms`)**, **`>=58=63.2%`**; full `n=244` **`FPS=57.80` (ALL-TIME FULL-120s HIGH!)**, **`EE=13.23 ms` (LOW!)**, **`VU=9.73 ms` (LOW!)**, **`GLSync=0.0 ms (0 vs 809)`**, **`MaxAvg=31.8 ms` (`-6.2 ms`)**, **`>=58=60.7%` (`+3.7%`)**.
  - **Visual & Cold-Boot FMV verified:** Clean gameplay screenshot (zero texture flickering/missing assets) and cold-boot `max GS=1.69`.

### GLWorker/Panfrost Overhaul + `GLCmdSlot::Pod` Zero-Alloc + GS Hotspots + PGO v11 (Iter 119–120)
- **`pcsx2/GS/Renderers/OpenGL/GSDeviceOGL.h/.cpp` & `GSTextureOGL.h/.cpp`:**
  - Batched `GLWorkerLoop` drain (up to 32 cmds per acquire fence, coalesced `m_gl_arena_tail`/`m_gl_cmd_tail` release stores, empty-spin `16000 → 1500` with `ARMEE2_GLW_SPINS` override), cutting `GLWorkerLoop` spin count **`3.04B → 301.9M` (-90.1%)**.
  - Fixed weakly-ordered ARMv8 Dekker wake-up races on `m_gl_worker_sleeping` and `m_libretro_end_waiting` with `std::atomic_thread_fence(seq_cst)`; converted `m_id_box` to `std::atomic<GLuint>`.
  - Replaced `std::function<void()>` heap allocations with a tagged **`GLCmdSlot` POD union** for `PendingClear`, `CopyRect`, `StretchRect`, `PresentRect`, `BeginPresent`, `EndPresentAsync`, `UpdateCLUT`, `ConvertIndexed`, `FilteredDownsample`, and `GenMipmap` (`364K+` zero-alloc dispatches).
  - Direct upload from `m_gl_arena` inside `UpdateAsyncImpl()` (`106K` uploads, skips second PBO `StrideMemCpy` + `glFlushMappedBufferRange` + syncs), tightly-packed `GL_UNPACK_ROW_LENGTH = 0`, kept `GL_PIXEL_UNPACK_BUFFER` bound across PBO uploads, added `unpack_buffer` guard in `IsCompressedFormat()`.
  - `EnqueuePendingClear` single-attachment `m_fbo_write` + `OMSetFBO(m_fbo_write)`; expanded `s_prog_mru[4] → s_prog_mru[8]`.
  - Added per-batch `GLW` (`cpu3`) timing/cmd/spin/sleep telemetry to `[STALL]` in `armee2-libretro/Libretro.cpp`.
- **`pcsx2/GS/Renderers/OpenGL/GLState.h/.cpp` & `GLStreamBuffer.cpp`:** Cached `array_buffer`/`uniform_buffer` and skipped redundant `glBindBuffer` in `FlushPending()` (and `GL_ELEMENT_ARRAY_BUFFER` inside `m_vao`).
- **`pcsx2/GS/GS.cpp` & `pcsx2/GS/Renderers/HW/GSRendererHW.cpp`:** `GSGetRGBA8AlphaMinMax` (`481M` iters: 4× accumulators, flat contiguous pass, 8-row early-out throttle) and `ClearGSLocalMemory` (`718M` iters: all 5 page-aligned loops unrolled 64B + `std::memset` for zero clears).
- **Measured Result (Iter 120, PGO v11, 0 hash mismatches across 721 targets):**
  - **120s (`n=114`):** **`FPS=59.03` (ALL-TIME HIGH, first time `>=59.00`!)**, **`EE=12.95 ms`**, **`p95=15.75 ms`**, **`p99=16.09 ms`**, **`<=16.67=100.0%`**, **`sp=8/0`**, **`GS=8.93 ms`**, **`>=58=69.3%` (`+6.1%` vs 118)**, **`>=59=58.8%`**, **`GLW=77%` (`383 ms`)**.
  - **120s full (`n=244`):** **`FPS=58.35` (`+0.55` vs 118!)**, **`EE=13.15 ms`**, **`p95=16.31 ms`**, **`GS=9.09 ms` (LOW!)**, **`VU=9.72 ms` (LOW!)**, **`GLW=76%` (`380 ms`)**, **`GLSync=0` (`0.0 ms`)**; worst window **`40.68 → 44.51 FPS` (`+3.83 FPS`!)**.
  - **Cold-boot FMV verified:** `max GS=1.24 ms` (down from `1.69 ms`).

### GLWorker NEON/ARMv8.0-A Batch + `OMSetFBO(m_fbo)` Fix + PGO v12 (Iter 121)
- **Correctness Fix (`pcsx2/GS/Renderers/OpenGL/GSDeviceOGL.cpp`):** Restored `OMSetFBO(m_fbo)` inside `OMSetRenderTargets`'s fast path (prevents stale `m_fbo_write` binding after `ExecutePendingClear(..., use_write_fbo=true)`).
- **Bit-Perfect ARMv8.0-A / NEON (`GLStreamBuffer.h/.cpp`, `GSDevice.h`, `GSDeviceOGL.h/.cpp`, `common/StringUtil.h`):** Non-virtual `MapPow2Fast`/`MapPow2OffsetFast`/`UnmapFast` (base-promoted persistent fields, cached `m_ubo_align_mask`, templated `WriteToStreamBuffer<Index, T>`); 4-way NEON single-pass compare-and-copy for `PSConstantBuffer`/`VSConstantBuffer` + `u64` pair compare for `VSPushConstants`; `Emulate_DSA::BindUnitInternal` unit scan skipping redundant `glActiveTexture(GL_TEXTURE7)`/`glBindTexture`; inline NEON small vertex/index copies; `ps.key_lo`-first compare + compact parallel `s_prog_mru` + ARMv8 CRC32 `ProgramSelectorHash`; `GLWorkerLoop` `switch` dispatch + hoisted `m_flush_batch_draws`; inline NEON `StrideMemCpy` (`copy_size <= 256`).
- **Measured Result (Iter 121, PGO v12, 0 hash mismatches across 744 refs):** `120s [114w]` **`58.99 FPS`**, `EE=12.94 ms`, `<=16.67=100.0%`, `GLW=383.2 ms (76.6%)`; `120s [full n=235]` **`58.33 FPS`**, `min=44.43`, `GLW=386.5 ms (77.3%, 35.93 µs/cmd vs 36.25 µs/cmd = -0.9% per cmd)`. Cold-boot FMV `max GS=1.27 ms`; gameplay screenshot verified clean. Confirms C++ `GLWorker` glue is at diminishing returns and worst-pack `<55 FPS` dips (`GLW=95.9%` at `15k–17k` cmds/500 ms, `~1,094` DRW/frame) are dominated by GL call count inside the driver.

### Clean Iter 127 + 4 Bug Fixes + FBO Cache Pool + Unified 20 MB UBO Ring + Safe `GLW` Cuts + `PGO v17` (Iter 137 — CHECKPOINTED & INSTALLED)
- **Changes (on clean Iter 127, without Iter 132–136 regressions or Uber-Shader; Iter 128–136 backed up to `$SCR/iter136_working_tree.diff`):**
  - Fixed 4 verified bugs present in Iter 127: `aVU_IR.h:539` (`getFreeGPRCount`), `GSVector4i_arm64.h:1555` (`gather64_16` `<6>`), `aVU_Lower.inl:1304` (`mVU_MFIR` preserve `VI[_Is_]`), `GSTextureCache.cpp:8991` (`ComputeSurfaceOffset` `-`).
  - Added 16-entry LRU FBO Cache Pool (`m_fbo_pool[16]`), unified 20 MB `m_uniform_stream_buffer`, and safe `GLW` bind/state/CB cuts (`Armee2CanonicalizeNoColorPS` extended to `atst != NONE && tcc == 0 && !shuffle && !aem` & `DECAL` `iip=0`, `vs.tme/fst/iip` canonicalization, unused tex/pal/sampler bind skips, `colormask==0` blend skip, Z-only `cb21` skip).
- **Same-Session Isolated 120s Benchmarks (Mesa `26.2.4-1ubuntu1~26.04.1`, `xfce-wayland`/`egl_x`, identical `PCEE2.opt` & savestate):**
  - **Stock `PCEE2` (`e59d9898d`, GLES 3.1):** `2400f / 108.00s` = **`22.22 FPS`** (min `17.11`, max `30.71`).
  - **Iter 127 `PGO v13` (same-session retest):** `114w` `59.20 FPS | min 50.09 | EE 12.91 | p95/p99 16.05/16.29 | <=16.67 99.1%`; `full (233)` `58.55 FPS | min 43.60 | EE 13.28 | p95/p99 16.69/17.56 | <=16.67 94.8% | >=58 59.7%`.
  - **Iter 137 `PGO v17` *(installed, `5.0M`, `0` mismatches, `744` refs)*:** `114w` **`59.22 FPS`** `| min 49.38 | EE 12.90 | p95/p99 15.98/16.36 | <=16.67 99.1% | >=58 67.5%`; `full (234)` **`58.63 FPS | min 45.72 (+2.12!) | EE 13.23 | p95/p99 16.51/17.25 | <=16.67 96.2% (+1.4%) | >=58 62.0% (+2.3%)`**. (**`2.66×` faster than stock PCEE2!**)
- **ParaLLEl PS2 (`libretro/parallel-ps2` `a28c11ea`) GLES Note (`libretro/main.c:2504–2519`):**
  - Official nightly ARM64 binary refuses GLES on this RetroArch build (`[INFO] [HW] Requesting unknown context.`) and falls back to Vulkan `llvmpipe`. Exact source comment:
    > *"OpenGL ES: GSDeviceOGL needs 3.1 (GLSL ES 3.10 takes the layout bindings its shaders use) and checks what it was given when it comes up. The version reaches eglCreateContext as asked, and a driver hands back the newest version compatible with it, so 3.1 is asked for and not 3.2: 3.2 from a 3.1 driver is no context at all. Bare RETRO_HW_CONTEXT_OPENGLES3 is never asked for: it is 3.0 by definition, a frontend accepts it, and the device then refuses what it was given with no way back to the software renderer. A frontend that refuses the versioned request gets none instead."*

### 3-Core Comparison — Stock `PCEE2` vs Patched `parallel-ps2` (LRPS2 `a28c11ea`) vs `ARMEE2 Iter 137 PGO v17`
- Patched `$SCR/parallel-ps2/libretro/main.c` to fall back to `RETRO_HW_CONTEXT_OPENGLES3` (runs on **Mali-G52 MC2 Panfrost OpenGL ES 3.1**, `arm64 EE/IOP/VU1` JITs + `MTVU` + `Instant VU1`, `20M`).
- Added isolated cold-boot benchmark of stock `PCEE2` (`bench_coldboot_pcee2_stock_gl.log`, ran past `f9120`).
- **Comparable 120-frame / ~2s-bucket avg / min / max** (`PCEE2` native `120f` ticks; `parallel-ps2` pairs of `60f` ticks; `ARMEE2` `4 × 0.5s` `[STATS]` ticks):
  - **Heavy FMV/Intro (`f240–960`):** `PCEE2` **`39.03`** (37.12–42.03) | `parallel-ps2` **`33.18`** (31.47–35.23) | `ARMEE2 Iter 137` **`60.12`** (59.83–60.42).
  - **Full FMV + Transition (`f240–1320`):** `PCEE2` **`42.51`** (37.12–53.96) | `parallel-ps2` **`34.76`** (31.47–41.32) | `ARMEE2 Iter 137` **`60.18`** (59.83–60.56).
  - **Steady Menu (`f1440–4560`):** `PCEE2` **`57.75`** (57.01–58.00) | `parallel-ps2` **`45.38`** (43.91–46.37) | `ARMEE2 Iter 137` **`60.11`** (59.99–60.58).
  - **Extended Menu (`f1440–6120`):** `PCEE2` **`57.68`** (55.66–58.00) | `ARMEE2 Iter 137` **`60.12`** (59.99–60.58).
  - **Cold-boot 3D attract (`f6480–6916`):** `PCEE2` **`24.69`** (20.78–28.50; `f6480–9120`: `25.55`, 20.78–35.08) | `ARMEE2 Iter 137` **`52.52`** (45.00–60.97).
  - **Overall cold-boot (~117–119s incl. boot):** `PCEE2` **`54.02`** (`6,360f / 117.73s`) | `parallel-ps2` **`38.82`** (`4,620f / 119.03s`) | `ARMEE2 Iter 137` **`59.36`** (`~6,916f / 116.5s`).
  - **`LOAD_STATE` 3D racing demo:** `PCEE2` **`21.91`** (17.11–30.71, `f240–2760`) | `ARMEE2 Iter 137` **`58.63`** (2s: 51.65–62.37; 0.5s: 45.72–67.35; `114w`: `59.22`, 2s: 55.08–62.37).
- **`parallel-ps2` savestate incompatibility:** PCEE2/ARMEE2 uses RetroArch-compressed PCSX2 2.x ZIP savestates (`#RZIPv\x01#`, `g_SaveVersion = 0x9A590000`), while `parallel-ps2` uses a custom flat binary format (`SaveState_Init`/`FreezeBios`/`FreezeInternals`/`FreezeMem`). Not a quick patch.
- **`parallel-ps2` optimized `.opt` tests (150s isolated, 120f buckets):** enabling `ee_accurate_fpu=disabled`, `nointerlacing_hint=enabled`, `fastmem=enabled`, `mtvu=enabled`, `instant_vu1=enabled`, `blending_accuracy=Basic`, `fastboot=enabled`, and testing both `Accurate` (`33.26 / 34.97 / 45.48 FPS`) and `Disable Readbacks` (`32.99 / 34.75 / 45.34 FPS`) yielded `<+0.25 FPS` vs default (`33.18 / 34.76 / 45.38`). (`parallel-ps2` lacks `gl_thread`, `gles_fp16`, `thread_pinning`, `fast_texture_hash`, `skip_depth_readback`, `lagged_depth_readback`, `skip_duplicate_frames`; log reports `arm64 EE rec (C.7): native ALU+mem+branch+FPU-mov+MMI+muldiv JIT (block-linking)`.)
- **Strict `2 RB` Depth Readback Correction (`2026-12-30`):** RetroArch ignored `core_options_path` in `--appendconfig` when a per-core `.opt` exists (so earlier `acc_depth` test kept `skip=1/lagged=1`; same caveat applies to the `PCEE2` `unsynchronized` and `parallel-ps2` `opt` runs!). Re-tested with explicit `ARMEE2_SKIP_DEPTH_RB=0 ARMEE2_LAGGED_DEPTH_RB=0`:
  - **`ARMEE2 Iter 137` (strict `2 RB`):** **`38.21 FPS`** avg (`min 21.06 / max 47.35`, screenshot `39.39 FPS`), `ReadFIFO=228.7–255.6 ms/500ms (18–24 calls)`, `GLSync=95.1–140.8 ms/500ms`, `EE 12.04 / GS 11.92 / VU 9.36 ms`, `HC: 37 MB`.
  - **Stock `PCEE2` (strict `2 RB`):** `17.96 FPS` screenshot (`EE 21.77 / GS 48.79 / VU 18.78 ms`, `HC: 424 MB`, full demo avg `21.91 FPS`).
  - **Stock `PCEE2` (verified `unsynchronized`, `0 RB`, `PCEE2.opt` restored):** **`36.27 FPS`** avg (`27.97–53.69`, screenshot `45.65 FPS`, `EE 18.54 / GS 21.57 / VU 10.22 ms`, `HC: 62 MB`) — **missing leaderboard names/glyphs** (`99 / 45 / 29`).
  - **Takeaway:** Under strict `2 RB`, `ARMEE2 Iter 137` (`38.21 FPS`) is **`~1.74×–2.19×`** stock `PCEE2` `accurate` and even beats stock `PCEE2` `unsynchronized` (`36.27 FPS`) with clean visuals; `ARMEE2`'s default `skip_depth_readback=enabled` + `lagged_depth_readback=enabled` lifts `38.21 → 58.63–59.22 FPS` while keeping color readbacks accurate and HUD intact.


### Iter 138 — CRC32 Hash-Cancellation Fix + Full Diff Audit vs Upstream `e59d989` (`md5: 840ea34cac1c32e448a946755f79b93d`)
- **4-Lane Non-Cancelling CRC32 (`GSTextureCache.cpp`):** Fixed the linearity cancellation in `BlockHashCrc256`/`BlockHashCrcUpdateRegs` (kept `c0..c3` independent in `BlockHashState`, removed per-block `c0^c2`/`c1^c3` folds, added splitmix64 finalizer, fixed `bp+128` prefetch, defaulted `g_armee2_fast_hash=0`). Synthetic `clang++ -O2 -march=armv8-a+crc` test: **0 collisions** (`4096/4096` 1-bit flips, `64/64` zero tails, `55/55` tail flips, `Crc256(full) == UpdateRegs`).
- **Full Audit Fixes:** `GSTextureCache.cpp` (`ASYNC_RB` `drain_buf` order + `slot.key` eviction fix + conditional `pending[cur]`), `GSDeviceOGL.cpp` (`array_buffer=0` on ring init fail, `FlushPendingStreamBuffers()` in `RenderImGuiSnapshot`, GS-thread `InvalidateDSAsRT`), `tfx_fs.glsl` (`highp FxT`), `GSDevice.h` (`u8*` strict-aliasing), `GSVertexTraceFMM.cpp`/`GSState.cpp` (`s/q`), `GSClut.{h,cpp}` (`std::call_once`), `GSTextureOGL.cpp` (in-flight wait in dtor + removed racy mipmap flag), `RecStubs.cpp`/`aR5900LoadStore.cpp` (`x9` save + unconditional `And`), `aR5900.cpp` (`recHWAddr`, `recDelayOpCannotRedirectPc`, `s_blockLinks < 256`), `aR3000A.cpp` (RAM bounds, `SWL`/`SWR` `RWRET`, `iopWriteLink`, slow-path `iopGpr(rs)`, `stub.has_vaddr_imm`), `IopDma.cpp`, `IopHwWrite.cpp`, `SPU2/Mixer.cpp` (`seq_cst` + removed `ENDX` skip + kept `Volume.Update()`), `SPU2/Reverb.cpp` (removed `!FxEnable` skip), `Vif1_Dma.cpp`/`Vif.cpp` (lagged-depth gen counter + `vif1Reset()`), `Vif_Transfer.cpp`, `Sif0.cpp`/`Sif1.cpp` (8-QW cap + bounds), `CDVD.cpp` (disk-change invalidation), `IopBios.cpp` (`std::memcpy`). (`pcsx2_fast_fpu` kept configurable.)
- **Measured Results (isolated, clean `n=70` back-to-back, NO `ARMEE2_PROFILE=1`, `0 RB`):**
  - **Iter 137 (`PGO v17`, buggy CRC32, `FAST_HASH=1`):** **`59.46 FPS`** (49.24–67.14, `<55=3`) | `EE 12.80 | GS 9.18 | VU 9.52 | GLW 382.7 ms (34.30 µs/c)`.
  - **Iter 138 (fixed CRC32, `FAST_HASH=1`):** **`58.02 FPS`** (47.79–69.45, `<55=17`) | `EE 13.34 | GS 9.68 | VU 9.66 | GLW 389.9 ms (36.00 µs/c)`.
  - **Iter 138 (fixed CRC32, `FAST_HASH=0`):** **`57.99 FPS`** (51.10–69.13, `<55=18`) | `EE 13.24 | GS 10.44 | VU 9.47 | GLW 388.3 ms (35.74 µs/c)`.
  - **Strict `2 RB` (`ARMEE2_PROFILE=1`, `fh0_2rb`):** `HC` jumped to **`316.3–439.3 MB / 296–541`** (screenshot `169 MB / PL 300 MB / VRAM 473 MB`), `miss=194–319/s`, **`31.32 FPS`** race (`34.40 FPS` screenshot) — matching XXH3 (`417–453 MB`, `34.32 FPS`) & stock `PCEE2` (`424 MB`). `0 RB` stays at `21–68 MB` because skipped depth readbacks don't rewrite those texture pages each frame. Cold-boot FMV **`59.98 FPS` (`GS=0.84 ms`)**, all 3 screenshots clean.
  - **Note:** Incremental build on `armee2_v17.profdata` discarded PGO counts on `Mixer` (`1.56B`), `DoReverb` (`500M`), `HashTextureLevel` (`412.8M`), `recClear` (`225.7M`), `OMSetRenderTargets` (`23.7M`), `RenderHW` (`15.4M`). Checkpoint Iter 137 remains preserved at `$SCR/checkpoint_iter137_pgo_v17/`.

### Clean `PGO v18` Refresh (Iter 138 — `0` Hash Mismatches, Installed `md5: 83e4bbd495b853bc5249c815dac651bb`)
- Rebuilt `build-n2-pgo-gen` (`64M`), captured `35s` cold-boot + `240s` demo (`bench_novsync_nosave.cfg`, `6.9M` raw → `5.0M` `armee2_v18.profdata`: `24,372` funcs, `189,262` blocks, `26.59B` counts), rebuilt `build-n2-pgo-use` (`721/721` targets, **`0` hash mismatches**, `50M`).
- **Same-Session Isolated 120s Benchmarks (`bench_novsync_nosave.cfg`, `0 RB`):**
  - **Iter 137 `PGO v17` (retest):** `114w` **`59.25 FPS`** (`min 50.75`, `<55=8`, `EE 12.81`, `GS 9.04`, `VU 9.44`, `GLW 373.5 / 34.56 µs/c`, `>=58=74.6%`) | `full (233)` **`58.53 FPS`** (`min 43.68`, `<55=36`, `EE 13.14`, `GS 9.36`, `VU 9.80`, `GLW 376.1 / 34.72 µs/c`).
  - **Iter 138 `PGO v18` (`FAST_HASH=1`):** `114w` **`58.64 FPS`** (`min 46.41`, `<55=17`, `EE 13.16`, `GS 9.50`, `VU 9.56`, `GLW 380.5 / 35.73 µs/c`, `>=58=69.3%`) | `full (234)` **`57.83 FPS`** (`min 43.22`, `<55=59`, `EE 13.54`, `GS 9.87`, `VU 9.98`, `GLW 384.0 / 35.78 µs/c`).
  - **Iter 138 `PGO v18` (`FAST_HASH=0`):** `114w` **`58.15 FPS`** (`min 49.83`, `<55=26`, `EE 13.18`, `<=16.67=100.0%`, `GS 10.32`, `VU 9.49`, `GLW 380.8 / 36.04 µs/c`) | `full (233)` **`57.33 FPS`** (`min 43.13`, `<55=74`, `EE 13.61`, `GS 10.75`, `VU 9.93`, `GLW 385.9 / 36.17 µs/c`).
- **True Net Cost vs Iter 137 (`0`-mismatch PGO):** **`−0.61 FPS` (`114w`) / `−0.70 FPS` (`full`)** on `FAST_HASH=1`, and **`−1.10 / −1.20 FPS`** on full-block `FAST_HASH=0`. Checkpoint Iter 137 remains preserved at `$SCR/checkpoint_iter137_pgo_v17/`.

### Iter 138b — `pcsx2/IPU/` Fixes + Local NEON/SIMD Differential Fuzz-Tests (`md5: f2a206adb41c56d78d50db25711e312d`)
- **`pcsx2/IPU/IPU_MultiISA.cpp`:** restored `ready_to_decode` `IPU_INT_PROCESS(64)` yield in `mpeg2_slice()` case 3; added `MainRam` `u64` bounds check to `ipuCSC` `ipu1ch` direct-DMA fast-path (and `u64` widening on `ipu0ch`); added `dmacRegs.ctrl.DMAE` check to all 3 direct-DMA fast-paths.
- **Local Differential Fuzz-Tests (`clang++ -O2 -march=armv8-a+crc`):** `0` mismatches across `IDCT_Block` (`200k`), `Vif xUPK_V4_5` (`65,536`), `GS ReadImageX` 24-bit (`2k` rects), `SPU2::GetVoiceValues` (`100k`), and `aR5900MMI` (`PMFHL.SLW`, `PHMADH`/`PHMSBH`, `PMULTW`/`PMULTUW`, `PROT3W`, `PEXT5`/`PPAC5`). `yuv2rgb` (`65,536` `s16`) differs only at `x=32767` (NEON clamps to `255` instead of upstream's `0` wrap).
- **Sanity Check:** rebuilt & installed (`f2a206adb41c56d78d50db25711e312d`), cold-boot FMV+menu ran cleanly at **`59.80 FPS`** (`EE=8.85 ms`, `GS=1.27 ms`, `n=99`).

### Iter 139 — 31 Diff Bug Fixes + Cortex-A73 Batch + Clean `PGO v19` (`md5: 72f40b0bb32b3061921fce98171803ce`)
- **31 confirmed diff bugs fixed** across `aR5900.cpp`, `Vif_Transfer.cpp`, `R5900.cpp`, `R3000A.cpp`, `Counters.cpp`, `aR3000A.cpp`, `SPU2/{spu2sys,ReadInput,Mixer,spu2}.cpp`, `IPU/IPU_MultiISA.cpp`, `Sif0.cpp`, `Sif1.cpp`, `IopCounters.cpp`, `IopHwWrite.cpp`, `IopBios.{h,cpp}`, `GSDeviceOGL.{h,cpp}`, `GSLibretro.h`. Intentional options kept enabled by default / user-toggleable.
- **Cortex-A73 optimization batch** applied across `VMManager.cpp`, `Memory.cpp`, `vtlb.cpp`, `MTGS.cpp`, `MTVU.cpp`, `Gif_Unit.h`, `common/{StringUtil,WrappedMemCopy}.h`, `GS/{GS,GSClut,GSLocalMemoryMultiISA,GSVector4i_arm64}.*`, `GS/Renderers/{Common/GSDevice,HW/GSRendererHW,HW/GSTextureCache,OpenGL/GSDeviceOGL,OpenGL/GLStreamBuffer,OpenGL/GSTextureOGL}.*`, `arm64/{aR5900*,aR3000A,aVU*,AsmHelpers,RecStubs}.*`, `SPU2/{defs,Mixer}.*`, `IopCounters.cpp`, `IopMem.cpp`, `IPU/{IPU,yuv2rgb}.cpp`.
- **Flicker fix:** `ExecutePendingClear` now always clears on `m_fbo_write` and restores `m_current_rt_fbo` (never mutates `m_fbo` while `GLState::current_*` points at a pooled FBO); reverted `s_gl_present_fbos` in `Libretro.cpp`.
- **Clean `PGO v19`:** `5.0M` `armee2_v19.profdata` (`24,380` funcs, `189,564` blocks, `27.58B` counts), `724/724` targets, **`0` hash mismatches**.
- **Isolated 120s Benchmark (`0 RB`):** `full (n=261)` **`56.27 FPS`** (`114w_tail`: `56.35`, `114w_mid`: `57.30`) — **real thread-time wins** vs Iter 138 `PGO v18 fh1`: `EE 13.59 → 13.36 ms` (`<=16.67%` `94.0→97.7%`, `114w_mid` `100.0%`), `GS 9.93 → 9.62 ms`, `VU 10.01 → 9.51 ms`, `GLW busy 383.6 → 368.0 ms`. FPS dipped (`-1.40`) due to 2 identifiable regressions: (1) `SPU2Worker` sharing A73 core `2` with `GS`+`RA` (`RAPres 32.1→41.5 ms`, `RAWait 241.9→271.4 ms`, `GLW sl 177.8→241.7`); (2) per-draw `FlushPending()` in `DrawPrimitive`/`DrawIndexedPrimitive` (`GLW µs/c 35.77→36.51`).
- **Backups:** Iter 138b preserved at `$SCR/checkpoint_iter138b_pgo_v18/armee2_libretro.so`, Iter 137 at `$SCR/checkpoint_iter137_pgo_v17/armee2_libretro.so`.

### Iter 139b — Dynamic big.LITTLE `VMManager` Restored + `pcsx2_gl_batch_flush` Toggle (`md5: d209016e71dceb136ef1b0730d326346`)
- **`pcsx2/VMManager.cpp`:** Restored dynamic big.LITTLE affinity (`SPU2Worker` back on `cpus[count >= 6 ? (count - 2) : (count - 1)].id`).
- **`pcsx2_gl_batch_flush`:** Added user-toggleable performance option (`enabled` default / `ARMEE2_GL_BATCH_FLUSH=0|1`) in `libretro_core_options.h`, `Libretro.cpp`, and `GSDeviceOGL.cpp` gating strict per-draw `glFlushMappedBufferRange`.
- **Benchmarks (`0 RB`):** `139b` cut `GLW` sleeps `239.7→163.9` (`-32%`), `RAWait 274.2→245.9 ms`, lifted `114w_tail` `56.35→57.00 FPS` (`>=58/59=61.4/50.9%`), `full` `56.51 FPS` (`GLW 36.52µs/c`, `RAPres 63.2 ms`). Same-session `138b` 45s control ran `59.14 FPS` (`GLW 35.15µs/c`, `RAPres 37.8 ms`), confirming the remaining `RAPres` + `1.37µs/c` gap is inside Iter 139's other changes (suspects: `drain=128u`, `ExecutePendingClear` `OMSetFBO`, `UNIFORM_BUFFER_SIZE=16MB`, `LDNP`/`STNP`/`MADV_HUGEPAGE`).

### Iter 139c — 8-Way Bisect & Final Build (`md5: e745e1032df9643775dbda6d67c01a30`)
- **8-way bisect winners:** Reverted `MTVU.cpp` `STNP` (`stnp0`: `58.66/57.91 FPS`, #1) and Iter 139's extra `MADV_HUGEPAGE` calls (`hp0`: `58.65/57.86 FPS`, #2; kept original `s_code_memory` THP). Kept `GLWorkerLoop` drain cap `128u`, `ExecutePendingClear` `OMSetFBO(m_current_rt_fbo)`, `UNIFORM_BUFFER_SIZE=16MB`, `LDNP` in `BlockHashCrc256`, and permanent `pcsx2_gl_batch_flush` toggle. Removed all temp bisect env vars and unused `draw_buffers` warning.
- **120s Final Benchmark (`bench_120s_iter139c.log`, `0 RB`):** `full (205)` **`57.21 FPS`** (`+0.94` vs 139, `min 29.51`, `<55=60`), `race (174)` **`56.72 FPS`** (`+1.37` vs 139), `tail (114)` **`56.93 FPS`** (`<55=41`, `<=16.67=94.7%`). Beats Iter 138 `PGO v18` on every CPU/thread metric (`full` `EE 13.53 vs 13.59`, `GS 9.84 vs 9.93`, `VU 9.73 vs 10.01`, `GLW 374.4 vs 384.0 ms`, `35.85 vs 35.85 µs/c`, `RW 236.1 vs 243.4 ms`; `tail` `EE 13.67 vs 13.81`, `GS 9.93 vs 10.23`, `VU 9.87 vs 10.33`, `GLW 370.3 vs 383.7 ms`). Only `RP` (`56.4–63.5` vs `32.1–34.8 ms`) trails slightly.

---

## `v0.8.0` Final Release Summary (`Iter 138–140`, `PGO v20`, `md5: 755bceafea5197279399cca74e1f76c4`)

- **31 Confirmed Diff Bug Fixes:** Audited all changes vs upstream `e59d989` across EE/VU/VIF/GIF/MTVU, IOP/SPU2/IPU/DMA/Peripherals, and GS/OpenGL/GLWorker/Shaders/Common; fixed all 31 unintentional regressions while keeping intentional performance toggles enabled by default and user-toggleable.
- **Non-Cancelling 4-Lane Hardware CRC32:** Fixed CRC linearity cancellation in `BlockHashCrc256`/`BlockHashCrcUpdateRegs` (`0` synthetic collision failures).
- **Dynamic big.LITTLE Affinity Restored (`VMManager.cpp`):** Reads Linux sysfs topology to pin threads cleanly across any ARM64 core count (`EE=5 MTVU=4 GLW=3 GS/RA=2 SPU2=1 CDVD=0` on Odroid-N2).
- **New Core Option Toggle — `pcsx2_gl_batch_flush`:** Added "Batched GL Buffer Flush" (`enabled` default / `disabled` strict GL 4.4 / ES 3.1 explicit flush).
- **8-Way Series Bisect Cleanup (`Iter 139c`):** Reverted regressing `MTVU.cpp` `STNP` stores and extra `MADV_HUGEPAGE` calls; kept `GLWorkerLoop` drain cap `128u`, `ExecutePendingClear` `OMSetFBO(m_current_rt_fbo)`, `UNIFORM_BUFFER_SIZE=16MB`, and `LDNP` in `BlockHashCrc256`.
- **Final `PGO v20` (`35s` cold-boot + `360s` demo → `5.0M` `armee2_v20.profdata`, `33.68B` counts, `0` hash mismatches across `724/725` targets):**
  - `full (n=247)`: **`57.49 FPS`** (`min 43.13 / max 66.21`, 2s-bucket `47.36–62.09`) | `EE 13.41 ms` (`<=16.67=96.0%`) | `GS 9.67 ms` | `VU 9.63 ms` | `GLW 370.6 ms (35.89 µs/c)` | `GLS 0.0 ms`
  - `tail (n=114)`: **`57.38 FPS`** (`min 43.13 / max 66.21`, 2s-bucket `47.24–62.36`) | `EE 13.41 ms` | `GS 9.76 ms` | `VU 9.66 ms`
  - `race (n=204)`: **`56.88 FPS`** (`min 43.13 / max 66.21`) | `EE 14.14 ms` | `GS 10.54 ms` | `VU 10.47 ms`
- **Code Delta vs. `e59d989` (pre-README rewrite):** `149 files changed, +15,097 / -3,125` lines overall (`110 core/shader/libretro files, +19,834 / -2,842` lines).
