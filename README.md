# ARMEE2

**An experimental, ARM64-focused PS2 emulator core for RetroArch, built on PCSX2.**

ARMEE2 is a [libretro](https://www.libretro.com/) core that runs the current [PCSX2](https://github.com/PCSX2/pcsx2) emulation code on ARM64 single-board computers and handhelds. Its goal is to make PS2 games playable on mid-range ARM hardware such as the Odroid N2 (Amlogic S922X, Mali-G52). It does this with a heavily reworked ARM64 JIT, a threading model built for big.LITTLE CPUs, and an OpenGL ES renderer path that offloads GL calls to a worker thread.

> **Experimental.** Expect rough edges. Behaviour and stability vary by game, driver and CPU. Bug reports and test results are welcome.

> ## 📄 Read [ARMEE2_CHANGES.md](ARMEE2_CHANGES.md) first
> It has the **full list of changes against upstream**, the complete benchmark methodology and numbers, build instructions, and credits. This README is only the short version.

## Results

Tested on an Odroid N2 (4× Cortex-A73 + 2× Cortex-A53, Mali-G52 MC2, Panfrost/Mesa, OpenGL ES) with a 3D race-demo savestate of *NASCAR Thunder 2004 (USA)*. The baseline is a fresh build of unmodified upstream `e59d989` on the same savestate.

| | Upstream base | ARMEE2 generic ARM64 | ARMEE2 Odroid N2 build |
|---|---:|---:|---:|
| 3D gameplay FPS | 7–9 | ~51 | **~57** |
| EE (CPU) thread | 37–43 ms | 16.4 ms | **14.6 ms** |
| GS thread | 88–116 ms | 12.4 ms | **8.7 ms** |
| VU thread | 27–35 ms | 10.2 ms | **9.7 ms** |
| Intro FMV | ~18 FPS | – | **full 30 FPS** |
| Menus / loading | sub-realtime | 60 FPS | 60 FPS |

That is **up to ~6–8× the frame rate** in this test. Your results will differ with the game, settings and hardware. **Full methodology, per-change breakdown and caveats: [ARMEE2_CHANGES.md](ARMEE2_CHANGES.md).**

## What's different from upstream

- **ARM64 EE recompiler.** Per-block GPR and FPR caching, constant folding, direct block-to-block chaining, an L1 jump cache, and native NEON/ARM64 code for many R5900 and COP0 instructions.
- **ARM64 IOP recompiler.** Pinned base registers and a per-block GPR cache.
- **NEON everywhere it counts.** VU, GS vertex handling and local-memory reads, and IPU/FMV (IDCT and YUV→RGB).
- **Threading for big.LITTLE.** Separate pinned threads for EE, MTVU, GL, GS and SPU2, with an optional topology-aware pinning option.
- **GLWorker.** All OpenGL/Mesa calls move off the GS thread through a lock-free command ring. Sync stalls are trimmed, which reduces frame-time spikes.
- **SPU2Worker.** Audio mixing runs on its own thread, pinned to a LITTLE core.
- **Hash-cache tuning.** Faster texture hashing, a bounded cache (512 MB hard limit) and cheaper ageing, which means fewer hitches.
- **Portable or board-tuned builds.** The default build is generic `armv8-a`. Pass an optional CPU target and PGO to squeeze out more.

**👉 See [ARMEE2_CHANGES.md](ARMEE2_CHANGES.md) for the complete, file-by-file list of changes.**

## Getting a build

**Prebuilt:** see the [Releases page](https://github.com/tehvillagidiot/ARMEE2-libretro/releases) (v0.7.4: generic ARM64 and Odroid N2 / Cortex-A73 PGO).

The A73 build is also in the repo: [`releases/armee2_libretro-odroid-n2-cortex-a73-pgo.so.gz`](releases/armee2_libretro-odroid-n2-cortex-a73-pgo.so.gz)

```sh
gunzip -k armee2_libretro-odroid-n2-cortex-a73-pgo.so.gz
cp armee2_libretro-odroid-n2-cortex-a73-pgo.so ~/.config/retroarch/cores/armee2_libretro.so
```

This binary uses Cortex-A73 scheduling and inline atomics, so it targets A73-class CPUs (for example the S922X). On other ARM64 chips, build the generic version.

You also need:
- A PS2 BIOS in RetroArch's `system/pcsx2/bios/`.
- `bin/resources` from this repo, or the matching PCSX2 resources, in `system/pcsx2/resources/`.

### Build from source

Requires Clang, lld, CMake, Ninja and the usual PCSX2 dependencies.

```sh
# Portable ARM64 (-march=armv8-a -moutline-atomics)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld -DCMAKE_SHARED_LINKER_FLAGS=-fuse-ld=lld \
  -DENABLE_LIBRETRO=ON -DENABLE_QT_UI=OFF -DUSE_OPENGL=ON -DUSE_VULKAN=ON -DENABLE_TESTS=OFF
cmake --build build -j$(nproc)

# Board-tuned: add  -DARMEE2_ARM64_CPU=cortex-a73
# Optional PGO: add -fprofile-use=/path/to/armee2.profdata to the C/C++/linker flags
```

## Recommended settings (Odroid N2 class hardware)

| Option | Value |
|---|---|
| Renderer | OpenGL |
| Upscale multiplier | 1× (native) |
| MTVU | enabled |
| GL Thread (GLWorker) | enabled |
| Thread Pinning | enabled |
| Fast Texture Hash | 1 |
| Skip Depth Readback / Skip Duplicate Frames | enabled |
| Frame Limiter | frontend |
| EE Cycle Rate / Skip | 0 (off). Both are speed hacks and gained little in testing. |

All of the performance options are in RetroArch's Core Options menu, with defaults chosen for the best results on the test hardware. The ARM64-specific ones, such as thread pinning, GL thread and fast texture hash, are included. A few environment variables (`ARMEE2_HC_MB`, `ARMEE2_HC_SIZE`, `ARMEE2_HC_AGE`, `ARMEE2_FAST_HASH`, `ARMEE2_STATS`) are available for tuning and profiling.

## Features inherited from the libretro port

Everything the upstream libretro port provides still works. That includes:

- OpenGL and Vulkan renderers, plus a software renderer. paraLLEl-GS is carried over from the upstream port but isn't tuned or tested here.
- Savestates, memory cards, RetroAchievements, widescreen and no-interlacing patches, cheats and fast-forward.
- DualShock 2 input with rumble, multitap, GunCon 2 lightgun and USB mouse.
- Start Core without content, which boots the BIOS menu.

Some of these (Vulkan, lightgun, multitap and so on) have **not been tested on ARM64 by this project**. Treat them as inherited and unverified.

## Known limitations

- Tuned and benchmarked on one board and mainly one game. Other titles may expose JIT bugs or need different settings.
- The prebuilt binary is A73-specific. The `.github/workflows` CI files are not included in this repo.
- Not affiliated with or endorsed by the PCSX2 team.

## Credits & license

ARMEE2 stands on a lot of other people's work:

- **[PCSX2](https://github.com/PCSX2/pcsx2)**: the emulator itself. All emulation code is the work of the [PCSX2 team and contributors](https://github.com/PCSX2/pcsx2/graphs/contributors).
- **[WizzardSK/pcee2-libretro](https://github.com/WizzardSK/pcee2-libretro)**: the libretro frontend and the initial ARM64 port that ARMEE2 forks (base commit `e59d989`).
- **[libretro / RetroArch](https://www.libretro.com/)**: the frontend API and ecosystem.
- **[LRPS2](https://github.com/libretro/ps2)** and **[PCSX2x6](https://github.com/PS2Homebrew-arcade/pcsx2x6)**: paraLLEl-GS and Namco System 246/256 support, carried over via the upstream port.

Licensed **GPL-3.0+**, the same as PCSX2. See [COPYING.GPLv3](COPYING.GPLv3).
