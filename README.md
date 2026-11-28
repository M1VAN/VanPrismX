# VanPrismX

[![License: MPL-2.0](https://img.shields.io/badge/License-MPL%202.0-brightgreen.svg)](https://opensource.org/licenses/MPL-2.0)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3-red.svg)](https://www.vulkan.org/)
[![C++23](https://img.shields.io/badge/C%2B%2B-23-blue.svg)](https://isocpp.org/)
[![Shaders: Slang](https://img.shields.io/badge/Shaders-Slang-orange.svg)](https://shader-slang.com/)
[![CI](https://github.com/M1VAN/VanPrismX/actions/workflows/ci.yml/badge.svg)](https://github.com/M1VAN/VanPrismX/actions/workflows/ci.yml)

**VanPrismX** is a real-time graphics engine built from the ground up on **Vulkan 1.3** and **C++23**, targeting modern GPU-driven rendering on **NVIDIA RTX 20-series and newer** hardware.

---

## Implemented Architecture

* **Mesh-Shader-Only Geometry**: Driven exclusively via `VK_EXT_mesh_shader` (Task + Mesh + Fragment shaders) — zero legacy vertex/index buffers.
* **Visibility Buffer Pipeline**: Visibility pass, compute resolve pass (`visbuffer_resolve.comp.slang`), blit pass, and Dear ImGui debug UI pass.
* **GPU-Driven Meshlet Culling**: Per-meshlet culling (`meshlet_culler` + `meshlet.task.slang`) with `meshoptimizer` cluster generation.
* **Vulkan 1.3 Core**: Dynamic Rendering (`vkCmdBeginRendering`), Synchronization2 (`vkCmdPipelineBarrier2`), Timeline Semaphores, Push Descriptors (`VK_KHR_push_descriptor`), and Buffer Device Address.
* **Raw C API Dispatch**: Direct driver dispatch via `volk` (`VK_NO_PROTOTYPES`) and GPU memory management via VMA.
* **Automated Smoke & SyncVal Testing**: CLI smoke-test mode (`--smoke-frames`, `--require-validation`, `--sync-val`) verified in CI on Linux (Clang/GCC) and Windows (MSVC) using Mesa Lavapipe.

---

## Tech Stack

* **Language**: C++23 (`std::expected`, designated initializers, `std::span`, `-fno-exceptions`, `-fno-rtti`)
* **Graphics API**: Vulkan 1.3 (raw C API via `volk`)
* **Build System**: CMake (≥ 3.25) + Ninja + FetchContent
* **GPU Memory**: Vulkan Memory Allocator (VMA)
* **Shaders**: Slang → SPIR-V
* **Geometry & Assets**: `fastgltf` (glTF 2.0), `meshoptimizer`, `KTX-Software` (KTX2)
* **Windowing & Math**: GLFW, GLM
* **UI & Profiling**: Dear ImGui (docking), Tracy Profiler

---

## Building & Running

### Prerequisites
* **CMake** ≥ 3.25 and **Ninja**
* **C++23 compiler**: Clang, GCC, or MSVC (x64)
* **Vulkan SDK** (1.3+ with `slangc` and `spirv-val`)
* **Linux only**: X11/Wayland dev headers (`libx11-dev`, `libxrandr-dev`, `libxinerama-dev`, `libxcursor-dev`, `libxi-dev`, `libwayland-dev`, `libxkbcommon-dev`, `wayland-protocols`, `pkg-config`)

### Configure & Build
All third-party dependencies are fetched automatically via CMake `FetchContent`:

```bash
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build
```

To treat compiler warnings as errors (as in CI):
```bash
cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVPX_WARNINGS_AS_ERRORS=ON
cmake --build build
```

### Smoke Test (Validation + SyncVal)
Run 3 frames with strict Vulkan validation and synchronization validation enabled:
```bash
./build/VanPrismX --smoke-frames 3 --require-validation --sync-val
```

---

## Roadmap

* [x] **Phase 1 — Foundation**: Vulkan 1.3 core, `volk`, VMA, GLFW abstraction, Timeline Semaphores, Slang pipeline, Mesh Shaders, Tracy, ImGui.
* [ ] **Phase 2 — Core Rendering**: glTF 2.0 & meshlet culling, Visibility Buffer + Compute Resolve, Hi-Z occlusion culling, physically-based materials.
* [ ] **Phase 3 — Hybrid Path Tracing**: ReSTIR DI, 1-bounce `VK_KHR_ray_query` RTGI, Spatial Hash Grid, spatiotemporal denoiser.
* [ ] **Phase 4 — Production**: Virtual geometry streaming, OpenUSD, MaterialX, upscaling/reconstruction.

---

## License

This project is licensed under the **Mozilla Public License 2.0** — see [LICENSE](LICENSE) for details.
