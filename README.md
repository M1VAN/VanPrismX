# VanPrismX

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.3-red.svg)](https://www.vulkan.org/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](https://isocpp.org/)
[![Language: Slang](https://img.shields.io/badge/Shaders-Slang-orange.svg)](https://shader-slang.com/)

**VanPrismX** is a modern, real-time open-source graphics engine built from the ground up on **Vulkan 1.3** and **C++20**. Designed around a modern GPU-Driven rendering paradigm, it targets high-performance, production-quality graphics on modern hardware (NVIDIA RTX 20-series and newer).

---

## 🚀 Key Features & Architecture Highlights

* **GPU-Driven Pipeline**: Compute-driven frustum & Hi-Z occlusion culling, meshlet LOD selection, and indirect draw submission (`vkCmdDrawIndexedIndirectCount` / `vkCmdDrawMeshTasksIndirectCountEXT`). Sub-1ms CPU draw submission time.
* **Bindless Resource Model**: Global descriptor arrays backed by Vulkan Descriptor Buffers (`VK_EXT_descriptor_buffer`) and Buffer Device Address (`VK_KHR_buffer_device_address`).
* **Vulkan 1.3 Core**: Dynamic Rendering (`vkCmdBeginRendering`), Synchronization2 (`vkCmdPipelineBarrier2`), and Timeline Semaphores.
* **Data-Oriented Design (DOD)**: Cache-friendly memory layouts (SoA) and flat array iterations across all rendering paths.
* **Modern Shader Stack**: Written entirely in [Slang](https://shader-slang.com/), offering generics, interfaces, and cross-compilation to SPIR-V.
* **Fine-Grained Geometry**: Mesh shader pipeline (`VK_EXT_mesh_shader`) with cluster-based meshlet rendering.

---

## 🛠️ Tech Stack

* **Language**: C++20 (select C++23 features like `std::expected` and `std::mdspan`)
* **Graphics API**: Vulkan 1.3 (Raw C API)
* **Build System**: CMake (≥ 3.25)
* **Memory Management**: Vulkan Memory Allocator (VMA)
* **Shaders**: Slang
* **Windowing & Input**: GLFW
* **Math**: GLM
* **Profiling**: Tracy Profiler

---

## 🗺️ Roadmap

- [x] **Phase 1 — Foundation**: Vulkan 1.3 core initialization, VMA, GLFW windowing, Slang build pipeline, Tracy profiling.
- [ ] **Phase 2 — Core Rendering**: glTF 2.0 asset loader, OpenPBR material model, Forward+/Deferred pipeline, Cascaded Shadow Maps.
- [ ] **Phase 3 — Advanced Techniques**: Temporal Anti-Aliasing (TAA), Ray-Traced Global Illumination (RTGI/DDGI), Mesh shaders, Volumetric lighting.
- [ ] **Phase 4 — Production Features**: Virtual Geometry (Nanite-style meshlet LOD), OpenUSD, MaterialX graphs, HDRI environment lighting.

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
