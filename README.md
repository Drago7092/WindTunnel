# Vulkan 2D Aerodynamics Wind Tunnel

Real-time 2D GPU aerodynamics wind tunnel simulator written in **C++20** and **Vulkan** (compute + graphics), featuring a **D2Q9 Multiple-Relaxation-Time (MRT) Lattice Boltzmann Method** solver with **second-order Bouzidi curved boundaries**, GPU **Momentum Exchange Method (MEM)** aerodynamic force reduction, analytical **NACA 4-digit & 5-digit** airfoil generation, interactive brush/eraser SDF editing, and live **Dear ImGui + ImPlot** telemetry.

![Vulkan 2D Aerodynamics Wind Tunnel](docs/screenshot.jpg)

## Features

- **Physics Solver (`shaders/lbm_*.comp`)**
  - **D2Q9 MRT LBM**: Gram-Schmidt orthogonalized moment-space transformation ($M$ and $M^{-1}$), tunable bulk/ghost relaxation rates for high-$Re$ stability, and shear viscosity $\nu = c_s^2 (\frac{1}{s_\nu} - \frac{1}{2})$ linked to Reynolds number.
  - **Second-Order Bouzidi Curved Boundaries**: Sub-grid wall distance fractions $q \in [0, 1)$ per lattice link $i$ for smooth curved solid interfaces without stair-stepping artifacts.
  - **Tunnel Boundaries**: Zou-He velocity inlet (left), convective outflow (right), and free-slip specular reflection walls (top/bottom).
  - **GPU Aerodynamic Forces**: Two-stage shared-memory parallel reduction of instantaneous $F_x$ and $F_y$ via the Momentum Exchange Method (MEM).
- **Interactive Geometry & Airfoils (`src/geometry/`)**
  - **NACA 4-Digit & 5-Digit Generator**: Supports designations such as `0012`, `2412`, `23015`, `23112` with closed trailing edge, cosine leading-edge clustering, adjustable chord length, and Angle of Attack ($\alpha$).
  - **Freehand Brush & Eraser**: Continuous swept-capsule CSG SDF painting/erasing directly in the simulation viewport with automatic sub-grid $q$ updates and safe fluid-cell equilibrium refill.
- **Vulkan Rendering & Telemetry UI (`src/render/`, `src/ui/`)**
  - Real-time visualization modes: **Velocity Magnitude** ($|\mathbf{u}|$), **Vorticity** ($\nabla \times \mathbf{u}$), **Pressure / Density Fluctuation** ($\delta\rho$), and **Passive Scalar Smoke Tracers**.
  - Live numerical readouts and scrolling **ImPlot** time-series charts for $C_L$, $C_D$, and $L/D$.
  - Selectable lattice presets: `512×256`, `1024×512` (default), `1536×768`, `1920×1080`.

## Prerequisites

- **C++20 compiler** (MSVC 2022, Clang 15+, or GCC 12+)
- **CMake 3.24+**
- **Vulkan SDK 1.3+** (providing Vulkan headers, loader, and `glslc`)
- Internet access on initial CMake configure (for `FetchContent`: GLFW 3.4, GLM 1.0.1, Dear ImGui v1.90.9, ImPlot v0.16)

## Build & Run

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Run tests:

```bash
ctest --test-dir build --output-on-failure -C Release
```

Run the simulator:

```bash
# Windows (MSVC multi-config)
.\build\Release\WindTunnel.exe

# Single-config generators (Ninja / Make)
./build/WindTunnel
```

## Architecture

- `src/vulkan/` — Vulkan instance/device/buffer/image RAII context and swapchain management
- `src/sim/` — D2Q9 MRT compute pipelines, ping-pong SSBOs, smoke advection, and MEM force reduction
- `src/geometry/` — NACA 4/5-digit airfoil generator and CPU CSG SDF + sub-grid link-distance $q$ engine
- `src/render/` — Full-screen Vulkan visualization pipeline and colormaps
- `src/ui/` — Dear ImGui & ImPlot controls and live aerodynamic telemetry
- `shaders/` — GLSL 450 compute and graphics shaders compiled to SPIR-V via `glslc`

## Disclosure

This project was created with the assistance of AI.
