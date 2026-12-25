# <img src="docs/WindTunnel%20Icon.png" alt="WindTunnel Icon" width="48" align="absmiddle" /> Vulkan 2D Aerodynamics Wind Tunnel

Real-time 2D GPU aerodynamics wind tunnel simulator written in **C++20** and **Vulkan** (compute + graphics), featuring a **single-buffer AA-pattern D2Q9 Cumulant LBM** solver with **second-order Bouzidi curved boundaries**, GPU **Wen (2014) Momentum Exchange Method (MEM)** aerodynamic force reduction, analytical **NACA 4/5-digit** & **Selig/Lednicer `.dat`** airfoil import, GPU compute SDF & brush/eraser editing, **LIC Streamlines**, and live **Dear ImGui + ImPlot** telemetry (including chordwise $C_{p(x/c)}$).

![Vulkan 2D Aerodynamics Wind Tunnel](docs/velocity.png)

## Features

- **Physics Solver (`shaders/lbm_*.comp`)**
  - **AA-Pattern D2Q9 Cumulant LBM + Turbulence Models**: Single-buffer (`36 B/cell`) AA-pattern collide-stream kernel (`lbm_step_aa.comp`), Central-Moment Cumulant collision (Geier et al., 2015), incompressible Mach enforcement ($\text{Ma}_{\text{lb}} \le 0.1$), and selectable Interactive turbulence closures (**Laminar**, **WALE LES** $C_w = 0.325$, or **WALE + Wall Function** for high-Re up to $10^6$).
  - **Second-Order Bouzidi Curved Boundaries**: Sub-grid wall distance fractions $q \in [0, 1)$ per lattice link $i$ for smooth curved solid interfaces without stair-stepping artifacts.
  - **Tunnel Boundaries**: Regularized Zou-He velocity inlet (left), pressure-anchored Lou et al. (2013) convective outflow (right), and free-slip specular reflection walls (top/bottom), plus an explicit **Validation Mode** toggle (disabling turbulence models, boundary sponges, and EMA smoothing for canonical laminar runs).
  - **GPU Aerodynamic Forces & Surface $C_p(x/c)$**: Two-stage shared-memory parallel reduction of instantaneous $F_x$, $F_y$, pitching moment $M_z$, total fluid mass, and chordwise upper/lower $C_p(x/c)$ profile.
- **Interactive Geometry & Airfoils (`src/geometry/`, `shaders/lbm_sdf.comp`)**
  - **NACA 4-Digit & 5-Digit Generator + Selig/Lednicer `.dat` Import**: Supports NACA codes (`0012`, `2412`, `23015`, `23112`) with closed trailing edge (`-0.1036`), plus importing standard `.dat` airfoil files via path input or **drag-and-drop** onto the window.
  - **Async GPU Freehand Brush, Eraser & Flow Probe**: Continuous swept-capsule SDF painting/erasing queued directly on GPU (`lbm_sdf.comp`) with zero CPU `waitIdle()` stalls, automatic sub-grid $q$ updates, equilibrium refill, and an interactive point velocity/pressure probe.
- **Vulkan Rendering & Telemetry UI (`src/render/`, `src/ui/`)**
  - Real-time visualization modes: **Velocity Magnitude** ($|\mathbf{u}|$), **Vorticity** ($\nabla \times \mathbf{u}$), **Pressure** ($C_p$ / $\delta\rho$), **Passive Scalar Smoke Tracers**, and **Advected LIC Streamlines** (standalone or overlaid) using perceptually uniform colormaps (**Viridis**, **Inferno**, **Batlow** for sequential fields; zero-centered **RdBu** and **Vik** for signed fields).
  - Live numerical readouts and scrolling **ImPlot** charts for $C_L$, $C_D$, $C_M$, $L/D$, Strouhal $St$, blockage ratio, chordwise $C_p(x/c)$ (with toggleable aerodynamic $-C_p$ axis), $\text{Re}$, $\text{Ma}$, GPU `ms/substep`, `MLUPS`, `FPS`, and mass-conservation drift.
  - Selectable lattice presets: `512×256`, `1024×512` (default), `1536×768`, `1920×1080`.

## Download & Run (No Compiling Required)

Prebuilt standalone binaries are published on the [**GitHub Releases**](https://github.com/Drago7092/WindTunnel/releases/latest) page:

- **Windows x64:** Download **`WindTunnel-v1.0.1-win64.exe`** and double-click it — **single standalone executable**, no extraction or `shaders/` folder needed.
- **Linux x64:** Download **`WindTunnel-v1.0.1-linux-x64.tar.gz`**, extract, and run `./WindTunnel`.

> **Requirements:** Only a **Vulkan 1.3+ capable GPU and up-to-date graphics driver** (NVIDIA, AMD, or Intel). You do **not** need CMake, a C++ compiler, the Vulkan SDK, or the MSVC C++ Redistributable.
>
> **Tips:** On Windows, because the executable is unsigned, SmartScreen may show an *"Unknown publisher"* prompt — click **More info → Run anyway**. Drag-and-drop any Selig/Lednicer `.dat` airfoil file directly onto the window to load it, or run headless frame capture via `WindTunnel-v1.0.1-win64.exe --headless-verify out_frames --steps 450`.

## Build from Source (Optional)

If you want to compile WindTunnel yourself or run the C++ verification/CFD benchmark suites:

### Prerequisites

- **C++20 compiler** (MSVC 2022, Clang 15+, or GCC 12+)
- **CMake 3.24+**
- **Vulkan SDK 1.3+** (providing Vulkan headers, loader, and `glslc`)
- Internet access on initial CMake configure (for `FetchContent`: GLFW 3.4, GLM 1.0.1, Dear ImGui v1.90.9, ImPlot v0.16)

### Build & Run

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

Run unit & stability tests:

```bash
ctest --test-dir build -C Release -LE benchmark --output-on-failure
```

Run quantitative CFD literature benchmarks (Ghia cavity, Schäfer-Turek DFG 2D-1/2D-2, Williamson cylinder):

```bash
ctest --test-dir build -C Release -L benchmark --output-on-failure
```

Run the simulator:

```bash
# Windows (MSVC multi-config)
.\build\Release\WindTunnel.exe

# Headless offscreen frame capture (exports velocity.png, vorticity.png, pressure.png, lic_streamlines.png)
.\build\Release\WindTunnel.exe --headless-verify out_frames --steps 450

# Single-config generators (Ninja / Make)
./build/WindTunnel
```

*(Optional)* Build a standalone portable Windows package locally with a statically linked C/C++ runtime:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DWINDTUNNEL_STATIC_RUNTIME=ON
cmake --build build --config Release
cmake --install build --config Release --prefix dist/WindTunnel-win64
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
