#include "geometry/AirfoilGenerator.hpp"
#include "geometry/SdfGrid.hpp"
#include "sim/LbmSolver.hpp"
#include "vulkan/VulkanContext.hpp"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

struct BenchmarkRow {
    std::string benchmark;
    std::string metric;
    double measured = 0.0;
    std::string referenceInterval;
    double massDrift = 0.0;
    double maxMa = 0.0;
    double mlups = 0.0;
    double msPerStep = 0.0;
    bool passed = false;
};

struct MacroField {
    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<float> rho;
    std::vector<float> ux;
    std::vector<float> uy;
    double totalMass = 0.0;
    double maxSpeed = 0.0;
    double maxAbsDiv = 0.0;
    uint32_t nanCount = 0;
};

MacroField extractMacro(const std::vector<float>& pops, const wt::SdfGrid& grid) {
    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    MacroField m;
    m.w = grid.width();
    m.h = grid.height();
    const uint32_t n = grid.cellCount();
    const auto& mask = grid.solidMask();
    m.rho.assign(n, 1.0f);
    m.ux.assign(n, 0.0f);
    m.uy.assign(n, 0.0f);

    for (uint32_t idx = 0; idx < n; ++idx) {
        if (mask[idx] == 1u) {
            continue;
        }
        float r = 0.0f;
        float jx = 0.0f;
        float jy = 0.0f;
        for (int i = 0; i < 9; ++i) {
            const float fi = pops[static_cast<size_t>(i) * n + idx];
            if (!std::isfinite(fi)) {
                ++m.nanCount;
                continue;
            }
            r += fi;
            jx += static_cast<float>(cx[i]) * fi;
            jy += static_cast<float>(cy[i]) * fi;
        }
        const float ux = jx / std::max(r, 1e-4f);
        const float uy = jy / std::max(r, 1e-4f);
        m.rho[idx] = r;
        m.ux[idx] = ux;
        m.uy[idx] = uy;
        m.totalMass += static_cast<double>(r);
        m.maxSpeed = std::max(m.maxSpeed, static_cast<double>(std::hypot(ux, uy)));
    }

    for (uint32_t y = 1; y + 1 < m.h; ++y) {
        for (uint32_t x = 1; x + 1 < m.w; ++x) {
            const uint32_t idx = y * m.w + x;
            if (mask[idx] == 1u || mask[idx - 1] == 1u || mask[idx + 1] == 1u ||
                mask[idx - m.w] == 1u || mask[idx + m.w] == 1u) {
                continue;
            }
            const float duxDx = 0.5f * (m.ux[idx + 1] - m.ux[idx - 1]);
            const float duyDy = 0.5f * (m.uy[idx + m.w] - m.uy[idx - m.w]);
            m.maxAbsDiv = std::max(m.maxAbsDiv, static_cast<double>(std::abs(duxDx + duyDy)));
        }
    }
    return m;
}

float bilinearSample(const std::vector<float>& field, uint32_t w, uint32_t h, float fx, float fy) {
    const float cx = std::clamp(fx, 0.0f, static_cast<float>(w - 1));
    const float cy = std::clamp(fy, 0.0f, static_cast<float>(h - 1));
    const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
    const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
    const uint32_t x1 = std::min(x0 + 1u, w - 1u);
    const uint32_t y1 = std::min(y0 + 1u, h - 1u);
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);

    const float v00 = field[y0 * w + x0];
    const float v10 = field[y0 * w + x1];
    const float v01 = field[y1 * w + x0];
    const float v11 = field[y1 * w + x1];
    const float v0 = v00 + tx * (v10 - v00);
    const float v1 = v01 + tx * (v11 - v01);
    return v0 + ty * (v1 - v0);
}

void runStepsBatched(const wt::VulkanContext& ctx, wt::LbmSolver& solver,
                     const wt::SimulationSettings& settings, float refLength,
                     uint32_t totalBatches) {
    for (uint32_t b = 0; b < totalBatches; ++b) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, refLength);
        ctx.endSingleTimeCommands(cmd);
    }
}

void runGhiaCavity(const wt::VulkanContext& ctx, float re, uint32_t N, uint32_t totalSteps,
                   const std::array<double, 17>& ghiaV, std::vector<BenchmarkRow>& rows) {
    constexpr std::array<double, 17> kX = {
        0.0000, 0.0625, 0.0703, 0.0781, 0.0938, 0.1563, 0.2266, 0.2344,
        0.5000, 0.8047, 0.8594, 0.9063, 0.9453, 0.9531, 0.9609, 0.9688, 1.0000
    };

    wt::SdfGrid grid(N, N);
    wt::LbmSolver solver(ctx, N, N);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.validationMode = true;
    settings.boundaryMode = 1u; // Lid-driven cavity
    settings.inletUx = 0.050f;  // Ma_lb = 0.0866 <= 0.1
    settings.reynoldsNumber = re;
    settings.substepsPerFrame = 50;
    const float refLen = static_cast<float>(N);
    solver.resetFlow(settings, refLen, true);

    std::vector<float> initPops;
    solver.readbackPopulations(initPops);
    const MacroField initMacro = extractMacro(initPops, grid);

    const uint32_t batches = std::max(1u, totalSteps / static_cast<uint32_t>(settings.substepsPerFrame));
    const auto t0 = std::chrono::steady_clock::now();
    runStepsBatched(ctx, solver, settings, refLen, batches);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double actualSteps = static_cast<double>(batches) * settings.substepsPerFrame;
    const double msPerStep = elapsedMs / actualSteps;
    const double mlups = (static_cast<double>(N) * N * actualSteps) / (elapsedMs * 1000.0);

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    const MacroField m = extractMacro(pops, grid);
    const double massDrift = std::abs(m.totalMass - initMacro.totalMass) / std::max(initMacro.totalMass, 1.0);
    const double maxMa = m.maxSpeed * std::sqrt(3.0);

    const float gy = 0.5f * static_cast<float>(N) - 0.5f;
    double sqErr = 0.0;
    for (size_t i = 0; i < kX.size(); ++i) {
        const float gx = static_cast<float>(kX[i]) * static_cast<float>(N) - 0.5f;
        const double vNorm = static_cast<double>(bilinearSample(m.uy, N, N, gx, gy)) / settings.inletUx;
        const double d = vNorm - ghiaV[i];
        sqErr += d * d;
    }
    const double l2Rms = std::sqrt(sqErr / static_cast<double>(kX.size()));

    const std::string tag = "A: Ghia Cavity Re=" + std::to_string(static_cast<int>(re));
    rows.push_back({tag, "v(x) L2 RMS", l2Rms, "<= 0.0150", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && l2Rms <= 0.0150 && massDrift < 2e-3)});
    if (re >= 999.0f) {
        auto sampleV = [&](double xFrac) {
            return static_cast<double>(bilinearSample(
                m.uy, N, N, static_cast<float>(xFrac) * static_cast<float>(N) - 0.5f, gy)) / settings.inletUx;
        };
        rows.push_back({tag, "v(0.1563)", sampleV(0.1563), "0.37095 +/- 0.015", massDrift, maxMa, mlups, msPerStep,
                        (m.nanCount == 0 && std::abs(sampleV(0.1563) - 0.37095) <= 0.015)});
        rows.push_back({tag, "v(0.5000)", sampleV(0.5000), "0.02526 +/- 0.010", massDrift, maxMa, mlups, msPerStep,
                        (m.nanCount == 0 && std::abs(sampleV(0.5000) - 0.02526) <= 0.010)});
        rows.push_back({tag, "v(0.9063)", sampleV(0.9063), "-0.51500 +/- 0.020", massDrift, maxMa, mlups, msPerStep,
                        (m.nanCount == 0 && std::abs(sampleV(0.9063) + 0.51500) <= 0.020)});
    }
}

void runSchaeferTurekSteady(const wt::VulkanContext& ctx, std::vector<BenchmarkRow>& rows) {
    // Domain 2.2 x 0.41 -> 500 cells/unit => 1100 x 205, D = 50 (R = 25), center (0.2, 0.2) = (100.0, 99.5)
    const uint32_t W = 1100, H = 205;
    const float D = 50.0f;
    const glm::vec2 cylCenter{100.0f, 99.5f};

    wt::SdfGrid grid(W, H);
    grid.setCylinder(cylCenter, D * 0.5f);

    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.validationMode = true;
    settings.boundaryMode = 2u;   // Parabolic Poiseuille inlet + no-slip channel walls + Lou outflow
    settings.inletUx = 0.024f;    // U_m = 0.024 => U_mean = 0.016 (MaxMa <= 0.056 <= 0.1)
    settings.reynoldsNumber = 30.0f; // Re_{U_m} = 30 => Re_{U_mean} = 20
    settings.substepsPerFrame = 50;
    settings.refCenterX = cylCenter.x;
    settings.refCenterY = cylCenter.y;
    solver.resetFlow(settings, D, true);

    std::vector<float> initPops;
    solver.readbackPopulations(initPops);
    const MacroField initMacro = extractMacro(initPops, grid);

    const uint32_t totalBatches = 2200; // 110,000 steps for full steady-state convergence at lower Mach
    const auto t0 = std::chrono::steady_clock::now();
    runStepsBatched(ctx, solver, settings, D, totalBatches);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double actualSteps = static_cast<double>(totalBatches) * settings.substepsPerFrame;
    const double msPerStep = elapsedMs / actualSteps;
    const double mlups = (static_cast<double>(W) * H * actualSteps) / (elapsedMs * 1000.0);

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    const MacroField m = extractMacro(pops, grid);
    const double massDrift = std::abs(m.totalMass - initMacro.totalMass) / std::max(initMacro.totalMass, 1.0);
    const double maxMa = m.maxSpeed * std::sqrt(3.0);

    // Local fluid density & actual mean velocity at upstream station x=30
    double uSum30 = 0.0, rSum30 = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        uSum30 += static_cast<double>(m.ux[y * W + 30u]);
        rSum30 += static_cast<double>(m.rho[y * W + 30u]);
    }
    const double uMeanMeas = uSum30 / static_cast<double>(H);
    const double rhoCyl = rSum30 / static_cast<double>(H);
    const double uMean = (2.0 / 3.0) * settings.inletUx;
    const double qDyn = 0.5 * rhoCyl * uMean * uMean * D;
    const glm::vec2 force = solver.readForceForFrame(0);
    const double cd = static_cast<double>(force.x) / qDyn;
    const double cl = static_cast<double>(force.y) / qDyn;

    const float rhoFront = bilinearSample(m.rho, W, H, 75.0f, 99.5f);
    const float rhoBack = bilinearSample(m.rho, W, H, 125.0f, 99.5f);
    const double dpLbm = (1.0 / 3.0) * static_cast<double>(rhoFront - rhoBack);
    const double dpScaled = (dpLbm / rhoCyl) * (0.2 * 0.2) / (uMean * uMean);

    const std::string tag = "B: DFG 2D-1 Steady (Re=20)";
    rows.push_back({tag, "C_D", cd, "[5.57, 5.59]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && cd >= 5.57 && cd <= 5.59)});
    rows.push_back({tag, "C_L", cl, "[0.0104, 0.0110]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && cl >= 0.0104 && cl <= 0.0110)});
    rows.push_back({tag, "delta_p", dpScaled, "[0.1172, 0.1176]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && dpScaled >= 0.1172 && dpScaled <= 0.1176)});
}

void runSchaeferTurekUnsteady(const wt::VulkanContext& ctx, std::vector<BenchmarkRow>& rows) {
    const uint32_t W = 1100, H = 205;
    const float D = 50.0f;
    const glm::vec2 cylCenter{100.0f, 99.5f};

    wt::SdfGrid grid(W, H);
    grid.setCylinder(cylCenter, D * 0.5f);

    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.validationMode = true;
    settings.boundaryMode = 2u;
    settings.inletUx = 0.027f;     // U_m = 0.027 => U_mean = 0.018 (MaxMa <= 0.068 <= 0.1)
    settings.reynoldsNumber = 150.0f; // Re_{U_m} = 150 => Re_{U_mean} = 100
    settings.substepsPerFrame = 50;
    settings.refCenterX = cylCenter.x;
    settings.refCenterY = cylCenter.y;
    solver.resetFlow(settings, D, true);

    std::vector<float> initPops;
    solver.readbackPopulations(initPops);
    const MacroField initMacro = extractMacro(initPops, grid);

    // Discard startup transient (150,000 steps => 54 D/U_mean convective units)
    runStepsBatched(ctx, solver, settings, D, 3000);

    // Measure over >= 5 complete shedding cycles (50,000 steps, finer 20-step peak sampling)
    settings.substepsPerFrame = 20;
    const uint32_t sampleBatches = 2500;
    std::vector<double> clHist;
    std::vector<double> cdHist;
    clHist.reserve(sampleBatches);
    cdHist.reserve(sampleBatches);

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t b = 0; b < sampleBatches; ++b) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, D);
        ctx.endSingleTimeCommands(cmd);
        const glm::vec2 f = solver.readForceForFrame(0);
        cdHist.push_back(static_cast<double>(f.x));
        clHist.push_back(static_cast<double>(f.y));
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double actualSteps = static_cast<double>(sampleBatches) * settings.substepsPerFrame;
    const double msPerStep = elapsedMs / actualSteps;
    const double mlups = (static_cast<double>(W) * H * actualSteps) / (elapsedMs * 1000.0);

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    const MacroField m = extractMacro(pops, grid);
    const double massDrift = std::abs(m.totalMass - initMacro.totalMass) / std::max(initMacro.totalMass, 1.0);
    const double maxMa = m.maxSpeed * std::sqrt(3.0);

    double rSum30 = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        rSum30 += static_cast<double>(m.rho[y * W + 30u]);
    }
    const double rhoCyl = rSum30 / static_cast<double>(H);
    const double uMean = (2.0 / 3.0) * settings.inletUx;
    const double qDyn = 0.5 * rhoCyl * uMean * uMean * D;

    std::vector<double> crossIdx;
    for (size_t i = 1; i < clHist.size(); ++i) {
        if (clHist[i - 1] <= 0.0 && clHist[i] > 0.0) {
            const double frac = -clHist[i - 1] / std::max(clHist[i] - clHist[i - 1], 1e-12);
            crossIdx.push_back(static_cast<double>(i - 1) + frac);
        }
    }

    double cdMax = 0.0;
    double clMax = 0.0;
    double st = 0.0;
    double periodBatches = 185.0;
    if (crossIdx.size() >= 4) {
        const size_t iStart = static_cast<size_t>(std::floor(crossIdx.front()));
        const size_t iEnd = static_cast<size_t>(std::ceil(crossIdx.back()));
        const size_t numCycles = crossIdx.size() - 1;
        for (size_t i = iStart; i <= iEnd && i < clHist.size(); ++i) {
            cdMax = std::max(cdMax, cdHist[i] / qDyn);
            clMax = std::max(clMax, clHist[i] / qDyn);
        }
        periodBatches = (crossIdx.back() - crossIdx.front()) / static_cast<double>(numCycles);
        const double periodSteps = periodBatches * settings.substepsPerFrame;
        st = D / (periodSteps * uMean);
    }

    // Cycle-average delta_p over one full shedding period (~periodBatches)
    double dpSum = 0.0;
    const uint32_t samples = 8;
    const uint32_t stride = std::max(1u, static_cast<uint32_t>(std::round(periodBatches / samples)));
    for (uint32_t sIdx = 0; sIdx < samples; ++sIdx) {
        runStepsBatched(ctx, solver, settings, D, stride);
        std::vector<float> pCycle;
        solver.readbackPopulations(pCycle);
        const MacroField mc = extractMacro(pCycle, grid);
        const float rf = bilinearSample(mc.rho, W, H, 75.0f, 99.5f);
        const float rb = bilinearSample(mc.rho, W, H, 125.0f, 99.5f);
        const double dpRaw = (1.0 / 3.0) * static_cast<double>(rf - rb) / rhoCyl;
        dpSum += dpRaw * (1.0 * 1.0) / (uMean * uMean);
    }
    const double dpCycleAvg = dpSum / static_cast<double>(samples);

    const std::string tag = "C: DFG 2D-2 Unsteady (Re=100)";
    rows.push_back({tag, "C_D,max", cdMax, "[3.22, 3.24]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && crossIdx.size() >= 4 && cdMax >= 3.22 && cdMax <= 3.24)});
    rows.push_back({tag, "C_L,max", clMax, "[0.99, 1.01]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && crossIdx.size() >= 4 && clMax >= 0.99 && clMax <= 1.01)});
    rows.push_back({tag, "St", st, "[0.295, 0.305]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && crossIdx.size() >= 4 && st >= 0.295 && st <= 0.305)});
    rows.push_back({tag, "delta_p", dpCycleAvg, "[2.46, 2.50]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && dpCycleAvg >= 2.46 && dpCycleAvg <= 2.50)});
}

void runUnconfinedCylinder(const wt::VulkanContext& ctx, std::vector<BenchmarkRow>& rows) {
    const uint32_t W = 1024, H = 512;
    const float D = 25.0f; // Blockage ratio D/H = 4.88%
    const glm::vec2 cylCenter{256.0f, 256.35f}; // Tiny 0.014D asymmetry to trip natural shedding

    wt::SdfGrid grid(W, H);
    grid.setCylinder(cylCenter, D * 0.5f);

    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.validationMode = true;
    settings.boundaryMode = 0u; // Unconfined free-slip top/bottom + uniform inlet + Lou outflow
    settings.inletUx = 0.040f;
    settings.reynoldsNumber = 100.0f;
    settings.substepsPerFrame = 25;
    settings.refCenterX = cylCenter.x;
    settings.refCenterY = cylCenter.y;
    solver.resetFlow(settings, D, true);

    std::vector<float> initPops;
    solver.readbackPopulations(initPops);
    const MacroField initMacro = extractMacro(initPops, grid);

    // Discard transient (~30,000 steps)
    runStepsBatched(ctx, solver, settings, D, 1200);

    const double qDyn = 0.5 * settings.inletUx * settings.inletUx * D;
    const uint32_t sampleBatches = 640; // 16,000 steps
    std::vector<double> clHist;
    clHist.reserve(sampleBatches);

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t b = 0; b < sampleBatches; ++b) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, D);
        ctx.endSingleTimeCommands(cmd);
        const glm::vec2 f = solver.readForceForFrame(0);
        clHist.push_back(static_cast<double>(f.y) / qDyn);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double actualSteps = static_cast<double>(sampleBatches) * settings.substepsPerFrame;
    const double msPerStep = elapsedMs / actualSteps;
    const double mlups = (static_cast<double>(W) * H * actualSteps) / (elapsedMs * 1000.0);

    std::vector<double> crossIdx;
    for (size_t i = 1; i < clHist.size(); ++i) {
        if (clHist[i - 1] <= 0.0 && clHist[i] > 0.0) {
            const double frac = -clHist[i - 1] / std::max(clHist[i] - clHist[i - 1], 1e-12);
            crossIdx.push_back(static_cast<double>(i - 1) + frac);
        }
    }
    double st = 0.0;
    if (crossIdx.size() >= 4) {
        const double periodSteps = (crossIdx.back() - crossIdx.front()) * settings.substepsPerFrame /
                                   static_cast<double>(crossIdx.size() - 1);
        st = D / (periodSteps * settings.inletUx);
    }

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    const MacroField m = extractMacro(pops, grid);
    const double massDrift = std::abs(m.totalMass - initMacro.totalMass) / std::max(initMacro.totalMass, 1.0);
    const double maxMa = m.maxSpeed * std::sqrt(3.0);

    double maxOutletRhoDev = 0.0;
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = W - 10; x < W; ++x) {
            maxOutletRhoDev = std::max(maxOutletRhoDev, std::abs(static_cast<double>(m.rho[y * W + x]) - 1.0));
        }
    }

    const std::string tag = "D: Williamson Cyl (Re=100)";
    rows.push_back({tag, "St", st, "[0.1561, 0.1725]", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && crossIdx.size() >= 4 && st >= 0.1561 && st <= 0.1725)});
    rows.push_back({tag, "Outlet |rho-1|", maxOutletRhoDev, "< 0.0050", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && maxOutletRhoDev < 0.0050)});
}

void runHighReAirfoilSanity(const wt::VulkanContext& ctx, std::vector<BenchmarkRow>& rows) {
    const uint32_t W = 1024, H = 512;
    const int samplesPerSurf = 128;
    wt::AirfoilSpec spec;
    spec.code = "2412";
    spec.chord = 200.0f;
    spec.aoaDegrees = 5.0f;
    spec.center = {0.30f * W, 0.50f * H};
    spec.samplesPerSurface = samplesPerSurf;
    auto res = wt::AirfoilGenerator::generate(spec);

    wt::SdfGrid grid(W, H);
    grid.setAirfoilPolygon(res.polygon);

    wt::LbmSolver solver(ctx, W, H);
    solver.queuePolygonGeometry(res.polygon, true);

    wt::SimulationSettings settings;
    settings.validationMode = false;
    settings.turbulenceModel = wt::TurbulenceModel::WaleWallFunc;
    settings.boundaryMode = 0u;
    settings.inletUx = 0.050f;
    settings.reynoldsNumber = 100000.0f; // Re = 1e5
    settings.substepsPerFrame = 50;
    settings.refCenterX = spec.center.x;
    settings.refCenterY = spec.center.y;
    settings.aoaRadians = spec.aoaDegrees * (3.1415926535f / 180.0f);
    settings.hasAirfoilBounds = true;
    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
    for (const auto& pt : res.polygon) {
        minX = std::min(minX, pt.x);
        maxX = std::max(maxX, pt.x);
        minY = std::min(minY, pt.y);
        maxY = std::max(maxY, pt.y);
    }
    settings.chordMinX = minX;
    settings.chordMaxX = maxX;
    settings.chordMinY = minY;
    settings.chordMaxY = maxY;

    solver.resetFlow(settings, spec.chord, true);

    std::vector<float> initPops;
    solver.readbackPopulations(initPops);
    const MacroField initMacro = extractMacro(initPops, grid);

    // Run ~22,000 steps (~5.5 chord convective times) to reach established flow
    const uint32_t warmupBatches = 360; // 18,000 steps
    runStepsBatched(ctx, solver, settings, spec.chord, warmupBatches);

    const uint32_t sampleBatches = 80; // 4,000 steps
    const double qDyn = 0.5 * settings.inletUx * settings.inletUx * spec.chord;
    double clSum = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t b = 0; b < sampleBatches; ++b) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, spec.chord);
        ctx.endSingleTimeCommands(cmd);
        const glm::vec2 f = solver.readForceForFrame(0);
        clSum += static_cast<double>(f.y) / qDyn;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double actualSteps = static_cast<double>(sampleBatches) * settings.substepsPerFrame;
    const double msPerStep = elapsedMs / actualSteps;
    const double mlups = (static_cast<double>(W) * H * actualSteps) / (elapsedMs * 1000.0);
    const double clMean = clSum / static_cast<double>(sampleBatches);

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    const MacroField m = extractMacro(pops, grid);
    const double massDrift = std::abs(m.totalMass - initMacro.totalMass) / std::max(initMacro.totalMass, 1.0);
    const double maxMa = m.maxSpeed * std::sqrt(3.0);

    // Measure upper-surface separation point x/c along polygon (indices samplesPerSurf -> 0 run LE -> TE)
    double xSep = 1.0;
    for (int i = 1; i < samplesPerSurf - 1; ++i) {
        const float xc = 0.5f * (1.0f - std::cos(3.1415926535f * static_cast<float>(i) / static_cast<float>(samplesPerSurf)));
        if (xc < 0.15f || xc > 0.98f) {
            continue;
        }
        const int idxPoly = samplesPerSurf - i;
        const glm::vec2 tang = glm::normalize(res.polygon[idxPoly - 1] - res.polygon[idxPoly + 1]);
        const glm::vec2 norm(-tang.y, tang.x);
        const glm::vec2 samplePt = res.polygon[idxPoly] + 2.5f * norm;
        const float ux = bilinearSample(m.ux, W, H, samplePt.x, samplePt.y);
        const float uy = bilinearSample(m.uy, W, H, samplePt.x, samplePt.y);
        const float uTan = ux * tang.x + uy * tang.y;
        if (uTan <= 0.0f) {
            xSep = static_cast<double>(xc);
            break;
        }
    }

    const std::string tag = "E: NACA 2412 Re=1e5 (Wall)";
    rows.push_back({tag, "C_L", clMean, "> 0.4500", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && clMean > 0.45)});
    rows.push_back({tag, "Sep x/c", xSep, "> 0.7000", massDrift, maxMa, mlups, msPerStep,
                    (m.nanCount == 0 && xSep > 0.70)});
}

void runThroughputGate(const wt::VulkanContext& ctx, uint32_t W, uint32_t H, int substeps,
                       const char* label, std::vector<BenchmarkRow>& rows) {
    wt::AirfoilSpec spec;
    spec.code = "2412";
    spec.chord = 0.16f * static_cast<float>(W);
    spec.aoaDegrees = 5.0f;
    spec.center = {0.28f * static_cast<float>(W), 0.50f * static_cast<float>(H)};
    auto res = wt::AirfoilGenerator::generate(spec);

    wt::LbmSolver solver(ctx, W, H);
    solver.queuePolygonGeometry(res.polygon, true);

    wt::SimulationSettings settings;
    settings.validationMode = false;
    settings.turbulenceModel = wt::TurbulenceModel::Wale;
    settings.boundaryMode = 0u;
    settings.inletUx = 0.050f;
    settings.reynoldsNumber = 50000.0f;
    settings.substepsPerFrame = substeps;
    settings.refCenterX = spec.center.x;
    settings.refCenterY = spec.center.y;
    solver.resetFlow(settings, spec.chord, true);

    // Warmup
    for (int f = 0; f < 10; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, f & 1, settings, spec.chord);
        ctx.endSingleTimeCommands(cmd);
    }

    const int frames = 60;
    double gpuMsSum = 0.0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int f = 0; f < frames; ++f) {
        const uint32_t slot = static_cast<uint32_t>(f & 1);
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, slot, settings, spec.chord);
        ctx.endSingleTimeCommands(cmd);
        if (f >= 2) {
            gpuMsSum += static_cast<double>(solver.readGpuSubstepsMsForFrame(slot));
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double wallMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double wallFps = (1000.0 * frames) / wallMs;
    const double avgGpuFrameMs = gpuMsSum / static_cast<double>(frames - 2);
    const double gpuFps = (avgGpuFrameMs > 0.0) ? (1000.0 / avgGpuFrameMs) : wallFps;
    const double totalSteps = static_cast<double>(frames) * substeps;
    const double msPerStep = wallMs / totalSteps;
    const double mlups = (static_cast<double>(W) * H * totalSteps) / (wallMs * 1000.0);

    // Measure async brush stroke geometry update CPU + GPU latency (must be < 2 ms)
    std::vector<wt::SdfStroke> strokes(1);
    strokes[0].p0 = {0.55f * W, 0.50f * H};
    strokes[0].p1 = {0.57f * W, 0.52f * H};
    strokes[0].radius = 8.0f;
    strokes[0].erase = 0u;
    const auto g0 = std::chrono::steady_clock::now();
    solver.queueBrushStrokes(strokes, true);
    VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
    solver.recordStep(cmd, 0, settings, spec.chord);
    ctx.endSingleTimeCommands(cmd);
    const auto g1 = std::chrono::steady_clock::now();
    const double brushFrameMs = std::chrono::duration<double, std::milli>(g1 - g0).count();
    const double geomDeltaMs = std::max(0.0, brushFrameMs - (wallMs / frames));

    rows.push_back({label, "FPS (GPU)", gpuFps, ">= 60.0", 0.0, settings.latticeMach(), mlups, msPerStep,
                    (gpuFps >= 60.0)});
    rows.push_back({label, "FPS (Wall)", wallFps, ">= 60.0", 0.0, settings.latticeMach(), mlups, msPerStep,
                    (wallFps >= 60.0)});
    rows.push_back({label, "Brush Delta ms", geomDeltaMs, "< 2.000", 0.0, settings.latticeMach(), mlups, msPerStep,
                    (geomDeltaMs < 2.0)});
}

} // namespace

int main() {
    if (!glfwInit()) {
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* win = glfwCreateWindow(64, 64, "headless_benchmarks", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return 1;
    }

    std::vector<BenchmarkRow> rows;
    {
        wt::VulkanContext ctx(win, false);

        // Ghia et al. (1982) Table II: v(x) at y = 0.5
        constexpr std::array<double, 17> kGhiaV100 = {
            0.00000, 0.09233, 0.10091, 0.10890, 0.12317, 0.16077, 0.17507, 0.17527,
            0.05454, -0.24533, -0.22445, -0.16914, -0.10313, -0.08864, -0.07391, -0.05906, 0.00000
        };
        constexpr std::array<double, 17> kGhiaV1000 = {
            0.00000, 0.27485, 0.29012, 0.30353, 0.32627, 0.37095, 0.33075, 0.32235,
            0.02526, -0.31966, -0.42665, -0.51500, -0.39188, -0.33714, -0.27669, -0.21388, 0.00000
        };

        std::cout << "[bench] Running Ghia Cavity Re=100...\n" << std::flush;
        runGhiaCavity(ctx, 100.0f, 129u, 30000u, kGhiaV100, rows);
        std::cout << "[bench] Running Ghia Cavity Re=1000...\n" << std::flush;
        runGhiaCavity(ctx, 1000.0f, 257u, 140000u, kGhiaV1000, rows);
        std::cout << "[bench] Running Schaefer-Turek DFG 2D-1...\n" << std::flush;
        runSchaeferTurekSteady(ctx, rows);
        std::cout << "[bench] Running Schaefer-Turek DFG 2D-2...\n" << std::flush;
        runSchaeferTurekUnsteady(ctx, rows);
        std::cout << "[bench] Running Williamson Unconfined Cylinder...\n" << std::flush;
        runUnconfinedCylinder(ctx, rows);
        std::cout << "[bench] Running High-Re NACA 2412 WallFunc Sanity...\n" << std::flush;
        runHighReAirfoilSanity(ctx, rows);
        std::cout << "[bench] Running 1024x512 Throughput Gate...\n" << std::flush;
        runThroughputGate(ctx, 1024u, 512u, 20, "F1: 1024x512 (20 substeps)", rows);
        std::cout << "[bench] Running 1920x1080 Throughput Gate...\n" << std::flush;
        runThroughputGate(ctx, 1920u, 1080u, 20, "F2: 1920x1080 (20 substeps)", rows);
    }

    glfwDestroyWindow(win);
    glfwTerminate();

    std::cout << "\n==================== CFD VERIFICATION BENCHMARKS ====================\n";
    std::cout << std::left
              << std::setw(30) << "Benchmark"
              << std::setw(14) << "Metric"
              << std::setw(12) << "Measured"
              << std::setw(20) << "Reference"
              << std::setw(11) << "MassDrift"
              << std::setw(8) << "MaxMa"
              << std::setw(9) << "MLUPS"
              << std::setw(9) << "ms/step"
              << "Status\n";
    std::cout << std::string(120, '-') << "\n";

    bool allPassed = true;
    for (const auto& r : rows) {
        allPassed = allPassed && r.passed;
        std::cout << std::left
                  << std::setw(30) << r.benchmark
                  << std::setw(14) << r.metric
                  << std::setw(12) << std::fixed << std::setprecision(5) << r.measured
                  << std::setw(20) << r.referenceInterval
                  << std::setw(11) << std::scientific << std::setprecision(2) << r.massDrift
                  << std::setw(8) << std::fixed << std::setprecision(3) << r.maxMa
                  << std::setw(9) << std::fixed << std::setprecision(1) << r.mlups
                  << std::setw(9) << std::fixed << std::setprecision(3) << r.msPerStep
                  << (r.passed ? "PASS" : "FAIL") << "\n";
    }
    std::cout << "=====================================================================\n";

    return allPassed ? 0 : 1;
}
