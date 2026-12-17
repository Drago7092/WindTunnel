#include "geometry/AirfoilGenerator.hpp"
#include "geometry/SdfGrid.hpp"
#include "sim/LbmSolver.hpp"
#include "vulkan/VulkanContext.hpp"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#define WT_CHECK(cond)                                                                      \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                              \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

struct FlowStats {
    float minRho = 1e9f;
    float maxRho = -1e9f;
    float maxSpeed = 0.0f;
    uint32_t maxSpeedX = 0;
    uint32_t maxSpeedY = 0;
    uint32_t minRhoX = 0;
    uint32_t minRhoY = 0;
    uint32_t nanCount = 0;
};

FlowStats analyzePopulations(const std::vector<float>& f, const wt::SdfGrid& grid) {
    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    const uint32_t w = grid.width();
    const uint32_t n = grid.cellCount();
    const auto& mask = grid.solidMask();
    FlowStats stats;

    for (uint32_t idx = 0; idx < n; ++idx) {
        if (mask[idx] == 1u) {
            continue;
        }
        float rho = 0.0f;
        float jx = 0.0f;
        float jy = 0.0f;
        for (int i = 0; i < 9; ++i) {
            float fi = f[static_cast<size_t>(i) * n + idx];
            if (!std::isfinite(fi)) {
                ++stats.nanCount;
                continue;
            }
            rho += fi;
            jx += static_cast<float>(cx[i]) * fi;
            jy += static_cast<float>(cy[i]) * fi;
        }
        if (rho < stats.minRho) {
            stats.minRho = rho;
            stats.minRhoX = idx % w;
            stats.minRhoY = idx / w;
        }
        stats.maxRho = std::max(stats.maxRho, rho);
        float speed = std::hypot(jx, jy) / std::max(rho, 1e-4f);
        if (speed > stats.maxSpeed) {
            stats.maxSpeed = speed;
            stats.maxSpeedX = idx % w;
            stats.maxSpeedY = idx / w;
        }
    }
    return stats;
}

void runCase(const wt::VulkanContext& ctx, const char* label, const char* code,
             float aoa, float u0, float re, int totalFrames, int substeps) {
    const uint32_t W = 512;
    const uint32_t H = 256;
    wt::SdfGrid grid(W, H);
    wt::AirfoilSpec spec;
    spec.code = code;
    spec.chord = 0.18f * W;
    spec.aoaDegrees = aoa;
    spec.center = {0.28f * W, 0.50f * H};
    auto res = wt::AirfoilGenerator::generate(spec);
    WT_CHECK(res.valid);

    grid.setAirfoilPolygon(res.polygon);
    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.inletUx = u0;
    settings.reynoldsNumber = re;
    settings.substepsPerFrame = substeps;
    settings.refCenterX = spec.center.x;
    settings.refCenterY = spec.center.y;
    solver.resetFlow(settings, spec.chord, true);

    std::cout << "\n=== Case: " << label << " (NACA " << code
              << ", AoA=" << aoa << ", u0=" << u0 << ", Re=" << re
              << ", tau=" << settings.computeTauNu(spec.chord) << ") ===\n";

    float clMin = 1e9f, clMax = -1e9f;
    float cdMin = 1e9f, cdMax = -1e9f;
    const float qDyn = 0.5f * u0 * u0 * spec.chord;
    float initialMass = 0.0f;
    float maxRelMassDrift = 0.0f;

    for (int frame = 0; frame < totalFrames; ++frame) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, spec.chord);
        ctx.endSingleTimeCommands(cmd);

        glm::vec2 f = solver.readForceForFrame(0);
        float torque = solver.readTorqueForFrame(0);
        float totalMass = solver.readTotalMassForFrame(0);
        if (frame == 0 && totalMass > 0.0f) {
            initialMass = totalMass;
        } else if (initialMass > 0.0f) {
            maxRelMassDrift = std::max(maxRelMassDrift, std::abs(totalMass - initialMass) / initialMass);
        }

        float cd = f.x / qDyn;
        float cl = f.y / qDyn;
        float cm = torque / (qDyn * spec.chord);
        if (frame >= totalFrames / 2) {
            clMin = std::min(clMin, cl);
            clMax = std::max(clMax, cl);
            cdMin = std::min(cdMin, cd);
            cdMax = std::max(cdMax, cd);
        }
        if (frame % 60 == 0 || frame == totalFrames - 1) {
            std::vector<float> pops;
            solver.readbackPopulations(pops);
            FlowStats st = analyzePopulations(pops, grid);
            std::cout << "  frame=" << frame
                      << " step=" << solver.totalSteps()
                      << " CL=" << cl
                      << " CD=" << cd
                      << " CM=" << cm
                      << " rho=[" << st.minRho << "," << st.maxRho << "]@(" << st.minRhoX << "," << st.minRhoY << ")"
                      << " max|u|=" << st.maxSpeed << "@(" << st.maxSpeedX << "," << st.maxSpeedY << ")"
                      << " NaNs=" << st.nanCount << "\n";
            if (st.nanCount != 0 || !(st.minRho > 0.5f && st.maxRho < 1.5f) || !(st.maxSpeed < 0.65f)) {
                std::cerr << "FAIL: numerical instability detected\n";
                std::exit(1);
            }
        }
    }
    std::cout << "  Second-half range: CL=[" << clMin << ", " << clMax
              << "] span=" << (clMax - clMin)
              << " | CD=[" << cdMin << ", " << cdMax << "] maxMassDrift=" << maxRelMassDrift << "\n";
    if (!(cdMin > 0.0f) || !(maxRelMassDrift < 0.02f)) {
        std::cerr << "FAIL: CD or mass drift check failed\n";
        std::exit(1);
    }
    if (std::string(code) == "0012" && aoa == 0.0f) {
        WT_CHECK(std::abs(clMin) < 0.01f && std::abs(clMax) < 0.01f);
    }
    if (std::string(code) == "2412" && aoa > 0.0f) {
        WT_CHECK(clMax > 0.2f);
    }

    // Verify 1-pixel Flow Probe + smooth 1D far-field pressure baseline (upstream & downstream)
    {
        for (uint32_t checkX : {24u, 45u, 460u}) {
            uint32_t checkY = (checkX == 460u) ? 40u : ((checkX == 45u) ? 200u : 128u);
            VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
            solver.recordProbeReadback(cmd, 0, static_cast<int>(checkX), static_cast<int>(checkY));
            ctx.endSingleTimeCommands(cmd);
            glm::vec4 probe = solver.readProbeForFrame(0);
            float xNorm = static_cast<float>(checkX) / static_cast<float>(W);
            float ref = solver.readProbeDeltaRhoRefForFrame(0, xNorm);
            float cpFree = (2.0f * (probe.z - ref)) / (3.0f * u0 * u0);
            const float limit = (aoa >= 10.0f) ? 0.25f : ((checkX == 460u) ? 0.04f : 0.10f);
            if (!(std::abs(cpFree) < limit)) {
                std::cerr << "FAIL: cpFree=" << cpFree << " (limit " << limit << ") at (" << checkX << "," << checkY << ")\n";
                std::exit(1);
            }
            if (checkX == 24u) {
                if (!(std::abs(probe.x - u0) < 0.05f * u0 + 0.005f)) {
                    std::cerr << "FAIL: probe.x=" << probe.x << " vs u0=" << u0 << "\n";
                    std::exit(1);
                }
                std::cout << "  FreeStream Cp=(" << cpFree;
            } else {
                std::cout << ", " << cpFree;
            }
        }
        std::cout << ")";

        if (std::string(code) == "2412" && aoa == 5.0f) {
            auto sampleCpAt = [&](uint32_t px, uint32_t py) {
                VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
                solver.recordProbeReadback(cmd, 0, static_cast<int>(px), static_cast<int>(py));
                ctx.endSingleTimeCommands(cmd);
                glm::vec4 p = solver.readProbeForFrame(0);
                float r = solver.readProbeDeltaRhoRefForFrame(0, static_cast<float>(px) / static_cast<float>(W));
                return (2.0f * (p.z - r)) / (3.0f * u0 * u0);
            };
            float cpStag = sampleCpAt(118u, 129u);
            float cpSuct = sampleCpAt(138u, 141u);
            std::cout << " | LE Stag Cp=" << cpStag << ", Upper Suction Cp=" << cpSuct;
            if (!(cpStag > 0.40f && cpSuct < -0.25f)) {
                std::cerr << "\nFAIL: airfoil pressure lobes out of range: stag=" << cpStag << " suct=" << cpSuct << "\n";
                std::exit(1);
            }
        }
        std::cout << "\n";
    }
}

void runCircleCase(const wt::VulkanContext& ctx) {
    const uint32_t W = 512, H = 256;
    wt::SdfGrid grid(W, H);
    grid.applyStroke({180.0f, 128.0f}, {180.0f, 128.0f}, 18.0f, false);

    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.setSpeedMetersPerSecond(50.0f);
    settings.reynoldsNumber = 2000.0f;
    settings.substepsPerFrame = 20;
    solver.resetFlow(settings, 36.0f, true);

    std::cout << "\n=== Case: Simple Circle (r=18) ===\n";
    for (int f = 0; f < 60; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, 36.0f);
        ctx.endSingleTimeCommands(cmd);
        if (f % 15 == 0 || f == 59) {
            std::vector<float> pops;
            solver.readbackPopulations(pops);
            FlowStats st = analyzePopulations(pops, grid);
            std::cout << "  frame=" << f << " step=" << solver.totalSteps()
                      << " rho=[" << st.minRho << "," << st.maxRho << "]@(" << st.minRhoX << "," << st.minRhoY << ")"
                      << " max|u|=" << st.maxSpeed << "@(" << st.maxSpeedX << "," << st.maxSpeedY << ")"
                      << " NaNs=" << st.nanCount << "\n";
        }
    }

    // Now test stamping a second circle mid-flow (like user clicking Brush while running)
    grid.applyStroke({260.0f, 128.0f}, {260.0f, 128.0f}, 18.0f, false);
    solver.uploadGeometry(grid);
    std::cout << "  --- After stamping 2nd circle mid-flow ---\n";
    for (int f = 0; f < 40; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, 36.0f);
        ctx.endSingleTimeCommands(cmd);
        if (f == 0 || f == 1 || f == 5 || f == 15 || f == 39) {
            std::vector<float> pops;
            solver.readbackPopulations(pops);
            FlowStats st = analyzePopulations(pops, grid);
            std::cout << "  post-stamp frame=" << f << " rho=[" << st.minRho << "," << st.maxRho << "]"
                      << " max|u|=" << st.maxSpeed
                      << " NaNs=" << st.nanCount << "\n";
            WT_CHECK(st.nanCount == 0);
        }
    }

    // Also test a dragged single brush stroke across flow
    grid.applyStroke({220.0f, 95.0f}, {220.0f, 160.0f}, 10.0f, false);
    solver.uploadGeometry(grid);
    for (int f = 0; f < 20; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, 65.0f);
        ctx.endSingleTimeCommands(cmd);
    }
    std::vector<float> pops;
    solver.readbackPopulations(pops);
    FlowStats st = analyzePopulations(pops, grid);
    std::cout << "  post-stroke frame=19 rho=[" << st.minRho << "," << st.maxRho << "]"
              << " max|u|=" << st.maxSpeed << " NaNs=" << st.nanCount << "\n";
    WT_CHECK(st.nanCount == 0);
}

void runSmallCircleRippleCheck(const wt::VulkanContext& ctx) {
    const uint32_t W = 1024, H = 512;
    wt::SdfGrid grid(W, H);
    grid.applyStroke({460.0f, 256.0f}, {460.0f, 256.0f}, 10.0f, false);

    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.setSpeedMetersPerSecond(50.0f);
    settings.reynoldsNumber = 2000.0f;
    settings.substepsPerFrame = 20;
    const float refLen = grid.estimateReferenceLength();
    solver.resetFlow(settings, refLen, true);

    for (int f = 0; f < 80; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, refLen);
        ctx.endSingleTimeCommands(cmd);
    }

    std::vector<float> pops;
    solver.readbackPopulations(pops);

    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    const uint32_t n = W * H;
    std::vector<float> ux(n, 0.0f), uy(n, 0.0f);
    for (uint32_t idx = 0; idx < n; ++idx) {
        if (grid.solidMask()[idx] == 1u) continue;
        float r = 0.0f, jx = 0.0f, jy = 0.0f;
        for (int i = 0; i < 9; ++i) {
            float fi = pops[static_cast<size_t>(i) * n + idx];
            r += fi;
            jx += cx[i] * fi;
            jy += cy[i] * fi;
        }
        ux[idx] = jx / std::max(r, 1e-4f);
        uy[idx] = jy / std::max(r, 1e-4f);
    }

    // Measure upstream striations (x in [20, 220], y in [20, H-20])
    float maxUpstreamDev = 0.0f;
    for (uint32_t y = 20; y < H - 20; ++y) {
        for (uint32_t x = 20; x < 220; ++x) {
            float dev = std::hypot(ux[y * W + x] - settings.inletUx, uy[y * W + x]);
            maxUpstreamDev = std::max(maxUpstreamDev, dev);
        }
    }

    // Measure checkerboard Laplacian noise in wake (x in [475, 750], y in [160, 352])
    double wakeChecker = 0.0;
    int wakeCount = 0;
    for (uint32_t y = 160; y < 352; ++y) {
        for (uint32_t x = 475; x < 750; ++x) {
            uint32_t idx = y * W + x;
            if (grid.solidMask()[idx] == 1u) continue;
            float avgUx = 0.25f * (ux[idx - 1] + ux[idx + 1] + ux[idx - W] + ux[idx + W]);
            float avgUy = 0.25f * (uy[idx - 1] + uy[idx + 1] + uy[idx - W] + uy[idx + W]);
            wakeChecker += std::hypot(ux[idx] - avgUx, uy[idx] - avgUy);
            ++wakeCount;
        }
    }
    std::cout << "\n=== Small Circle (1024x512, r=10, 1600 steps) ===\n"
              << "  upstreamMaxDev=" << maxUpstreamDev
              << "  wakeCheckerAvg=" << (wakeChecker / std::max(wakeCount, 1)) << "\n";
}

void runNozzleExitCase(const wt::VulkanContext& ctx) {
    const uint32_t W = 512, H = 256;
    wt::SdfGrid grid(W, H);
    // Converging top & bottom nozzle walls sealing at y=0 and y=H-1 with a throat
    grid.applyStroke({160.0f, 0.0f},   {220.0f, 95.0f},  10.0f, false);
    grid.applyStroke({220.0f, 95.0f},  {290.0f, 95.0f},  10.0f, false);
    grid.applyStroke({160.0f, 255.0f}, {220.0f, 160.0f}, 10.0f, false);
    grid.applyStroke({220.0f, 160.0f}, {290.0f, 160.0f}, 10.0f, false);

    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.setSpeedMetersPerSecond(50.0f);
    settings.reynoldsNumber = 2000.0f;
    settings.substepsPerFrame = 20;
    const float refLen = grid.estimateReferenceLength();
    solver.resetFlow(settings, refLen, true);

    for (int f = 0; f < 100; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, refLen);
        ctx.endSingleTimeCommands(cmd);
    }

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    FlowStats st = analyzePopulations(pops, grid);
    std::cout << "\n=== Converging Nozzle Exit (512x256, 2000 steps) ===\n"
              << "  rho=[" << st.minRho << "," << st.maxRho << "] max|u|=" << st.maxSpeed
              << " NaNs=" << st.nanCount << "\n";
    WT_CHECK(st.nanCount == 0);

    // Clear domain without resetting flow and check exit washout after 3000 steps
    grid.clear();
    solver.uploadGeometry(grid);
    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    const uint32_t n = W * H;
    for (int f = 0; f < 150; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, 100.0f);
        ctx.endSingleTimeCommands(cmd);
        if (f == 0 || f == 30 || f == 60 || f == 100 || f == 149) {
            solver.readbackPopulations(pops);
            float maxExitDev = 0.0f, maxExitRhoDev = 0.0f;
            int ex = -1, ey = -1, rx = -1, ry = -1;
            for (uint32_t y = 0; y < H; ++y) {
                for (uint32_t x = W - 120; x < W; ++x) {
                    const uint32_t idx = y * W + x;
                    float r = 0.0f, jx = 0.0f, jy = 0.0f;
                    for (int i = 0; i < 9; ++i) {
                        float fi = pops[static_cast<size_t>(i) * n + idx];
                        r += fi;
                        jx += cx[i] * fi;
                        jy += cy[i] * fi;
                    }
                    float ux = jx / std::max(r, 1e-4f);
                    float uy = jy / std::max(r, 1e-4f);
                    float dev = std::hypot(ux - settings.inletUx, uy);
                    if (dev > maxExitDev) { maxExitDev = dev; ex = x; ey = y; }
                    if (std::abs(r - 1.0f) > maxExitRhoDev) { maxExitRhoDev = std::abs(r - 1.0f); rx = x; ry = y; }
                }
            }
            std::cout << "  Clear frame=" << f << " maxExitDev=" << maxExitDev << "@(" << ex << "," << ey << ")"
                      << " maxExitRhoDev=" << maxExitRhoDev << "@(" << rx << "," << ry << ")\n";
        }
    }
}

void runGpuSdfParityCheck(const wt::VulkanContext& ctx) {
    const uint32_t W = 256, H = 128;
    const uint32_t n = W * H;

    auto compareGeometry = [&](const char* tag, const wt::SdfGrid& cpuGrid, const wt::LbmSolver& solver) {
        std::vector<float> gpuSdf, gpuLinkQ;
        std::vector<uint32_t> gpuMask;
        solver.readbackGeometry(gpuSdf, gpuMask, gpuLinkQ);

        const auto& cpuMask = cpuGrid.solidMask();
        const auto& cpuLinkQ = cpuGrid.linkQ();
        WT_CHECK(gpuMask.size() == n);
        WT_CHECK(gpuLinkQ.size() == 8 * n);

        size_t maskMismatches = 0;
        size_t cpuSolidCount = 0, gpuSolidCount = 0;
        float maxLinkQDiff = 0.0f;
        size_t linkQCount = 0;
        for (uint32_t idx = 0; idx < n; ++idx) {
            const bool cpuSolid = (cpuMask[idx] == 1u);
            const bool gpuSolid = (gpuMask[idx] == 1u);
            if (cpuSolid) ++cpuSolidCount;
            if (gpuSolid) ++gpuSolidCount;
            if (cpuSolid != gpuSolid) {
                if (maskMismatches < 8) {
                    std::cerr << "    mismatch idx=(" << (idx % W) << "," << (idx / W)
                              << ") cpuMask=" << cpuMask[idx] << " gpuMask=" << gpuMask[idx]
                              << " cpuSdf=" << cpuGrid.sdf()[idx] << " gpuSdf=" << gpuSdf[idx] << "\n";
                }
                ++maskMismatches;
            }
        }
        std::cout << "    cpuSolid=" << cpuSolidCount << " gpuSolid=" << gpuSolidCount << "\n";
        for (uint32_t dir = 0; dir < 8; ++dir) {
            for (uint32_t idx = 0; idx < n; ++idx) {
                const size_t qIdx = static_cast<size_t>(dir) * n + idx;
                const float cq = cpuLinkQ[qIdx];
                const float gq = gpuLinkQ[qIdx];
                if (cq >= 0.0f || gq >= 0.0f) {
                    const float diff = std::abs(cq - gq);
                    maxLinkQDiff = std::max(maxLinkQDiff, diff);
                    ++linkQCount;
                }
            }
        }
        std::cout << "  SDF parity [" << tag << "]: maskMismatches=" << maskMismatches
                  << " linkCount=" << linkQCount << " maxLinkQDiff=" << maxLinkQDiff << "\n";
        if (maskMismatches != 0 || !(maxLinkQDiff <= 1e-5f)) {
            std::cerr << "FAIL: GPU SDF vs CPU linkQ parity failed for " << tag << "\n";
            std::exit(1);
        }
    };

    std::cout << "\n=== Case: GPU SDF vs CPU linkQ Parity (<= 1e-5) ===\n";
    wt::LbmSolver solver(ctx, W, H);
    wt::SimulationSettings settings;
    settings.setSpeedMetersPerSecond(50.0f);
    settings.reynoldsNumber = 2000.0f;

    // 1. Airfoil polygon parity
    wt::AirfoilSpec spec;
    spec.code = "2412";
    spec.chord = 80.0f;
    spec.aoaDegrees = 8.0f;
    spec.center = {100.0f, 64.0f};
    auto res = wt::AirfoilGenerator::generate(spec);
    WT_CHECK(res.valid);

    wt::SdfGrid cpuGrid(W, H);
    WT_CHECK(cpuGrid.setAirfoilPolygon(res.polygon));
    solver.queuePolygonGeometry(res.polygon, true);
    solver.resetFlow(settings, spec.chord, true);
    compareGeometry("Airfoil NACA 2412", cpuGrid, solver);

    // 2. Cylinder parity
    cpuGrid.setCylinder({128.0f, 64.0f}, 18.0f);
    solver.queueCylinderGeometry({128.0f, 64.0f}, 18.0f, false);
    solver.resetFlow(settings, 36.0f, true);
    compareGeometry("Cylinder r=18", cpuGrid, solver);

    // 3. Brush + Eraser stroke parity
    std::vector<wt::SdfStroke> strokes(2);
    strokes[0].p0 = {170.0f, 48.0f};
    strokes[0].p1 = {190.0f, 80.0f};
    strokes[0].radius = 7.5f;
    strokes[0].erase = 0u;
    strokes[1].p0 = {180.0f, 64.0f};
    strokes[1].p1 = {185.0f, 64.0f};
    strokes[1].radius = 4.0f;
    strokes[1].erase = 1u;

    WT_CHECK(cpuGrid.applyStroke(strokes[0].p0, strokes[0].p1, strokes[0].radius, false));
    WT_CHECK(cpuGrid.applyStroke(strokes[1].p0, strokes[1].p1, strokes[1].radius, true));
    solver.queueBrushStrokes(strokes, true);
    settings.substepsPerFrame = 1;
    VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
    solver.recordStep(cmd, 0, settings, 36.0f);
    ctx.endSingleTimeCommands(cmd);
    compareGeometry("Brush+Eraser strokes", cpuGrid, solver);
}

void runAaStepParityCheck(const wt::VulkanContext& ctx) {
    const uint32_t W = 128, H = 64;
    wt::SdfGrid emptyGrid(W, H);
    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(emptyGrid);

    wt::SimulationSettings settings;
    settings.validationMode = true;
    settings.boundaryMode = 0u;
    settings.inletUx = 0.045f;
    settings.reynoldsNumber = 5000.0f;
    settings.substepsPerFrame = 1;
    solver.resetFlow(settings, 40.0f, true);
    WT_CHECK(solver.stepParity() == 0u);

    auto checkUniform = [&](uint32_t expectedParity) {
        WT_CHECK(solver.stepParity() == expectedParity);
        std::vector<float> pops;
        solver.readbackPopulations(pops);
        FlowStats stAll = analyzePopulations(pops, emptyGrid);
        WT_CHECK(stAll.nanCount == 0);

        // At x=0 and x=W-1, AA-pattern incoming boundary links are reconstructed at bcPreCollision
        // of the following step; verify exact uniform freestream across all interior cells [1, W-2].
        constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
        constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
        const uint32_t n = W * H;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 1; x + 1 < W; ++x) {
                const uint32_t idx = y * W + x;
                float r = 0.0f, jx = 0.0f, jy = 0.0f;
                for (int i = 0; i < 9; ++i) {
                    const float fi = pops[static_cast<size_t>(i) * n + idx];
                    r += fi;
                    jx += static_cast<float>(cx[i]) * fi;
                    jy += static_cast<float>(cy[i]) * fi;
                }
                const float spd = std::hypot(jx, jy) / r;
                WT_CHECK(std::abs(r - 1.0f) < 1e-4f);
                WT_CHECK(std::abs(spd - settings.inletUx) < 1e-4f);
            }
        }
    };

    // Odd step (stepCount = 1, stepParity = 1)
    solver.stepHeadless(1, settings, 40.0f);
    checkUniform(1u);

    // Even step (stepCount = 2, stepParity = 0)
    solver.stepHeadless(1, settings, 40.0f);
    checkUniform(0u);

    // Odd again (stepCount = 5, stepParity = 1)
    solver.stepHeadless(3, settings, 40.0f);
    checkUniform(1u);

    std::cout << "\n=== Case: AA-Pattern Even/Odd Step Parity ===\n"
              << "  Odd/Even canonical readback verified cleanly (totalSteps=" << solver.totalSteps() << ").\n";
}

void runWallModelAndCpCheck(const wt::VulkanContext& ctx) {
    const uint32_t W = 512, H = 256;
    wt::AirfoilSpec spec;
    spec.code = "2412";
    spec.chord = 100.0f;
    spec.aoaDegrees = 5.0f;
    spec.center = {140.0f, 128.0f};
    auto res = wt::AirfoilGenerator::generate(spec);
    WT_CHECK(res.valid);

    wt::SdfGrid grid(W, H);
    WT_CHECK(grid.setAirfoilPolygon(res.polygon));

    wt::LbmSolver solver(ctx, W, H);
    solver.queuePolygonGeometry(res.polygon, true);

    wt::SimulationSettings settings;
    settings.validationMode = false;
    settings.turbulenceModel = wt::TurbulenceModel::WaleWallFunc;
    settings.boundaryMode = 0u;
    settings.inletUx = 0.050f;
    settings.reynoldsNumber = 1000000.0f; // Re = 1e6 stability gate
    settings.substepsPerFrame = 25;
    settings.refCenterX = spec.center.x;
    settings.refCenterY = spec.center.y;
    settings.aoaRadians = spec.aoaDegrees * (3.1415926535f / 180.0f);
    settings.hasAirfoilBounds = true;
    float minX = 1e9f, maxX = -1e9f, minY = 1e9f, maxY = -1e9f;
    for (const auto& p : res.polygon) {
        minX = std::min(minX, p.x);
        maxX = std::max(maxX, p.x);
        minY = std::min(minY, p.y);
        maxY = std::max(maxY, p.y);
    }
    settings.chordMinX = minX;
    settings.chordMaxX = maxX;
    settings.chordMinY = minY;
    settings.chordMaxY = maxY;

    solver.resetFlow(settings, spec.chord, true);
    for (int f = 0; f < 100; ++f) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, f & 1, settings, spec.chord);
        ctx.endSingleTimeCommands(cmd);
    }
    ctx.waitIdle();

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    FlowStats st = analyzePopulations(pops, grid);
    WT_CHECK(st.nanCount == 0);

    const float gpuMs = solver.readGpuSubstepsMsForFrame(0);
    const float gpuMlups = solver.readGpuMlupsForFrame(0);
    const auto cpBins = solver.readCpProfileForFrame(0);
    uint32_t validUpper = 0, validLower = 0;
    float minCpUpper = 1e9f;
    for (const auto& bin : cpBins) {
        if (bin.hasUpper) {
            ++validUpper;
            minCpUpper = std::min(minCpUpper, bin.cpUpper);
        }
        if (bin.hasLower) {
            ++validLower;
        }
    }
    std::cout << "\n=== Case: Re=1e6 WALE+WallFunc + Cp Profile + VkQueryPool ===\n"
              << "  NaNs=" << st.nanCount << " gpuSubstepsMs=" << gpuMs << " MLUPS=" << gpuMlups
              << " CpBins(U/L)=" << validUpper << "/" << validLower << " minCpUpper=" << minCpUpper << "\n";
    WT_CHECK(gpuMs > 0.0f && gpuMlups > 0.0f);
    WT_CHECK(validUpper >= 16 && validLower >= 16);
    WT_CHECK(minCpUpper < -0.30f);
}

void runHighTurbulenceOutletCheck(const wt::VulkanContext& ctx, const char* label,
                                  float D, float speedMps, float re, int totalBatches) {
    const uint32_t W = 512, H = 256;
    wt::SdfGrid grid(W, H);
    grid.setCylinder({0.35f * W, 0.502f * H}, D * 0.5f);

    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.validationMode = false;
    settings.turbulenceModel = wt::TurbulenceModel::Wale;
    settings.boundaryMode = 0u;
    settings.setSpeedMetersPerSecond(speedMps);
    settings.reynoldsNumber = re;
    settings.substepsPerFrame = 50;
    settings.refCenterX = 0.35f * W;
    settings.refCenterY = 0.502f * H;
    solver.resetFlow(settings, D, true);

    float initialMass = 0.0f;
    float maxRelMassDrift = 0.0f;
    const float qDyn = 0.5f * settings.inletUx * settings.inletUx * D;
    double cdTailSum = 0.0;
    int cdTailCount = 0;

    for (int b = 0; b < totalBatches; ++b) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, D);
        ctx.endSingleTimeCommands(cmd);

        const float totalMass = solver.readTotalMassForFrame(0);
        if (b == 0 && totalMass > 0.0f) {
            initialMass = totalMass;
        } else if (initialMass > 0.0f) {
            maxRelMassDrift = std::max(maxRelMassDrift, std::abs(totalMass - initialMass) / initialMass);
        }
        if (b >= (totalBatches * 3) / 4) {
            const glm::vec2 f = solver.readForceForFrame(0);
            cdTailSum += static_cast<double>(f.x / qDyn);
            ++cdTailCount;
        }
    }

    std::vector<float> pops;
    solver.readbackPopulations(pops);
    const FlowStats st = analyzePopulations(pops, grid);

    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    const uint32_t n = W * H;
    float minExitUx = 1e9f;
    float maxExitRhoDev = 0.0f;
    for (uint32_t y = 0; y < H; ++y) {
        const uint32_t idx = y * W + (W - 2u);
        float r = 0.0f, jx = 0.0f;
        for (int i = 0; i < 9; ++i) {
            const float fi = pops[static_cast<size_t>(i) * n + idx];
            r += fi;
            jx += static_cast<float>(cx[i]) * fi;
        }
        const float ux = jx / std::max(r, 1e-4f);
        minExitUx = std::min(minExitUx, ux);
        maxExitRhoDev = std::max(maxExitRhoDev, std::abs(r - 1.0f));
    }
    const double cdMeanTail = cdTailSum / std::max(cdTailCount, 1);

    std::cout << "\n=== Case: " << label << " ===\n"
              << "  NaNs=" << st.nanCount
              << " maxMassDrift=" << maxRelMassDrift
              << " meanCD_tail=" << cdMeanTail
              << " minExitUx=" << minExitUx
              << " maxExit|rho-1|=" << maxExitRhoDev << "\n";

    WT_CHECK(st.nanCount == 0);
    WT_CHECK(maxRelMassDrift < 0.005f);
    WT_CHECK(cdMeanTail > 0.4);
    WT_CHECK(minExitUx > 0.0f);
    WT_CHECK(maxExitRhoDev < 0.03f);
}

} // namespace

int main() {
    if (!glfwInit()) {
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    GLFWwindow* win = glfwCreateWindow(64, 64, "headless", nullptr, nullptr);
    if (!win) {
        glfwTerminate();
        return 1;
    }

    {
        wt::VulkanContext ctx(win, false);
        runGpuSdfParityCheck(ctx);
        runAaStepParityCheck(ctx);
        runWallModelAndCpCheck(ctx);
        runHighTurbulenceOutletCheck(ctx, "High-Turbulence Outlet Check (Cyl D=40 Re=50k, 20k steps)",
                                     40.0f, 150.0f, 50000.0f, 400);
        runHighTurbulenceOutletCheck(ctx, "High-Blockage Outlet Check (Cyl D=70 Re=200k 200m/s, 30k steps)",
                                     70.0f, 200.0f, 200000.0f, 600);
        runCase(ctx, "Baseline NACA 2412", "2412", 6.0f, 0.050f, 2000.0f, 250, 20);
        runCase(ctx, "Default NACA 2412 AoA=5 Re=2000", "2412", 5.0f, 0.03639f, 2000.0f, 150, 30);
        runCase(ctx, "Symmetric NACA 0012", "0012", 0.0f, 0.050f, 2000.0f, 200, 20);
        runCase(ctx, "High Re 20000", "2412", 6.0f, 0.050f, 20000.0f, 150, 20);
        runCase(ctx, "Ultra High Re 200000", "2412", 6.0f, 0.050f, 200000.0f, 150, 20);
        runCase(ctx, "Max Incompressible Ma=0.1 u0=0.0577 AoA=12", "2412", 12.0f, 0.0577f, 50000.0f, 150, 30);
        runCircleCase(ctx);
        runSmallCircleRippleCheck(ctx);
        runNozzleExitCase(ctx);
    }

    glfwDestroyWindow(win);
    glfwTerminate();
    std::cout << "\nAll GPU LBM stability tests passed with 0 NaNs!\n";
    return 0;
}
