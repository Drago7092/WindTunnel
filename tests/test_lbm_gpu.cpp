#include "geometry/AirfoilGenerator.hpp"
#include "geometry/SdfGrid.hpp"
#include "sim/LbmSolver.hpp"
#include "vulkan/VulkanContext.hpp"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

namespace {

struct FlowStats {
    float minRho = 1e9f;
    float maxRho = -1e9f;
    float maxSpeed = 0.0f;
    uint32_t nanCount = 0;
};

FlowStats analyzePopulations(const std::vector<float>& f, const wt::SdfGrid& grid) {
    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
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
        stats.minRho = std::min(stats.minRho, rho);
        stats.maxRho = std::max(stats.maxRho, rho);
        float speed = std::hypot(jx, jy) / std::max(rho, 1e-4f);
        stats.maxSpeed = std::max(stats.maxSpeed, speed);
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
    assert(res.valid);

    grid.setAirfoilPolygon(res.polygon);
    wt::LbmSolver solver(ctx, W, H);
    solver.uploadGeometry(grid);

    wt::SimulationSettings settings;
    settings.inletUx = u0;
    settings.reynoldsNumber = re;
    settings.substepsPerFrame = substeps;
    solver.resetFlow(settings, spec.chord, true);

    std::cout << "\n=== Case: " << label << " (NACA " << code
              << ", AoA=" << aoa << ", u0=" << u0 << ", Re=" << re
              << ", tau=" << settings.computeTauNu(spec.chord) << ") ===\n";

    float clMin = 1e9f, clMax = -1e9f;
    float cdMin = 1e9f, cdMax = -1e9f;
    const float qDyn = 0.5f * u0 * u0 * spec.chord;

    for (int frame = 0; frame < totalFrames; ++frame) {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordStep(cmd, 0, settings, spec.chord);
        ctx.endSingleTimeCommands(cmd);

        glm::vec2 f = solver.readForceForFrame(0);
        float cd = f.x / qDyn;
        float cl = f.y / qDyn;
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
                      << " rho=[" << st.minRho << "," << st.maxRho << "]"
                      << " max|u|=" << st.maxSpeed
                      << " NaNs=" << st.nanCount << "\n";
            assert(st.nanCount == 0);
            assert(st.minRho > 0.5f && st.maxRho < 1.5f);
            assert(st.maxSpeed < 0.65f);
        }
    }
    std::cout << "  Second-half range: CL=[" << clMin << ", " << clMax
              << "] span=" << (clMax - clMin)
              << " | CD=[" << cdMin << ", " << cdMax << "]\n";
    assert(cdMin > 0.0f);
    if (std::string(code) == "0012" && aoa == 0.0f) {
        assert(std::abs(clMin) < 0.01f && std::abs(clMax) < 0.01f);
    }
    if (std::string(code) == "2412" && aoa > 0.0f) {
        assert(clMax > 0.2f);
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
                      << " rho=[" << st.minRho << "," << st.maxRho << "]"
                      << " max|u|=" << st.maxSpeed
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
            assert(st.nanCount == 0);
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
    assert(st.nanCount == 0);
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
    assert(st.nanCount == 0);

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
        runCase(ctx, "Baseline NACA 2412", "2412", 6.0f, 0.08f, 2000.0f, 250, 20);
        runCase(ctx, "Default NACA 2412 AoA=5 Re=2000", "2412", 5.0f, 0.07308f, 2000.0f, 150, 20);
        runCase(ctx, "Symmetric NACA 0012", "0012", 0.0f, 0.08f, 2000.0f, 200, 20);
        runCase(ctx, "High Re 20000", "2412", 6.0f, 0.08f, 20000.0f, 150, 20);
        runCase(ctx, "Ultra High Re 200000", "2412", 6.0f, 0.08f, 200000.0f, 150, 20);
        runCase(ctx, "High Speed u0=0.16", "2412", 6.0f, 0.16f, 5000.0f, 150, 20);
        runCase(ctx, "Max Speed u0=0.22 AoA=12", "2412", 12.0f, 0.22f, 50000.0f, 150, 20);
        runCircleCase(ctx);
        runSmallCircleRippleCheck(ctx);
        runNozzleExitCase(ctx);
    }

    glfwDestroyWindow(win);
    glfwTerminate();
    std::cout << "\nAll GPU LBM stability tests passed with 0 NaNs!\n";
    return 0;
}
