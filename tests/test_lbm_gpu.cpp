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

    // Verify 1-pixel Flow Probe readback at inlet (x=4, y=H/2)
    {
        VkCommandBuffer cmd = ctx.beginSingleTimeCommands();
        solver.recordProbeReadback(cmd, 0, 4, static_cast<int>(H / 2));
        ctx.endSingleTimeCommands(cmd);
        glm::vec4 probe = solver.readProbeForFrame(0);
        assert(std::abs(probe.x - u0) < 0.02f * u0 + 0.005f);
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
        runCase(ctx, "Symmetric NACA 0012", "0012", 0.0f, 0.08f, 2000.0f, 200, 20);
        runCase(ctx, "High Re 20000", "2412", 6.0f, 0.08f, 20000.0f, 150, 20);
        runCase(ctx, "Ultra High Re 200000", "2412", 6.0f, 0.08f, 200000.0f, 150, 20);
        runCase(ctx, "High Speed u0=0.16", "2412", 6.0f, 0.16f, 5000.0f, 150, 20);
        runCase(ctx, "Max Speed u0=0.22 AoA=12", "2412", 12.0f, 0.22f, 50000.0f, 150, 20);
    }

    glfwDestroyWindow(win);
    glfwTerminate();
    std::cout << "\nAll GPU LBM stability tests passed with 0 NaNs!\n";
    return 0;
}
