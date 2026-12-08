#pragma once

#include "geometry/AirfoilGenerator.hpp"
#include "sim/LbmParams.hpp"
#include "vulkan/Swapchain.hpp"
#include "vulkan/VulkanContext.hpp"

#include <array>
#include <deque>
#include <string>

struct GLFWwindow;

namespace wt {

struct UIState {
    // NACA Airfoil Generator (live updates always active)
    char nacaCode[16] = "2412";
    float aoaDegrees = 5.0f;
    float chordRatio = 0.18f; // Fraction of grid width
    float centerXRatio = 0.40f;
    float centerYRatio = 0.50f;
    std::string airfoilError;

    // Telemetry Display
    bool showRawForces = false;

    // Draw Tools
    DrawToolMode drawMode = DrawToolMode::None;
    float brushRadius = 10.0f;

    // Grid Resolution
    int gridPresetIndex = 1; // 0: 512x256, 1: 1024x512, 2: 1536x768, 3: 1920x1080
};

struct UIActions {
    bool placeAirfoil = false;
    bool clearDomain = false;
    bool resetAll = false;
    bool resetFlow = false;
    bool resetTelemetry = false;
    bool resizeGrid = false;
};

struct ProbeReadout {
    bool active = false;
    int gridX = 0;
    int gridY = 0;
    float speedMps = 0.0f;
    float uxMps = 0.0f;
    float uyMps = 0.0f;
    float pressurePa = 0.0f;
    float cp = 0.0f;
    float deltaRho = 0.0f;
};

struct TelemetrySnapshot {
    float cl = 0.0f;
    float cd = 0.0f;
    float clRaw = 0.0f;
    float cdRaw = 0.0f;
    float lOverD = 0.0f;
    float speedMps = 0.0f;
    float mach = 0.0f;
    float latticeUx = 0.0f;
    float latticeMach = 0.0f;
    float nu = 0.0f;
    float tauNu = 0.5f;
    float fps = 0.0f;
    float mlups = 0.0f;
    uint64_t totalSteps = 0;
};

class OverlayUI {
public:
    static constexpr size_t kHistorySize = 360;

    OverlayUI(GLFWwindow* window, const VulkanContext& context, const Swapchain& swapchain);
    ~OverlayUI();

    OverlayUI(const OverlayUI&) = delete;
    OverlayUI& operator=(const OverlayUI&) = delete;

    void pushTelemetry(const TelemetrySnapshot& sample);
    void clearTelemetry();

    UIActions draw(UIState& uiState, SimulationSettings& simSettings,
                   const TelemetrySnapshot& current, const ProbeReadout& probe,
                   uint32_t gridW, uint32_t gridH);
    void render(VkCommandBuffer cmd);

    bool wantsMouseCapture() const;

private:
    const VulkanContext& ctx_;
    std::deque<float> clHistory_;
    std::deque<float> cdHistory_;
    std::deque<float> clRawHistory_;
    std::deque<float> cdRawHistory_;
    std::deque<float> ldHistory_;
    std::deque<float> xAxis_;
    uint64_t sampleCounter_ = 0;
};

} // namespace wt
