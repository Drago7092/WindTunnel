#pragma once

#include "geometry/AirfoilGenerator.hpp"
#include "sim/LbmParams.hpp"
#include "vulkan/Swapchain.hpp"
#include "vulkan/VulkanContext.hpp"

#include <array>
#include <deque>
#include <string>
#include <vector>

struct GLFWwindow;

namespace wt {

struct UIState {
    // Airfoil Generator (NACA or Selig/Lednicer .dat)
    char nacaCode[16] = "2412";
    char datFilePath[512] = "";
    bool useDatAirfoil = false;
    std::string loadedDatName;
    std::vector<glm::vec2> loadedUnitDatPolygon;

    float aoaDegrees = 5.0f;
    float chordRatio = 0.18f; // Fraction of grid width
    float centerXRatio = 0.40f;
    float centerYRatio = 0.50f;
    std::string airfoilError;

    // Telemetry Display
    bool showRawForces = false;
    bool invertCpAxis = true;

    // Draw Tools
    DrawToolMode drawMode = DrawToolMode::None;
    float brushRadius = 10.0f;

    // Grid Resolution
    int gridPresetIndex = 1; // 0: 512x256, 1: 1024x512, 2: 1536x768, 3: 1920x1080
};

struct UIActions {
    bool placeAirfoil = false;
    bool loadDatFile = false;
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
    float cm = 0.0f;
    float clRaw = 0.0f;
    float cdRaw = 0.0f;
    float lOverD = 0.0f;
    float strouhal = 0.0f;
    float blockageRatio = 0.0f;
    float speedMps = 0.0f;
    float mach = 0.0f;
    float reynolds = 2000.0f;
    float latticeUx = 0.0f;
    float latticeMach = 0.0f;
    float nu = 0.0f;
    float tauNu = 0.5f;
    float massDrift = 0.0f;
    float fps = 0.0f;
    float mlups = 0.0f;
    float gpuSubstepsMs = 0.0f;
    float gpuMsPerSubstep = 0.0f;
    float gpuMlups = 0.0f;
    uint64_t totalSteps = 0;
    bool hasCpProfile = false;
    std::array<CpBinSample, kCpProfileBins> cpProfile{};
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
