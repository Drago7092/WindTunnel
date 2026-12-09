#include "ui/OverlayUI.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace wt {

namespace {

void checkVkResult(VkResult err) {
    if (err != VK_SUCCESS) {
        wt::vkCheck(err, "ImGui_ImplVulkan");
    }
}

} // namespace

OverlayUI::OverlayUI(GLFWwindow* window, const VulkanContext& context, const Swapchain& swapchain)
    : ctx_(context) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();

    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;

    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding = 4.0f;
    style.GrabRounding = 4.0f;
    style.WindowBorderSize = 1.0f;

    ImGui_ImplGlfw_InitForVulkan(window, true);

    ImGui_ImplVulkan_InitInfo initInfo{};
    initInfo.Instance = ctx_.instance();
    initInfo.PhysicalDevice = ctx_.physicalDevice();
    initInfo.Device = ctx_.device();
    initInfo.QueueFamily = ctx_.queueFamilies().graphics;
    initInfo.Queue = ctx_.graphicsQueue();
    initInfo.DescriptorPool = ctx_.imguiDescriptorPool();
    initInfo.RenderPass = swapchain.renderPass();
    initInfo.Subpass = 0;
    initInfo.MinImageCount = swapchain.imageCount();
    initInfo.ImageCount = swapchain.imageCount();
    initInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    initInfo.CheckVkResultFn = checkVkResult;

    ImGui_ImplVulkan_Init(&initInfo);
}

OverlayUI::~OverlayUI() {
    ctx_.waitIdle();
    ImGui_ImplVulkan_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
}

void OverlayUI::pushTelemetry(const TelemetrySnapshot& sample) {
    if (clHistory_.size() >= kHistorySize) {
        clHistory_.pop_front();
        cdHistory_.pop_front();
        clRawHistory_.pop_front();
        cdRawHistory_.pop_front();
        ldHistory_.pop_front();
        xAxis_.pop_front();
    }
    clHistory_.push_back(sample.cl);
    cdHistory_.push_back(sample.cd);
    clRawHistory_.push_back(sample.clRaw);
    cdRawHistory_.push_back(sample.cdRaw);
    ldHistory_.push_back(sample.lOverD);
    xAxis_.push_back(static_cast<float>(sampleCounter_++));
}

void OverlayUI::clearTelemetry() {
    clHistory_.clear();
    cdHistory_.clear();
    clRawHistory_.clear();
    cdRawHistory_.clear();
    ldHistory_.clear();
    xAxis_.clear();
    sampleCounter_ = 0;
}

bool OverlayUI::wantsMouseCapture() const {
    return ImGui::GetIO().WantCaptureMouse;
}

UIActions OverlayUI::draw(UIState& uiState, SimulationSettings& simSettings,
                          const TelemetrySnapshot& current, const ProbeReadout& probe,
                          uint32_t gridW, uint32_t gridH) {
    UIActions actions;

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    // Left Control Panel
    ImGui::SetNextWindowPos(ImVec2(14.0f, 14.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(340.0f, 700.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Wind Tunnel Controls", nullptr, ImGuiWindowFlags_NoCollapse);

    if (ImGui::CollapsingHeader("NACA Airfoil Generator", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool modified = false;
        modified |= ImGui::InputText("NACA Code", uiState.nacaCode, sizeof(uiState.nacaCode));
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("4-digit (e.g. 0012, 2412, 4415) or 5-digit (e.g. 23015, 23112)");
        }
        modified |= ImGui::SliderFloat("AoA (deg)", &uiState.aoaDegrees, -25.0f, 25.0f, "%.1f");
        modified |= ImGui::SliderFloat("Chord (% W)", &uiState.chordRatio, 0.05f, 0.40f, "%.2f");
        modified |= ImGui::SliderFloat("Center X", &uiState.centerXRatio, 0.15f, 0.60f, "%.2f");
        modified |= ImGui::SliderFloat("Center Y", &uiState.centerYRatio, 0.20f, 0.80f, "%.2f");

        if (modified) {
            actions.placeAirfoil = true;
        }
        if (!uiState.airfoilError.empty()) {
            ImGui::TextColored(ImVec4(1.0f, 0.35f, 0.35f, 1.0f), "%s", uiState.airfoilError.c_str());
        }
    }

    if (ImGui::CollapsingHeader("Draw Tools (Freehand SDF)", ImGuiTreeNodeFlags_DefaultOpen)) {
        int mode = static_cast<int>(uiState.drawMode);
        ImGui::RadioButton("Off", &mode, 0); ImGui::SameLine();
        ImGui::RadioButton("Brush", &mode, 1); ImGui::SameLine();
        ImGui::RadioButton("Eraser", &mode, 2); ImGui::SameLine();
        ImGui::RadioButton("Probe", &mode, 3);
        uiState.drawMode = static_cast<DrawToolMode>(mode);

        ImGui::SliderFloat("Brush Radius", &uiState.brushRadius, 2.0f, 40.0f, "%.1f px");
        if (ImGui::Button("Clear Domain", ImVec2(-1.0f, 0.0f))) {
            actions.clearDomain = true;
        }
        if (ImGui::Button("Reset to Original State", ImVec2(-1.0f, 0.0f))) {
            actions.resetAll = true;
        }
        if (probe.active) {
            ImGui::Separator();
            ImGui::Text("Probe (%d, %d): %.2f m/s | %+.1f Pa (Cp %+.3f)",
                        probe.gridX, probe.gridY, probe.speedMps, probe.pressurePa, probe.cp);
        }
    }

    if (ImGui::CollapsingHeader("Flow", ImGuiTreeNodeFlags_DefaultOpen)) {
        float speedMps = simSettings.speedMetersPerSecond();
        if (ImGui::SliderFloat("Inlet Speed", &speedMps,
                               SimulationSettings::kMinSpeedMps,
                               SimulationSettings::kMaxSpeedMps, "%.1f m/s")) {
            simSettings.setSpeedMetersPerSecond(speedMps);
        }
        ImGui::SliderFloat("Reynolds Re", &simSettings.reynoldsNumber, 100.0f, 1000000.0f, "%.0f",
                           ImGuiSliderFlags_Logarithmic);
    }

    if (ImGui::CollapsingHeader("Simulation", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button(simSettings.paused ? "Play" : "Pause", ImVec2(150.0f, 0.0f))) {
            simSettings.paused = !simSettings.paused;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset Flow", ImVec2(-1.0f, 0.0f))) {
            actions.resetFlow = true;
        }

        ImGui::SliderInt("Sub-steps / Frame", &simSettings.substepsPerFrame, 10, 50);
        ImGui::SliderFloat("Force Smoothing", &simSettings.forceEmaAlpha, 0.02f, 1.0f, "%.2f");
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("EMA filter alpha on CL/CD (lower = smoother, 1.0 = unsmoothed raw)");
        }

        constexpr std::array<const char*, 4> kPresets = {
            "512 x 256",
            "1024 x 512",
            "1536 x 768",
            "1920 x 1080"
        };
        if (ImGui::Combo("Lattice Grid", &uiState.gridPresetIndex, kPresets.data(),
                         static_cast<int>(kPresets.size()))) {
            actions.resizeGrid = true;
        }
        ImGui::TextDisabled("Active: %u x %u  |  tau_nu: %.4f  |  nu: %.5f",
                            gridW, gridH, current.tauNu, current.nu);
    }

    if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
        int vis = static_cast<int>(simSettings.visMode);
        ImGui::RadioButton("Velocity |u|", &vis, 0);
        ImGui::RadioButton("Vorticity (curl u)", &vis, 1);
        ImGui::RadioButton("Pressure (delta_rho)", &vis, 2);
        ImGui::RadioButton("Smoke Tracers", &vis, 3);
        simSettings.visMode = static_cast<VisualizationMode>(vis);

        ImGui::SliderFloat("Color Scale", &simSettings.colorScale, 0.4f, 4.0f, "%.2f");
    }

    ImGui::End();

    // Right Telemetry Window (anchored to right edge of viewport)
    const float displayW = std::max(ImGui::GetIO().DisplaySize.x, 800.0f);
    ImGui::SetNextWindowPos(ImVec2(displayW - 384.0f, 14.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(370.0f, 580.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Live Aerodynamic Telemetry", nullptr, ImGuiWindowFlags_NoCollapse);

    ImGui::Text("CL:   %+.4f", current.cl); ImGui::SameLine(135.0f);
    ImGui::Text("CD:   %+.4f", current.cd); ImGui::SameLine(260.0f);
    ImGui::Text("L/D: %+.2f", current.lOverD);

    ImGui::Text("Speed: %.1f m/s", current.speedMps); ImGui::SameLine(135.0f);
    ImGui::Text("Ma: %.3f", current.mach); ImGui::SameLine(260.0f);
    ImGui::Text("FPS: %.0f", current.fps);

    if (ImGui::Button("Clear Plots")) {
        actions.resetTelemetry = true;
    }
    ImGui::SameLine();
    ImGui::Checkbox("Show Raw Signal", &uiState.showRawForces);

    if (ImGui::CollapsingHeader("Advanced Telemetry")) {
        ImGui::Text("Lattice u0: %.4f", current.latticeUx);
        ImGui::SameLine(185.0f);
        ImGui::Text("Lattice Ma: %.3f", current.latticeMach);

        ImGui::Text("MLUPS: %.1f", current.mlups);
        ImGui::SameLine(185.0f);
        ImGui::Text("Steps: %llu", static_cast<unsigned long long>(current.totalSteps));

        ImGui::Text("nu: %.5f", current.nu);
        ImGui::SameLine(185.0f);
        ImGui::Text("tau_nu: %.4f", current.tauNu);
    }

    std::vector<float> xs(xAxis_.begin(), xAxis_.end());
    std::vector<float> cls(clHistory_.begin(), clHistory_.end());
    std::vector<float> cds(cdHistory_.begin(), cdHistory_.end());
    std::vector<float> clRaw(clRawHistory_.begin(), clRawHistory_.end());
    std::vector<float> cdRaw(cdRawHistory_.begin(), cdRawHistory_.end());
    std::vector<float> lds(ldHistory_.begin(), ldHistory_.end());

    const double xMin = xs.empty() ? 0.0 : static_cast<double>(xs.front());
    const double xMax = xs.empty() ? 100.0 : static_cast<double>(std::max(xs.back(), xs.front() + 10.0f));

    if (ImPlot::BeginPlot("Force Coefficients (CL, CD)", ImVec2(-1.0f, 200.0f))) {
        ImPlot::SetupAxes("Frame", "Coeff", ImPlotAxisFlags_None, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisLimits(ImAxis_X1, xMin, xMax, ImPlotCond_Always);
        if (!xs.empty()) {
            if (uiState.showRawForces) {
                ImPlot::SetNextLineStyle(ImVec4(0.35f, 0.70f, 1.0f, 0.30f), 1.0f);
                ImPlot::PlotLine("CL (raw)", xs.data(), clRaw.data(), static_cast<int>(xs.size()));
                ImPlot::SetNextLineStyle(ImVec4(1.0f, 0.55f, 0.30f, 0.30f), 1.0f);
                ImPlot::PlotLine("CD (raw)", xs.data(), cdRaw.data(), static_cast<int>(xs.size()));
            }
            ImPlot::PlotLine("CL", xs.data(), cls.data(), static_cast<int>(xs.size()));
            ImPlot::PlotLine("CD", xs.data(), cds.data(), static_cast<int>(xs.size()));
        }
        ImPlot::EndPlot();
    }

    if (ImPlot::BeginPlot("Aerodynamic Efficiency (L/D)", ImVec2(-1.0f, 180.0f))) {
        ImPlot::SetupAxes("Frame", "L/D", ImPlotAxisFlags_None, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisLimits(ImAxis_X1, xMin, xMax, ImPlotCond_Always);
        if (!xs.empty()) {
            ImPlot::PlotLine("L/D", xs.data(), lds.data(), static_cast<int>(xs.size()));
        }
        ImPlot::EndPlot();
    }

    ImGui::End();

    if (probe.active) {
        ImGui::BeginTooltip();
        ImGui::Text("Flow Probe (%d, %d)", probe.gridX, probe.gridY);
        ImGui::Separator();
        ImGui::Text("Speed:    %.2f m/s", probe.speedMps);
        ImGui::Text("Velocity: (%+.1f, %+.1f) m/s", probe.uxMps, probe.uyMps);
        ImGui::Text("Pressure: %+.1f Pa  (Cp: %+.3f)", probe.pressurePa, probe.cp);
        ImGui::TextDisabled("delta_rho: %+.5f", probe.deltaRho);
        ImGui::EndTooltip();
    }

    ImGui::Render();
    return actions;
}

void OverlayUI::render(VkCommandBuffer cmd) {
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
}

} // namespace wt
