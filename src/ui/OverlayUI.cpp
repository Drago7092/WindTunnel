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

const char* turbulenceModelLabel(uint32_t model) {
    switch (model) {
        case 0: return "Laminar (Exact)";
        case 1: return "WALE LES (Cw=0.325)";
        case 2: return "WALE + Wall Function (High-Re)";
        default: return "Unknown";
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
    ImGui::SetNextWindowSize(ImVec2(350.0f, 760.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Wind Tunnel Controls", nullptr, ImGuiWindowFlags_NoCollapse);

    if (ImGui::CollapsingHeader("Airfoil Geometry (NACA / Selig .dat)", ImGuiTreeNodeFlags_DefaultOpen)) {
        bool modified = false;
        if (ImGui::InputText("NACA Code", uiState.nacaCode, sizeof(uiState.nacaCode))) {
            uiState.useDatAirfoil = false;
            modified = true;
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("4-digit (e.g. 0012, 2412, 4415) or 5-digit (e.g. 23015, 23112)");
        }

        if (uiState.useDatAirfoil && !uiState.loadedDatName.empty()) {
            ImGui::TextColored(ImVec4(0.40f, 0.88f, 1.0f, 1.0f), "Active .dat: %s", uiState.loadedDatName.c_str());
            ImGui::SameLine();
            if (ImGui::SmallButton("Use NACA")) {
                uiState.useDatAirfoil = false;
                modified = true;
            }
        }

        ImGui::InputText(".dat File", uiState.datFilePath, sizeof(uiState.datFilePath));
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Path to Selig/Lednicer .dat file, or drag-and-drop a .dat file onto the window");
        }
        if (ImGui::Button("Import Selig .dat", ImVec2(-1.0f, 0.0f))) {
            actions.loadDatFile = true;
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

    if (ImGui::CollapsingHeader("Flow & Turbulence", ImGuiTreeNodeFlags_DefaultOpen)) {
        float speedMps = simSettings.speedMetersPerSecond();
        if (ImGui::SliderFloat("Inlet Speed", &speedMps,
                               SimulationSettings::kMinSpeedMps,
                               SimulationSettings::kMaxSpeedMps, "%.1f m/s")) {
            simSettings.setSpeedMetersPerSecond(speedMps);
        }
        ImGui::SliderFloat("Reynolds Re", &simSettings.reynoldsNumber, 100.0f, 1000000.0f, "%.0f",
                           ImGuiSliderFlags_Logarithmic);

        constexpr std::array<const char*, 3> kTurbModels = {
            "Laminar (Exact)",
            "WALE LES (Cw=0.325)",
            "WALE + Wall Function (High-Re)"
        };
        if (simSettings.validationMode) {
            ImGui::BeginDisabled();
            int forcedIdx = 0;
            ImGui::Combo("Turbulence", &forcedIdx, kTurbModels.data(), static_cast<int>(kTurbModels.size()));
            ImGui::EndDisabled();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("Disabled in Validation Mode (strictly pure laminar Cumulant/TRT)");
            }
        } else {
            int turbIdx = static_cast<int>(simSettings.turbulenceModel);
            if (ImGui::Combo("Turbulence", &turbIdx, kTurbModels.data(), static_cast<int>(kTurbModels.size()))) {
                simSettings.turbulenceModel = static_cast<TurbulenceModel>(turbIdx);
            }
        }
    }

    if (ImGui::CollapsingHeader("Simulation", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (simSettings.validationMode) {
            ImGui::TextColored(ImVec4(1.0f, 0.80f, 0.25f, 1.0f),
                               "MODE: VALIDATION (Laminar Exact | Sponges OFF)");
        } else {
            ImGui::TextColored(ImVec4(0.40f, 0.92f, 0.58f, 1.0f),
                               "MODE: INTERACTIVE (%s)",
                               turbulenceModelLabel(simSettings.effectiveTurbulenceModel()));
        }

        if (ImGui::Button(simSettings.paused ? "Play" : "Pause", ImVec2(155.0f, 0.0f))) {
            simSettings.paused = !simSettings.paused;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset Flow", ImVec2(-1.0f, 0.0f))) {
            actions.resetFlow = true;
        }

        ImGui::SliderInt("Sub-steps / Frame", &simSettings.substepsPerFrame, 10, 60);
        ImGui::Checkbox("Validation Mode (Laminar/Raw)", &simSettings.validationMode);
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Quantitative mode: disables WALE LES, wall function, boundary sponges, and EMA force smoothing");
        }
        if (simSettings.validationMode) {
            ImGui::BeginDisabled();
            float rawAlpha = 1.0f;
            ImGui::SliderFloat("Force Smoothing", &rawAlpha, 0.02f, 1.0f, "%.2f (Raw)");
            ImGui::EndDisabled();
        } else {
            ImGui::SliderFloat("Force Smoothing", &simSettings.forceEmaAlpha, 0.02f, 1.0f, "%.2f");
            if (ImGui::IsItemHovered()) {
                ImGui::SetTooltip("EMA filter alpha on CL/CD/CM (lower = smoother, 1.0 = unsmoothed raw)");
            }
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
        ImGui::RadioButton("LIC Streamlines", &vis, 4);
        simSettings.visMode = static_cast<VisualizationMode>(vis);

        if (simSettings.visMode == VisualizationMode::LicStreamlines) {
            ImGui::BeginDisabled();
            bool alwaysOn = true;
            ImGui::Checkbox("LIC Streamline Overlay", &alwaysOn);
            ImGui::EndDisabled();
        } else {
            ImGui::Checkbox("LIC Streamline Overlay", &simSettings.licOverlay);
        }
        if (simSettings.isLicEnabled()) {
            ImGui::SliderFloat("LIC Contrast", &simSettings.licContrast, 0.4f, 3.0f, "%.2f");
        }

        ImGui::SliderFloat("Color Scale", &simSettings.colorScale, 0.4f, 4.0f, "%.2f");

        constexpr std::array<const char*, 3> kSeqNames = {"Viridis", "Inferno", "Batlow"};
        int seqIdx = static_cast<int>(simSettings.seqColormap);
        if (ImGui::Combo("Seq. Palette", &seqIdx, kSeqNames.data(), static_cast<int>(kSeqNames.size()))) {
            simSettings.seqColormap = static_cast<SequentialColormap>(seqIdx);
        }

        constexpr std::array<const char*, 2> kDivNames = {"RdBu (Zero-Centered)", "Vik (Zero-Centered)"};
        int divIdx = static_cast<int>(simSettings.divColormap);
        if (ImGui::Combo("Div. Palette", &divIdx, kDivNames.data(), static_cast<int>(kDivNames.size()))) {
            simSettings.divColormap = static_cast<DivergingColormap>(divIdx);
        }
    }

    ImGui::End();

    // Right Telemetry Window (anchored to right edge of viewport)
    const float displayW = std::max(ImGui::GetIO().DisplaySize.x, 800.0f);
    ImGui::SetNextWindowPos(ImVec2(displayW - 404.0f, 14.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(390.0f, 780.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Live Aerodynamic Telemetry", nullptr, ImGuiWindowFlags_NoCollapse);

    if (simSettings.validationMode) {
        ImGui::TextColored(ImVec4(1.0f, 0.80f, 0.25f, 1.0f), "[VALIDATION MODE]");
    } else {
        ImGui::TextColored(ImVec4(0.40f, 0.92f, 0.58f, 1.0f), "[INTERACTIVE: %s]",
                           turbulenceModelLabel(simSettings.effectiveTurbulenceModel()));
    }

    ImGui::Text("CL:   %+.4f", current.cl); ImGui::SameLine(135.0f);
    ImGui::Text("CD:   %+.4f", current.cd); ImGui::SameLine(265.0f);
    ImGui::Text("CM:  %+.4f", current.cm);

    ImGui::Text("L/D:  %+.2f", current.lOverD); ImGui::SameLine(135.0f);
    if (current.strouhal > 0.0f) {
        ImGui::Text("St:   %.3f", current.strouhal);
    } else {
        ImGui::Text("St:   ---");
    }
    ImGui::SameLine(265.0f);
    ImGui::Text("Blk: %.1f%%", current.blockageRatio * 100.0f);

    ImGui::Text("Re:   %.0f", current.reynolds); ImGui::SameLine(135.0f);
    ImGui::Text("Ma:   %.3f", current.mach); ImGui::SameLine(265.0f);
    ImGui::Text("FPS: %.0f", current.fps);

    const float displayedMlups = (current.gpuMlups > 0.0f) ? current.gpuMlups : current.mlups;
    ImGui::Text("MLUPS: %.1f", displayedMlups); ImGui::SameLine(135.0f);
    ImGui::Text("Step: %.3f ms", current.gpuMsPerSubstep); ImGui::SameLine(265.0f);
    ImGui::Text("Frame: %.2f ms", current.gpuSubstepsMs);

    if (ImGui::Button("Clear Plots")) {
        actions.resetTelemetry = true;
    }
    ImGui::SameLine();
    ImGui::Checkbox("Show Raw Signal", &uiState.showRawForces);

    if (ImGui::CollapsingHeader("Advanced Telemetry")) {
        ImGui::Text("Lattice u0: %.4f", current.latticeUx);
        ImGui::SameLine(195.0f);
        ImGui::Text("Ma(lb): %.3f", current.latticeMach);

        ImGui::Text("Speed: %.1f m/s", current.speedMps);
        ImGui::SameLine(195.0f);
        ImGui::Text("tau_nu: %.4f", current.tauNu);

        ImGui::Text("nu: %.5f", current.nu);
        ImGui::SameLine(195.0f);
        ImGui::Text("Steps: %llu", static_cast<unsigned long long>(current.totalSteps));

        ImGui::Text("Wall MLUPS: %.1f", current.mlups);
        ImGui::SameLine(195.0f);
        ImGui::Text("Mass Drift: %+.2e", current.massDrift);
    }

    std::vector<float> xs(xAxis_.begin(), xAxis_.end());
    std::vector<float> cls(clHistory_.begin(), clHistory_.end());
    std::vector<float> cds(cdHistory_.begin(), cdHistory_.end());
    std::vector<float> clRaw(clRawHistory_.begin(), clRawHistory_.end());
    std::vector<float> cdRaw(cdRawHistory_.begin(), cdRawHistory_.end());
    std::vector<float> lds(ldHistory_.begin(), ldHistory_.end());

    const double xMin = xs.empty() ? 0.0 : static_cast<double>(xs.front());
    const double xMax = xs.empty() ? 100.0 : static_cast<double>(std::max(xs.back(), xs.front() + 10.0f));

    if (ImPlot::BeginPlot("Force Coefficients (CL, CD)", ImVec2(-1.0f, 175.0f))) {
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

    if (ImPlot::BeginPlot("Aerodynamic Efficiency (L/D)", ImVec2(-1.0f, 155.0f))) {
        ImPlot::SetupAxes("Frame", "L/D", ImPlotAxisFlags_None, ImPlotAxisFlags_AutoFit);
        ImPlot::SetupAxisLimits(ImAxis_X1, xMin, xMax, ImPlotCond_Always);
        if (!xs.empty()) {
            ImPlot::PlotLine("L/D", xs.data(), lds.data(), static_cast<int>(xs.size()));
        }
        ImPlot::EndPlot();
    }

    ImGui::Checkbox("Invert -Cp Y-Axis (Aerodynamic)", &uiState.invertCpAxis);
    if (ImPlot::BeginPlot("Chordwise Surface Cp(x/c)", ImVec2(-1.0f, 195.0f))) {
        ImPlotAxisFlags yFlags = ImPlotAxisFlags_AutoFit;
        if (uiState.invertCpAxis) {
            yFlags |= ImPlotAxisFlags_Invert;
        }
        ImPlot::SetupAxes("x / c", uiState.invertCpAxis ? "Cp (suction up)" : "Cp", ImPlotAxisFlags_None, yFlags);
        ImPlot::SetupAxisLimits(ImAxis_X1, 0.0, 1.0, ImPlotCond_Always);

        if (current.hasCpProfile) {
            std::vector<float> xUp;
            std::vector<float> cpUp;
            std::vector<float> xLo;
            std::vector<float> cpLo;
            xUp.reserve(kCpProfileBins);
            cpUp.reserve(kCpProfileBins);
            xLo.reserve(kCpProfileBins);
            cpLo.reserve(kCpProfileBins);

            for (uint32_t i = 0; i < kCpProfileBins; ++i) {
                const float xc = (static_cast<float>(i) + 0.5f) / static_cast<float>(kCpProfileBins);
                const CpBinSample& s = current.cpProfile[i];
                if (s.hasUpper != 0u && std::isfinite(s.cpUpper)) {
                    xUp.push_back(xc);
                    cpUp.push_back(s.cpUpper);
                }
                if (s.hasLower != 0u && std::isfinite(s.cpLower)) {
                    xLo.push_back(xc);
                    cpLo.push_back(s.cpLower);
                }
            }
            if (!xUp.empty()) {
                ImPlot::SetNextLineStyle(ImVec4(0.28f, 0.78f, 1.0f, 1.0f), 2.0f);
                ImPlot::PlotLine("Upper", xUp.data(), cpUp.data(), static_cast<int>(xUp.size()));
            }
            if (!xLo.empty()) {
                ImPlot::SetNextLineStyle(ImVec4(1.0f, 0.58f, 0.25f, 1.0f), 2.0f);
                ImPlot::PlotLine("Lower", xLo.data(), cpLo.data(), static_cast<int>(xLo.size()));
            }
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
