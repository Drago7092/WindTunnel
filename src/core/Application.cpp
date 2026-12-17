#include "core/Application.hpp"
#include "geometry/AirfoilGenerator.hpp"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace wt {

namespace {

constexpr std::array<std::pair<uint32_t, uint32_t>, 4> kGridPresets = {{
    {512, 256},
    {1024, 512},
    {1536, 768},
    {1920, 1080}
}};

std::vector<std::string> getCommandLineArgs() {
    std::vector<std::string> args;
#ifdef _WIN32
    if (__argc > 0 && __argv != nullptr) {
        args.reserve(static_cast<size_t>(__argc));
        for (int i = 0; i < __argc; ++i) {
            if (__argv[i] != nullptr) {
                args.emplace_back(__argv[i]);
            }
        }
    }
#elif defined(__linux__)
    std::ifstream cmdline("/proc/self/cmdline", std::ios::binary);
    if (cmdline.is_open()) {
        std::string token;
        while (std::getline(cmdline, token, '\0')) {
            args.push_back(token);
        }
    }
#endif
    return args;
}

uint32_t crc32Update(uint32_t crc, const uint8_t* data, size_t len) {
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
        }
    }
    return c ^ 0xFFFFFFFFu;
}

uint32_t adler32Compute(const uint8_t* data, size_t len) {
    constexpr uint32_t kMod = 65521u;
    uint32_t a = 1u;
    uint32_t b = 0u;
    for (size_t i = 0; i < len; ++i) {
        a = (a + data[i]) % kMod;
        b = (b + a) % kMod;
    }
    return (b << 16u) | a;
}

void appendBE32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void appendPngChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    appendBE32(out, static_cast<uint32_t>(len));
    out.insert(out.end(), type, type + 4);
    if (len > 0 && data != nullptr) {
        out.insert(out.end(), data, data + len);
    }
    uint32_t crc = crc32Update(0u, reinterpret_cast<const uint8_t*>(type), 4);
    if (len > 0 && data != nullptr) {
        crc = crc32Update(crc, data, len);
    }
    appendBE32(out, crc);
}

void writeRgbaPng(const std::filesystem::path& path, uint32_t width, uint32_t height,
                  const std::vector<uint8_t>& rgba) {
    const size_t rowStride = static_cast<size_t>(width) * 4u;
    std::vector<uint8_t> raw;
    raw.reserve(static_cast<size_t>(height) * (1u + rowStride));
    for (uint32_t y = 0; y < height; ++y) {
        raw.push_back(0u); // Filter type 0 (None)
        const uint8_t* rowPtr = rgba.data() + static_cast<size_t>(y) * rowStride;
        raw.insert(raw.end(), rowPtr, rowPtr + rowStride);
    }

    // Zlib stream using uncompressed stored deflate blocks
    std::vector<uint8_t> zlibData;
    zlibData.reserve(raw.size() + 64u);
    zlibData.push_back(0x78u); // CMF: deflate, 32K window
    zlibData.push_back(0x01u); // FLG: no dict, fastest

    size_t offset = 0;
    while (offset < raw.size()) {
        const size_t chunkLen = std::min<size_t>(65535u, raw.size() - offset);
        const uint8_t bfinal = (offset + chunkLen >= raw.size()) ? 0x01u : 0x00u;
        zlibData.push_back(bfinal);
        const uint16_t len16 = static_cast<uint16_t>(chunkLen);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlibData.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zlibData.push_back(static_cast<uint8_t>((len16 >> 8u) & 0xFFu));
        zlibData.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zlibData.push_back(static_cast<uint8_t>((nlen16 >> 8u) & 0xFFu));
        zlibData.insert(zlibData.end(), raw.data() + offset, raw.data() + offset + chunkLen);
        offset += chunkLen;
    }
    appendBE32(zlibData, adler32Compute(raw.data(), raw.size()));

    std::vector<uint8_t> png;
    png.reserve(zlibData.size() + 128u);
    const std::array<uint8_t, 8> sig = {137u, 80u, 78u, 71u, 13u, 10u, 26u, 10u};
    png.insert(png.end(), sig.begin(), sig.end());

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13u);
    appendBE32(ihdr, width);
    appendBE32(ihdr, height);
    ihdr.push_back(8u); // bit depth
    ihdr.push_back(6u); // color type: RGBA
    ihdr.push_back(0u); // compression
    ihdr.push_back(0u); // filter
    ihdr.push_back(0u); // interlace
    appendPngChunk(png, "IHDR", ihdr.data(), ihdr.size());
    appendPngChunk(png, "IDAT", zlibData.data(), zlibData.size());
    appendPngChunk(png, "IEND", nullptr, 0);

    std::ofstream file(path, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open output PNG for writing: " + path.string());
    }
    file.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    if (!file.good()) {
        throw std::runtime_error("Failed writing PNG bytes to: " + path.string());
    }
}

struct ImagePixelStats {
    double minLuma = 255.0;
    double maxLuma = 0.0;
    double meanLuma = 0.0;
    double stdDevLuma = 0.0;
};

ImagePixelStats computePixelStats(const std::vector<uint8_t>& rgba, uint32_t width, uint32_t height) {
    ImagePixelStats stats;
    const size_t count = static_cast<size_t>(width) * height;
    if (count == 0) {
        return stats;
    }
    double sum = 0.0;
    double sumSq = 0.0;
    for (size_t i = 0; i < count; ++i) {
        const double r = static_cast<double>(rgba[i * 4u + 0u]);
        const double g = static_cast<double>(rgba[i * 4u + 1u]);
        const double b = static_cast<double>(rgba[i * 4u + 2u]);
        const double luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        stats.minLuma = std::min(stats.minLuma, luma);
        stats.maxLuma = std::max(stats.maxLuma, luma);
        sum += luma;
        sumSq += luma * luma;
    }
    stats.meanLuma = sum / static_cast<double>(count);
    const double var = std::max(0.0, (sumSq / static_cast<double>(count)) - stats.meanLuma * stats.meanLuma);
    stats.stdDevLuma = std::sqrt(var);
    return stats;
}

} // namespace

Application::Application() {
    const std::vector<std::string> args = getCommandLineArgs();
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (arg == "--headless-verify" && i + 1 < args.size()) {
            headlessVerify_ = true;
            headlessOutDir_ = args[++i];
        } else if (arg.rfind("--headless-verify=", 0) == 0) {
            headlessVerify_ = true;
            headlessOutDir_ = arg.substr(std::strlen("--headless-verify="));
        } else if (arg == "--steps" && i + 1 < args.size()) {
            headlessSteps_ = static_cast<uint32_t>(std::max(10, std::atoi(args[++i].c_str())));
        } else if (arg == "--re" && i + 1 < args.size()) {
            headlessHasCustomRe_ = true;
            headlessRe_ = std::max(10.0f, static_cast<float>(std::atof(args[++i].c_str())));
        } else if (arg == "--aoa" && i + 1 < args.size()) {
            headlessHasCustomAoa_ = true;
            headlessAoa_ = static_cast<float>(std::atof(args[++i].c_str()));
        } else if (arg == "--speed" && i + 1 < args.size()) {
            headlessHasCustomSpeed_ = true;
            headlessSpeed_ = static_cast<float>(std::atof(args[++i].c_str()));
        } else if (arg == "--cylinder") {
            headlessCylinder_ = true;
            if (i + 1 < args.size() && args[i + 1].rfind("--", 0) != 0) {
                headlessCylDiam_ = std::max(8.0f, static_cast<float>(std::atof(args[++i].c_str())));
            }
        } else if (arg == "--validation") {
            headlessValidation_ = true;
        } else if (arg == "--turb" && i + 1 < args.size()) {
            headlessTurbModel_ = std::clamp(std::atoi(args[++i].c_str()), 0, 2);
        }
    }

    if (!glfwInit()) {
        throw std::runtime_error("Failed to initialize GLFW.");
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    if (headlessVerify_) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }

    window_ = glfwCreateWindow(1600, 900, "Vulkan 2D Aerodynamics Wind Tunnel (D2Q9 Cumulant + Bouzidi)", nullptr, nullptr);
    if (!window_) {
        glfwTerminate();
        throw std::runtime_error("Failed to create GLFW window.");
    }
    glfwSetWindowUserPointer(window_, this);
    glfwSetFramebufferSizeCallback(window_, framebufferResizeCallback);
    glfwSetDropCallback(window_, dropCallback);

#ifdef NDEBUG
    constexpr bool enableValidation = false;
#else
    constexpr bool enableValidation = true;
#endif

    ctx_ = std::make_unique<VulkanContext>(window_, enableValidation);

    int fbW = 1600;
    int fbH = 900;
    glfwGetFramebufferSize(window_, &fbW, &fbH);
    swapchain_ = std::make_unique<Swapchain>(*ctx_, static_cast<uint32_t>(std::max(fbW, 1)),
                                             static_cast<uint32_t>(std::max(fbH, 1)));

    const auto [gridW, gridH] = kGridPresets[uiState_.gridPresetIndex];
    sdfGrid_ = std::make_unique<SdfGrid>(gridW, gridH);
    solver_ = std::make_unique<LbmSolver>(*ctx_, gridW, gridH);
    renderer_ = std::make_unique<TunnelRenderer>(*ctx_, *swapchain_, *solver_);
    if (!headlessVerify_) {
        ui_ = std::make_unique<OverlayUI>(window_, *ctx_, *swapchain_);
    }

    initSyncObjects();
    if (headlessVerify_) {
        if (headlessHasCustomAoa_) {
            uiState_.aoaDegrees = headlessAoa_;
        }
        if (headlessHasCustomRe_) {
            simSettings_.reynoldsNumber = headlessRe_;
        }
        if (headlessHasCustomSpeed_) {
            simSettings_.setSpeedMetersPerSecond(headlessSpeed_);
        }
        if (headlessValidation_) {
            simSettings_.validationMode = true;
        }
        if (headlessTurbModel_ >= 0) {
            simSettings_.turbulenceModel = static_cast<TurbulenceModel>(headlessTurbModel_);
        }
    }
    if (headlessVerify_ && headlessCylinder_) {
        const glm::vec2 center{0.35f * static_cast<float>(gridW), 0.50f * static_cast<float>(gridH)};
        solver_->queueCylinderGeometry(center, headlessCylDiam_ * 0.5f, true);
        activeRefLength_ = headlessCylDiam_;
        simSettings_.refCenterX = center.x;
        simSettings_.refCenterY = center.y;
        simSettings_.hasAirfoilBounds = false;
        blockageRatio_ = headlessCylDiam_ / static_cast<float>(gridH);
    } else {
        applyAirfoil();
    }
    solver_->resetFlow(simSettings_, activeRefLength_, true);
}

Application::~Application() {
    if (ctx_) {
        ctx_->waitIdle();
    }
    destroySyncObjects();
    ui_.reset();
    renderer_.reset();
    solver_.reset();
    swapchain_.reset();
    ctx_.reset();

    if (window_) {
        glfwDestroyWindow(window_);
        window_ = nullptr;
    }
    glfwTerminate();
}

void Application::framebufferResizeCallback(GLFWwindow* window, int /*width*/, int /*height*/) {
    auto* app = static_cast<Application*>(glfwGetWindowUserPointer(window));
    if (app) {
        app->framebufferResized_ = true;
    }
}

void Application::dropCallback(GLFWwindow* window, int count, const char** paths) {
    auto* app = static_cast<Application*>(glfwGetWindowUserPointer(window));
    if (!app || count <= 0 || paths == nullptr) {
        return;
    }
    for (int i = 0; i < count; ++i) {
        if (paths[i] != nullptr) {
            std::string candidate(paths[i]);
            app->loadDatAirfoil(candidate);
            break;
        }
    }
}

void Application::initSyncObjects() {
    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = ctx_->commandPool();
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    for (auto& f : frames_) {
        WT_VK_CHECK(vkAllocateCommandBuffers(ctx_->device(), &allocInfo, &f.cmd));
        WT_VK_CHECK(vkCreateSemaphore(ctx_->device(), &semInfo, nullptr, &f.imageAvailable));
        WT_VK_CHECK(vkCreateFence(ctx_->device(), &fenceInfo, nullptr, &f.inFlight));
    }
    initRenderFinishedSemaphores();
}

void Application::initRenderFinishedSemaphores() {
    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    renderFinishedSemaphores_.resize(swapchain_->imageCount(), VK_NULL_HANDLE);
    for (VkSemaphore& sem : renderFinishedSemaphores_) {
        WT_VK_CHECK(vkCreateSemaphore(ctx_->device(), &semInfo, nullptr, &sem));
    }
}

void Application::destroyRenderFinishedSemaphores() {
    if (!ctx_) {
        return;
    }
    for (VkSemaphore sem : renderFinishedSemaphores_) {
        if (sem != VK_NULL_HANDLE) {
            vkDestroySemaphore(ctx_->device(), sem, nullptr);
        }
    }
    renderFinishedSemaphores_.clear();
}

void Application::destroySyncObjects() {
    if (!ctx_) {
        return;
    }
    destroyRenderFinishedSemaphores();
    for (auto& f : frames_) {
        if (f.inFlight != VK_NULL_HANDLE) {
            vkDestroyFence(ctx_->device(), f.inFlight, nullptr);
        }
        if (f.imageAvailable != VK_NULL_HANDLE) {
            vkDestroySemaphore(ctx_->device(), f.imageAvailable, nullptr);
        }
    }
}

void Application::recreateSwapchain() {
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(window_, &width, &height);
    while (width == 0 || height == 0) {
        glfwGetFramebufferSize(window_, &width, &height);
        glfwWaitEvents();
    }
    swapchain_->recreate(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    destroyRenderFinishedSemaphores();
    initRenderFinishedSemaphores();
}

void Application::loadDatAirfoil(const std::string& filePath) {
    if (filePath.empty()) {
        uiState_.airfoilError = "Enter or drop a .dat airfoil file path.";
        return;
    }

    AirfoilResult res = AirfoilGenerator::loadSeligDat(filePath);
    if (!res.valid || res.polygon.size() < 3) {
        uiState_.airfoilError = res.errorMessage.empty() ? "Failed to parse .dat airfoil." : res.errorMessage;
        return;
    }

    uiState_.loadedUnitDatPolygon = std::move(res.polygon);
    uiState_.loadedDatName = res.name.empty() ? std::filesystem::path(filePath).filename().string() : res.name;
    uiState_.useDatAirfoil = true;
    const size_t copyLen = std::min(filePath.size(), sizeof(uiState_.datFilePath) - 1);
    std::memcpy(uiState_.datFilePath, filePath.data(), copyLen);
    uiState_.datFilePath[copyLen] = '\0';
    uiState_.airfoilError.clear();

    applyAirfoil();
}

void Application::applyAirfoil() {
    const float gridW = static_cast<float>(solver_->width());
    const float gridH = static_cast<float>(solver_->height());
    const float chord = uiState_.chordRatio * gridW;
    const glm::vec2 center{
        uiState_.centerXRatio * gridW,
        uiState_.centerYRatio * gridH
    };

    std::vector<glm::vec2> polygon;
    if (uiState_.useDatAirfoil && uiState_.loadedUnitDatPolygon.size() >= 3) {
        polygon = AirfoilGenerator::transformPolygon(uiState_.loadedUnitDatPolygon, chord, uiState_.aoaDegrees, center);
    } else {
        AirfoilSpec spec;
        spec.code = uiState_.nacaCode;
        spec.chord = chord;
        spec.aoaDegrees = uiState_.aoaDegrees;
        spec.center = center;

        AirfoilResult res = AirfoilGenerator::generate(spec);
        if (!res.valid) {
            uiState_.airfoilError = res.errorMessage;
            return;
        }
        polygon = std::move(res.polygon);
    }

    uiState_.airfoilError.clear();

    float minX = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    float minY = std::numeric_limits<float>::max();
    float maxY = std::numeric_limits<float>::lowest();
    for (const glm::vec2& pt : polygon) {
        minX = std::min(minX, pt.x);
        maxX = std::max(maxX, pt.x);
        minY = std::min(minY, pt.y);
        maxY = std::max(maxY, pt.y);
    }

    // Queue GPU SDF + refill asynchronously with zero CPU waitIdle stall
    solver_->queuePolygonGeometry(polygon, true);

    activeRefLength_ = chord;
    simSettings_.refCenterX = center.x;
    simSettings_.refCenterY = center.y;
    simSettings_.aoaRadians = uiState_.aoaDegrees * (std::numbers::pi_v<float> / 180.0f);
    simSettings_.chordMinX = minX;
    simSettings_.chordMaxX = maxX;
    simSettings_.chordMinY = minY;
    simSettings_.chordMaxY = maxY;
    simSettings_.hasAirfoilBounds = true;

    blockageRatio_ = std::clamp((maxY - minY) / std::max(gridH, 1.0f), 0.0f, 1.0f);
    customWallsModified_ = false;
    hasBaselineMass_ = false;
}

glm::vec4 Application::computeViewportRect(uint32_t winW, uint32_t winH) const {
    const float w = static_cast<float>(std::max(winW, 1u));
    const float h = static_cast<float>(std::max(winH, 1u));
    const float winAspect = w / h;
    const float gridAspect = static_cast<float>(solver_->width()) / static_cast<float>(solver_->height());

    if (winAspect > gridAspect) {
        const float rectW = gridAspect / winAspect;
        return {(1.0f - rectW) * 0.5f, 0.0f, rectW, 1.0f};
    } else {
        const float rectH = winAspect / gridAspect;
        return {0.0f, (1.0f - rectH) * 0.5f, 1.0f, rectH};
    }
}

void Application::handleMouseDrawing(const glm::vec4& viewportRect) {
    int winW = 1;
    int winH = 1;
    glfwGetWindowSize(window_, &winW, &winH);

    double mx = 0.0;
    double my = 0.0;
    glfwGetCursorPos(window_, &mx, &my);

    const float normX = static_cast<float>(mx) / static_cast<float>(std::max(winW, 1));
    const float normY = static_cast<float>(my) / static_cast<float>(std::max(winH, 1));
    const float relX = (normX - viewportRect.x) / viewportRect.z;
    const float relY = (normY - viewportRect.y) / viewportRect.w;

    const float gridW = static_cast<float>(solver_->width());
    const float gridH = static_cast<float>(solver_->height());

    cursorInViewport_ = (relX >= 0.0f && relX <= 1.0f && relY >= 0.0f && relY <= 1.0f);
    currGridPos_ = {
        relX * gridW,
        (1.0f - relY) * gridH
    };

    const bool mouseDown =
        (glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) &&
        !ui_->wantsMouseCapture() &&
        (uiState_.drawMode == DrawToolMode::Brush || uiState_.drawMode == DrawToolMode::Eraser) &&
        cursorInViewport_;

    if (mouseDown) {
        const bool firstClick = !isDrawing_;
        if (firstClick) {
            prevGridPos_ = currGridPos_;
            isDrawing_ = true;
        }
        const float moveDist = glm::length(currGridPos_ - prevGridPos_);
        if (firstClick || moveDist >= 0.25f) {
            const bool erase = (uiState_.drawMode == DrawToolMode::Eraser);
            SdfStroke stroke{};
            stroke.p0 = prevGridPos_;
            stroke.p1 = currGridPos_;
            stroke.radius = uiState_.brushRadius;
            stroke.erase = erase ? 1u : 0u;
            solver_->queueBrushStrokes({stroke}, true);

            if (currGridPos_.y - uiState_.brushRadius <= 28.0f ||
                currGridPos_.y + uiState_.brushRadius >= gridH - 28.0f) {
                customWallsModified_ = true;
            }
            simSettings_.refCenterX = 0.5f * gridW;
            simSettings_.refCenterY = 0.5f * gridH;
            simSettings_.hasAirfoilBounds = false;
            hasBaselineMass_ = false;
            prevGridPos_ = currGridPos_;
        }
    } else {
        isDrawing_ = false;
    }
}

float Application::computeStrouhalNumber() const {
    if (clStepHistory_.size() < 24 || simSettings_.inletUx <= 1e-6f) {
        return 0.0f;
    }

    float minCl = std::numeric_limits<float>::max();
    float maxCl = std::numeric_limits<float>::lowest();
    double sum = 0.0;
    for (const auto& [step, cl] : clStepHistory_) {
        (void)step;
        minCl = std::min(minCl, cl);
        maxCl = std::max(maxCl, cl);
        sum += static_cast<double>(cl);
    }
    if ((maxCl - minCl) < 0.005f) {
        return 0.0f;
    }
    const float meanCl = static_cast<float>(sum / static_cast<double>(clStepHistory_.size()));

    std::vector<double> upCrossings;
    for (size_t i = 1; i < clStepHistory_.size(); ++i) {
        const float prev = clStepHistory_[i - 1].second - meanCl;
        const float curr = clStepHistory_[i].second - meanCl;
        if (prev < 0.0f && curr >= 0.0f) {
            const float denom = curr - prev;
            const double frac = (denom > 1e-8f) ? static_cast<double>(-prev / denom) : 0.0;
            const double s0 = static_cast<double>(clStepHistory_[i - 1].first);
            const double s1 = static_cast<double>(clStepHistory_[i].first);
            upCrossings.push_back(s0 + frac * (s1 - s0));
        }
    }
    if (upCrossings.size() < 2) {
        return 0.0f;
    }

    const double totalPeriodSteps = upCrossings.back() - upCrossings.front();
    const double cycles = static_cast<double>(upCrossings.size() - 1);
    const double avgPeriodSteps = totalPeriodSteps / cycles;
    if (avgPeriodSteps <= 1.0) {
        return 0.0f;
    }

    const double st = static_cast<double>(activeRefLength_) /
                      (avgPeriodSteps * static_cast<double>(simSettings_.inletUx));
    if (!std::isfinite(st) || st <= 0.0 || st > 2.0) {
        return 0.0f;
    }
    return static_cast<float>(st);
}

void Application::runHeadlessVerify() {
    const std::filesystem::path outDir(headlessOutDir_);
    std::filesystem::create_directories(outDir);

    // Enable LIC computation during headless warmup so LIC image is populated alongside macro/smoke
    simSettings_.licOverlay = true;
    simSettings_.substepsPerFrame = 30;
    const uint32_t frameSubsteps = static_cast<uint32_t>(simSettings_.substepsPerFrame);
    const uint32_t numFrames = std::max(1u, (headlessSteps_ + frameSubsteps - 1u) / frameSubsteps);

    float baselineMass = 0.0f;
    float latestMass = 0.0f;
    for (uint32_t f = 0; f < numFrames; ++f) {
        VkCommandBuffer cmd = ctx_->beginSingleTimeCommands();
        solver_->recordStep(cmd, 0u, simSettings_, activeRefLength_);
        ctx_->endSingleTimeCommands(cmd);

        const float mass = solver_->readTotalMassForFrame(0u);
        if (f == 0 && mass > 0.0f) {
            baselineMass = mass;
        }
        latestMass = mass;
    }

    const glm::vec2 rawForce = solver_->readForceForFrame(0u);
    const float qDyn = 0.5f * simSettings_.inletUx * simSettings_.inletUx * std::max(activeRefLength_, 1.0f);
    const float cd = rawForce.x / std::max(qDyn, 1e-7f);
    const float cl = rawForce.y / std::max(qDyn, 1e-7f);
    const float massDrift = (baselineMass > 0.0f) ? ((latestMass - baselineMass) / baselineMass) : 0.0f;
    const float gpuMsPerStep = solver_->readGpuMsPerSubstepForFrame(0u);
    const float gpuMlups = solver_->readGpuMlupsForFrame(0u);
    const auto cpProfile = solver_->readCpProfileForFrame(0u);
    uint32_t validCpBins = 0;
    for (const auto& s : cpProfile) {
        if (s.hasUpper != 0u) {
            if (!std::isfinite(s.cpUpper)) {
                throw std::runtime_error("Headless verify detected NaN/Inf in cpUpper.");
            }
            ++validCpBins;
        }
        if (s.hasLower != 0u) {
            if (!std::isfinite(s.cpLower)) {
                throw std::runtime_error("Headless verify detected NaN/Inf in cpLower.");
            }
            ++validCpBins;
        }
    }

    if (!std::isfinite(cl) || !std::isfinite(cd) || !std::isfinite(massDrift)) {
        throw std::runtime_error("Headless verify detected NaN/Inf in solver telemetry.");
    }

    std::cout << "[headless-verify] Steps=" << solver_->totalSteps()
              << " Grid=" << solver_->width() << "x" << solver_->height()
              << " CL=" << cl << " CD=" << cd
              << " MassDrift=" << massDrift
              << " CpSamples=" << validCpBins
              << " GpuMsPerSubstep=" << gpuMsPerStep
              << " GpuMLUPS=" << gpuMlups << "\n";

    struct CaptureSpec {
        const char* filename;
        VisualizationMode mode;
    };
    const std::array<CaptureSpec, 4> captures = {{
        {"velocity.png", VisualizationMode::VelocityMagnitude},
        {"vorticity.png", VisualizationMode::Vorticity},
        {"pressure.png", VisualizationMode::Pressure},
        {"lic_streamlines.png", VisualizationMode::LicStreamlines}
    }};

    const uint32_t w = solver_->width();
    const uint32_t h = solver_->height();

    for (const auto& cap : captures) {
        RenderPushConstants rpc{};
        rpc.viewportRect = {0.0f, 0.0f, 1.0f, 1.0f};
        rpc.gridSize = {static_cast<float>(w), static_cast<float>(h)};
        rpc.brushGridPos = {0.0f, 0.0f};
        rpc.brushRadius = 0.0f;
        rpc.inletUx = simSettings_.inletUx;
        rpc.colorScale = simSettings_.colorScale;
        rpc.visMode = static_cast<uint32_t>(cap.mode);
        rpc.showBrush = 0u;
        rpc.seqColormap = static_cast<uint32_t>(simSettings_.seqColormap);
        rpc.divColormap = static_cast<uint32_t>(simSettings_.divColormap);
        rpc.licOverlay = 0u;
        rpc.licContrast = simSettings_.licContrast;

        const std::vector<uint8_t> rgba = renderer_->captureOffscreenRgba8(*solver_, w, h, rpc);
        const ImagePixelStats stats = computePixelStats(rgba, w, h);

        const std::filesystem::path outPath = outDir / cap.filename;
        writeRgbaPng(outPath, w, h, rgba);

        std::cout << "[headless-verify] Wrote " << outPath.string()
                  << " (" << w << "x" << h << ")"
                  << " | meanLuma=" << stats.meanLuma
                  << " stdDev=" << stats.stdDevLuma
                  << " min=" << stats.minLuma
                  << " max=" << stats.maxLuma << "\n";

        if (stats.maxLuma <= stats.minLuma || stats.stdDevLuma < 1.0) {
            throw std::runtime_error("Headless verify frame appears blank/uniform: " + outPath.string());
        }
    }
}

void Application::run() {
    if (headlessVerify_) {
        runHeadlessVerify();
        return;
    }

    auto lastTime = std::chrono::steady_clock::now();
    float displayedFps = 60.0f;
    float fpsElapsed = 0.0f;
    uint32_t fpsFrameCount = 0;

    while (!glfwWindowShouldClose(window_)) {
        glfwPollEvents();

        auto now = std::chrono::steady_clock::now();
        const float dt = std::max(std::chrono::duration<float>(now - lastTime).count(), 1e-5f);
        lastTime = now;
        ++fpsFrameCount;
        fpsElapsed += dt;
        if (fpsElapsed >= 0.5f) {
            displayedFps = static_cast<float>(fpsFrameCount) / fpsElapsed;
            fpsFrameCount = 0;
            fpsElapsed = 0.0f;
        }

        FrameSync& frame = frames_[currentFrame_];
        WT_VK_CHECK(vkWaitForFences(ctx_->device(), 1, &frame.inFlight, VK_TRUE, UINT64_MAX));

        uint32_t imageIndex = 0;
        VkResult acqRes = vkAcquireNextImageKHR(ctx_->device(), swapchain_->handle(), UINT64_MAX,
                                                frame.imageAvailable, VK_NULL_HANDLE, &imageIndex);
        if (acqRes == VK_ERROR_OUT_OF_DATE_KHR) {
            recreateSwapchain();
            continue;
        }
        if (acqRes != VK_SUCCESS && acqRes != VK_SUBOPTIMAL_KHR) {
            WT_VK_CHECK(acqRes);
        }

        // Read back completed aerodynamic force, torque, mass, GPU timestamps, and Cp(x/c) from this slot
        const glm::vec2 rawForce = solver_->readForceForFrame(currentFrame_);
        const float rawTorque = solver_->readTorqueForFrame(currentFrame_);
        const float totalMass = solver_->readTotalMassForFrame(currentFrame_);
        if (!simSettings_.paused && solver_->totalSteps() > 0 && totalMass > 0.0f) {
            if (!hasBaselineMass_) {
                baselineMass_ = totalMass;
                hasBaselineMass_ = true;
            }
        }
        const float massDrift = (hasBaselineMass_ && baselineMass_ > 0.0f)
            ? ((totalMass - baselineMass_) / baselineMass_)
            : 0.0f;

        if (!simSettings_.paused && solver_->totalSteps() > 0 &&
            (hasSmoothedForce_ || rawForce.x != 0.0f || rawForce.y != 0.0f)) {
            if (!hasSmoothedForce_ || simSettings_.validationMode) {
                smoothedForce_ = rawForce;
                smoothedTorque_ = rawTorque;
                hasSmoothedForce_ = true;
            } else {
                const float alpha = std::clamp(simSettings_.forceEmaAlpha, 0.01f, 1.0f);
                smoothedForce_ = alpha * rawForce + (1.0f - alpha) * smoothedForce_;
                smoothedTorque_ = alpha * rawTorque + (1.0f - alpha) * smoothedTorque_;
            }
        }

        const float qDyn = 0.5f * 1.0f * simSettings_.inletUx * simSettings_.inletUx * std::max(activeRefLength_, 1.0f);
        const float cdRaw = rawForce.x / std::max(qDyn, 1e-7f);
        const float clRaw = rawForce.y / std::max(qDyn, 1e-7f);
        const float cd = smoothedForce_.x / std::max(qDyn, 1e-7f);
        const float cl = smoothedForce_.y / std::max(qDyn, 1e-7f);
        const float cm = smoothedTorque_ / std::max(qDyn * std::max(activeRefLength_, 1.0f), 1e-7f);
        const float lOverD = (std::abs(cd) > 1e-5f) ? (cl / cd) : 0.0f;

        if (!simSettings_.paused && solver_->totalSteps() > 0 && std::isfinite(clRaw)) {
            if (clStepHistory_.empty() || clStepHistory_.back().first < solver_->totalSteps()) {
                if (clStepHistory_.size() >= 320) {
                    clStepHistory_.pop_front();
                }
                clStepHistory_.emplace_back(solver_->totalSteps(), clRaw);
            }
        }

        TelemetrySnapshot telemetry;
        telemetry.cl = cl;
        telemetry.cd = cd;
        telemetry.cm = cm;
        telemetry.clRaw = clRaw;
        telemetry.cdRaw = cdRaw;
        telemetry.lOverD = lOverD;
        telemetry.strouhal = computeStrouhalNumber();
        telemetry.blockageRatio = blockageRatio_;
        telemetry.speedMps = simSettings_.speedMetersPerSecond();
        telemetry.mach = simSettings_.physicalMach();
        telemetry.reynolds = simSettings_.reynoldsNumber;
        telemetry.latticeUx = simSettings_.inletUx;
        telemetry.latticeMach = simSettings_.latticeMach();
        telemetry.nu = simSettings_.computeViscosity(activeRefLength_);
        telemetry.tauNu = simSettings_.computeTauNu(activeRefLength_);
        telemetry.massDrift = massDrift;
        telemetry.fps = displayedFps;
        telemetry.mlups = simSettings_.paused
            ? 0.0f
            : (static_cast<float>(solver_->width()) * solver_->height() *
               static_cast<float>(simSettings_.substepsPerFrame) * displayedFps) / 1e6f;
        telemetry.gpuSubstepsMs = simSettings_.paused ? 0.0f : solver_->readGpuSubstepsMsForFrame(currentFrame_);
        telemetry.gpuMsPerSubstep = simSettings_.paused ? 0.0f : solver_->readGpuMsPerSubstepForFrame(currentFrame_);
        telemetry.gpuMlups = simSettings_.paused ? 0.0f : solver_->readGpuMlupsForFrame(currentFrame_);
        telemetry.totalSteps = solver_->totalSteps();
        telemetry.hasCpProfile = simSettings_.hasAirfoilBounds;
        if (telemetry.hasCpProfile) {
            telemetry.cpProfile = solver_->readCpProfileForFrame(currentFrame_);
        }

        if (!simSettings_.paused && solver_->totalSteps() > 0) {
            ui_->pushTelemetry(telemetry);
        }

        const VkExtent2D extent = swapchain_->extent();
        const glm::vec4 viewportRect = computeViewportRect(extent.width, extent.height);
        handleMouseDrawing(viewportRect);

        const bool probeActive = (uiState_.drawMode == DrawToolMode::Probe) &&
                                 cursorInViewport_ &&
                                 !ui_->wantsMouseCapture();

        ProbeReadout probe{};
        if (probeActive) {
            const glm::vec4 rawProbe = solver_->readProbeForFrame(currentFrame_);
            const bool openTunnel = (simSettings_.boundaryMode == 0u) && !customWallsModified_;
            const float xNorm = std::clamp(currGridPos_.x / static_cast<float>(std::max(solver_->width(), 1u)), 0.0f, 1.0f);
            const float deltaRhoRef = openTunnel ? solver_->readProbeDeltaRhoRefForFrame(currentFrame_, xNorm) : 0.0f;
            const float relDeltaRho = rawProbe.z - deltaRhoRef;
            const float inletMps = simSettings_.speedMetersPerSecond();
            const float scaleMps = inletMps / std::max(simSettings_.inletUx, 1e-5f);
            const float uxMps = rawProbe.x * scaleMps;
            const float uyMps = rawProbe.y * scaleMps;
            const float cp = (2.0f * relDeltaRho) /
                             (3.0f * std::max(simSettings_.inletUx * simSettings_.inletUx, 1e-6f));

            probe.active = true;
            probe.gridX = std::clamp(static_cast<int>(std::floor(currGridPos_.x)), 0, static_cast<int>(solver_->width()) - 1);
            probe.gridY = std::clamp(static_cast<int>(std::floor(currGridPos_.y)), 0, static_cast<int>(solver_->height()) - 1);
            probe.uxMps = uxMps;
            probe.uyMps = uyMps;
            probe.speedMps = std::hypot(uxMps, uyMps);
            probe.cp = cp;
            probe.pressurePa = 0.5f * 1.225f * inletMps * inletMps * cp;
            probe.deltaRho = relDeltaRho;
        }

        const UIActions actions = ui_->draw(uiState_, simSettings_, telemetry, probe,
                                            solver_->width(), solver_->height());

        if (actions.resetAll) {
            uiState_ = UIState{};
            simSettings_ = SimulationSettings{};
            const auto [defW, defH] = kGridPresets[uiState_.gridPresetIndex];
            if (solver_->width() != defW || solver_->height() != defH) {
                sdfGrid_->resize(defW, defH);
                solver_->resizeGrid(defW, defH, *sdfGrid_, simSettings_, activeRefLength_);
                renderer_->updateSolverDescriptors(*solver_);
                applyAirfoil();
                solver_->resetFlow(simSettings_, activeRefLength_, true);
            } else {
                applyAirfoil();
                solver_->resetFlow(simSettings_, activeRefLength_, true);
            }
            smoothedForce_ = {0.0f, 0.0f};
            smoothedTorque_ = 0.0f;
            hasSmoothedForce_ = false;
            hasBaselineMass_ = false;
            clStepHistory_.clear();
            ui_->clearTelemetry();
        }
        if (actions.resizeGrid) {
            const auto [newW, newH] = kGridPresets[uiState_.gridPresetIndex];
            if (uiState_.gridPresetIndex >= 3) {
                simSettings_.substepsPerFrame = std::min(simSettings_.substepsPerFrame, 20);
            }
            sdfGrid_->resize(newW, newH);
            solver_->resizeGrid(newW, newH, *sdfGrid_, simSettings_, activeRefLength_);
            renderer_->updateSolverDescriptors(*solver_);
            applyAirfoil();
            solver_->resetFlow(simSettings_, activeRefLength_, true);
            smoothedForce_ = {0.0f, 0.0f};
            smoothedTorque_ = 0.0f;
            hasSmoothedForce_ = false;
            hasBaselineMass_ = false;
            clStepHistory_.clear();
            ui_->clearTelemetry();
        }
        if (actions.loadDatFile) {
            loadDatAirfoil(uiState_.datFilePath);
        }
        if (actions.placeAirfoil) {
            applyAirfoil();
        }
        if (actions.clearDomain) {
            solver_->queueClearGeometry(true);
            activeRefLength_ = 100.0f;
            blockageRatio_ = 0.0f;
            customWallsModified_ = false;
            simSettings_.hasAirfoilBounds = false;
            hasBaselineMass_ = false;
            smoothedForce_ = {0.0f, 0.0f};
            smoothedTorque_ = 0.0f;
            hasSmoothedForce_ = false;
            clStepHistory_.clear();
        }
        if (actions.resetFlow) {
            solver_->resetFlow(simSettings_, activeRefLength_, true);
            smoothedForce_ = {0.0f, 0.0f};
            smoothedTorque_ = 0.0f;
            hasSmoothedForce_ = false;
            hasBaselineMass_ = false;
            clStepHistory_.clear();
            ui_->clearTelemetry();
        }
        if (actions.resetTelemetry) {
            smoothedForce_ = rawForce;
            smoothedTorque_ = rawTorque;
            clStepHistory_.clear();
            ui_->clearTelemetry();
        }

        WT_VK_CHECK(vkResetFences(ctx_->device(), 1, &frame.inFlight));
        WT_VK_CHECK(vkResetCommandBuffer(frame.cmd, 0));

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        WT_VK_CHECK(vkBeginCommandBuffer(frame.cmd, &beginInfo));

        if (!simSettings_.paused) {
            solver_->recordStep(frame.cmd, currentFrame_, simSettings_, activeRefLength_);
        }
        if (probeActive) {
            solver_->recordProbeReadback(frame.cmd, currentFrame_, probe.gridX, probe.gridY);
        }

        VkClearValue clearColor{};
        clearColor.color = {{0.04f, 0.05f, 0.07f, 1.0f}};

        VkRenderPassBeginInfo rpInfo{};
        rpInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpInfo.renderPass = swapchain_->renderPass();
        rpInfo.framebuffer = swapchain_->framebuffer(imageIndex);
        rpInfo.renderArea = {{0, 0}, extent};
        rpInfo.clearValueCount = 1;
        rpInfo.pClearValues = &clearColor;

        vkCmdBeginRenderPass(frame.cmd, &rpInfo, VK_SUBPASS_CONTENTS_INLINE);

        RenderPushConstants rpc{};
        rpc.viewportRect = viewportRect;
        rpc.gridSize = {static_cast<float>(solver_->width()), static_cast<float>(solver_->height())};
        rpc.brushGridPos = currGridPos_;
        rpc.brushRadius = uiState_.brushRadius;
        rpc.inletUx = simSettings_.inletUx;
        rpc.colorScale = simSettings_.colorScale;
        rpc.visMode = static_cast<uint32_t>(simSettings_.visMode);
        rpc.showBrush = (cursorInViewport_ && !ui_->wantsMouseCapture())
            ? static_cast<uint32_t>(uiState_.drawMode)
            : 0u;
        rpc.seqColormap = static_cast<uint32_t>(simSettings_.seqColormap);
        rpc.divColormap = static_cast<uint32_t>(simSettings_.divColormap);
        rpc.licOverlay = simSettings_.licOverlay ? 1u : 0u;
        rpc.licContrast = simSettings_.licContrast;

        renderer_->recordDraw(frame.cmd, extent, solver_->currentSmokeIndex(), solver_->currentLicIndex(), rpc);
        ui_->render(frame.cmd);

        vkCmdEndRenderPass(frame.cmd);
        WT_VK_CHECK(vkEndCommandBuffer(frame.cmd));

        VkSemaphore renderFinished = renderFinishedSemaphores_[imageIndex];

        VkPipelineStageFlags waitStages[] = {VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT};
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = &frame.imageAvailable;
        submitInfo.pWaitDstStageMask = waitStages;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &frame.cmd;
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = &renderFinished;
        WT_VK_CHECK(vkQueueSubmit(ctx_->graphicsQueue(), 1, &submitInfo, frame.inFlight));

        VkPresentInfoKHR presentInfo{};
        presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        presentInfo.waitSemaphoreCount = 1;
        presentInfo.pWaitSemaphores = &renderFinished;
        VkSwapchainKHR sc = swapchain_->handle();
        presentInfo.swapchainCount = 1;
        presentInfo.pSwapchains = &sc;
        presentInfo.pImageIndices = &imageIndex;

        VkResult presRes = vkQueuePresentKHR(ctx_->presentQueue(), &presentInfo);
        if (presRes == VK_ERROR_OUT_OF_DATE_KHR || presRes == VK_SUBOPTIMAL_KHR || framebufferResized_) {
            framebufferResized_ = false;
            recreateSwapchain();
        } else if (presRes != VK_SUCCESS) {
            WT_VK_CHECK(presRes);
        }

        currentFrame_ = (currentFrame_ + 1) % LbmSolver::kMaxFramesInFlight;
    }
}

} // namespace wt
