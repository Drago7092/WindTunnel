#include "core/Application.hpp"
#include "geometry/AirfoilGenerator.hpp"

#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace wt {

namespace {

constexpr std::array<std::pair<uint32_t, uint32_t>, 4> kGridPresets = {{
    {512, 256},
    {1024, 512},
    {1536, 768},
    {1920, 1080}
}};

} // namespace

Application::Application() {
    if (!glfwInit()) {
        throw std::runtime_error("Failed to initialize GLFW.");
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

    window_ = glfwCreateWindow(1600, 900, "Vulkan 2D Aerodynamics Wind Tunnel (D2Q9 MRT + Bouzidi)", nullptr, nullptr);
    if (!window_) {
        glfwTerminate();
        throw std::runtime_error("Failed to create GLFW window.");
    }
    glfwSetWindowUserPointer(window_, this);
    glfwSetFramebufferSizeCallback(window_, framebufferResizeCallback);

#ifdef NDEBUG
    constexpr bool enableValidation = false;
#else
    constexpr bool enableValidation = true;
#endif

    ctx_ = std::make_unique<VulkanContext>(window_, enableValidation);

    int fbW = 1600;
    int fbH = 900;
    glfwGetFramebufferSize(window_, &fbW, &fbH);
    swapchain_ = std::make_unique<Swapchain>(*ctx_, static_cast<uint32_t>(fbW), static_cast<uint32_t>(fbH));

    const auto [gridW, gridH] = kGridPresets[uiState_.gridPresetIndex];
    sdfGrid_ = std::make_unique<SdfGrid>(gridW, gridH);
    solver_ = std::make_unique<LbmSolver>(*ctx_, gridW, gridH);
    renderer_ = std::make_unique<TunnelRenderer>(*ctx_, *swapchain_, *solver_);
    ui_ = std::make_unique<OverlayUI>(window_, *ctx_, *swapchain_);

    initSyncObjects();
    applyAirfoil();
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

void Application::applyAirfoil() {
    AirfoilSpec spec;
    spec.code = uiState_.nacaCode;
    spec.chord = uiState_.chordRatio * static_cast<float>(sdfGrid_->width());
    spec.aoaDegrees = uiState_.aoaDegrees;
    spec.center = {
        uiState_.centerXRatio * static_cast<float>(sdfGrid_->width()),
        uiState_.centerYRatio * static_cast<float>(sdfGrid_->height())
    };

    AirfoilResult res = AirfoilGenerator::generate(spec);
    if (!res.valid) {
        uiState_.airfoilError = res.errorMessage;
        return;
    }

    uiState_.airfoilError.clear();
    sdfGrid_->setAirfoilPolygon(res.polygon);
    activeRefLength_ = spec.chord;
    solver_->uploadGeometry(*sdfGrid_);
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

    cursorInViewport_ = (relX >= 0.0f && relX <= 1.0f && relY >= 0.0f && relY <= 1.0f);
    currGridPos_ = {
        relX * static_cast<float>(sdfGrid_->width()),
        (1.0f - relY) * static_cast<float>(sdfGrid_->height())
    };

    const bool mouseDown =
        (glfwGetMouseButton(window_, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) &&
        !ui_->wantsMouseCapture() &&
        (uiState_.drawMode == DrawToolMode::Brush || uiState_.drawMode == DrawToolMode::Eraser) &&
        cursorInViewport_;

    if (mouseDown) {
        if (!isDrawing_) {
            prevGridPos_ = currGridPos_;
            isDrawing_ = true;
        }
        const bool erase = (uiState_.drawMode == DrawToolMode::Eraser);
        if (sdfGrid_->applyStroke(prevGridPos_, currGridPos_, uiState_.brushRadius, erase)) {
            activeRefLength_ = sdfGrid_->estimateReferenceLength();
            solver_->uploadGeometry(*sdfGrid_);
        }
        prevGridPos_ = currGridPos_;
    } else {
        isDrawing_ = false;
    }
}

void Application::run() {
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

        // Read back completed aerodynamic force from this frame-in-flight slot
        const glm::vec2 rawForce = solver_->readForceForFrame(currentFrame_);
        if (!simSettings_.paused && solver_->totalSteps() > 0 &&
            (hasSmoothedForce_ || rawForce.x != 0.0f || rawForce.y != 0.0f)) {
            if (!hasSmoothedForce_) {
                smoothedForce_ = rawForce;
                hasSmoothedForce_ = true;
            } else {
                const float alpha = std::clamp(simSettings_.forceEmaAlpha, 0.01f, 1.0f);
                smoothedForce_ = alpha * rawForce + (1.0f - alpha) * smoothedForce_;
            }
        }

        const float qDyn = 0.5f * 1.0f * simSettings_.inletUx * simSettings_.inletUx * std::max(activeRefLength_, 1.0f);
        const float cdRaw = rawForce.x / std::max(qDyn, 1e-7f);
        const float clRaw = rawForce.y / std::max(qDyn, 1e-7f);
        const float cd = smoothedForce_.x / std::max(qDyn, 1e-7f);
        const float cl = smoothedForce_.y / std::max(qDyn, 1e-7f);
        const float lOverD = (std::abs(cd) > 1e-5f) ? (cl / cd) : 0.0f;

        TelemetrySnapshot telemetry;
        telemetry.cl = cl;
        telemetry.cd = cd;
        telemetry.clRaw = clRaw;
        telemetry.cdRaw = cdRaw;
        telemetry.lOverD = lOverD;
        telemetry.speedMps = simSettings_.speedMetersPerSecond();
        telemetry.mach = simSettings_.physicalMach();
        telemetry.latticeUx = simSettings_.inletUx;
        telemetry.latticeMach = simSettings_.latticeMach();
        telemetry.nu = simSettings_.computeViscosity(activeRefLength_);
        telemetry.tauNu = simSettings_.computeTauNu(activeRefLength_);
        telemetry.fps = displayedFps;
        telemetry.mlups = simSettings_.paused
            ? 0.0f
            : (static_cast<float>(solver_->width()) * solver_->height() *
               static_cast<float>(simSettings_.substepsPerFrame) * displayedFps) / 1e6f;
        telemetry.totalSteps = solver_->totalSteps();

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
            const uint32_t w = sdfGrid_->width();
            const uint32_t h = sdfGrid_->height();
            const uint32_t yBot = std::min(24u, h - 1);
            const uint32_t yTop = (h > 25u) ? (h - 25u) : 0u;
            bool openTunnel = true;
            for (int k = 0; k < 4; ++k) {
                const uint32_t sx = static_cast<uint32_t>((0.25f + 0.15f * k) * static_cast<float>(w));
                if (sdfGrid_->sdf()[static_cast<size_t>(yBot) * w + sx] <= 1.0f ||
                    sdfGrid_->sdf()[static_cast<size_t>(yTop) * w + sx] <= 1.0f) {
                    openTunnel = false;
                    break;
                }
            }
            const float xNorm = std::clamp(currGridPos_.x / static_cast<float>(std::max(w, 1u)), 0.0f, 1.0f);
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
                applyAirfoil();
                solver_->resizeGrid(defW, defH, *sdfGrid_, simSettings_, activeRefLength_);
                renderer_->updateSolverDescriptors(*solver_);
            } else {
                applyAirfoil();
                solver_->resetFlow(simSettings_, activeRefLength_, true);
            }
            smoothedForce_ = {0.0f, 0.0f};
            hasSmoothedForce_ = false;
            ui_->clearTelemetry();
        }
        if (actions.resizeGrid) {
            const auto [newW, newH] = kGridPresets[uiState_.gridPresetIndex];
            sdfGrid_->resize(newW, newH);
            applyAirfoil();
            solver_->resizeGrid(newW, newH, *sdfGrid_, simSettings_, activeRefLength_);
            renderer_->updateSolverDescriptors(*solver_);
            smoothedForce_ = {0.0f, 0.0f};
            hasSmoothedForce_ = false;
            ui_->clearTelemetry();
        }
        if (actions.placeAirfoil) {
            applyAirfoil();
        }
        if (actions.clearDomain) {
            sdfGrid_->clear();
            activeRefLength_ = 100.0f;
            solver_->uploadGeometry(*sdfGrid_);
            smoothedForce_ = {0.0f, 0.0f};
            hasSmoothedForce_ = false;
        }
        if (actions.resetFlow) {
            solver_->resetFlow(simSettings_, activeRefLength_, true);
            smoothedForce_ = {0.0f, 0.0f};
            hasSmoothedForce_ = false;
            ui_->clearTelemetry();
        }
        if (actions.resetTelemetry) {
            smoothedForce_ = rawForce;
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

        renderer_->recordDraw(frame.cmd, extent, solver_->currentSmokeIndex(), rpc);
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
