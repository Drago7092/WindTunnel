#pragma once

#include "geometry/SdfGrid.hpp"
#include "render/TunnelRenderer.hpp"
#include "sim/LbmSolver.hpp"
#include "ui/OverlayUI.hpp"
#include "vulkan/Swapchain.hpp"
#include "vulkan/VulkanContext.hpp"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>
#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct GLFWwindow;

namespace wt {

class Application {
public:
    Application();
    ~Application();

    Application(const Application&) = delete;
    Application& operator=(const Application&) = delete;

    void run();

private:
    struct FrameSync {
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkSemaphore imageAvailable = VK_NULL_HANDLE;
        VkFence inFlight = VK_NULL_HANDLE;
    };

    void initSyncObjects();
    void initRenderFinishedSemaphores();
    void destroyRenderFinishedSemaphores();
    void destroySyncObjects();
    void recreateSwapchain();
    void applyAirfoil();
    void loadDatAirfoil(const std::string& filePath);
    void handleMouseDrawing(const glm::vec4& viewportRect);
    glm::vec4 computeViewportRect(uint32_t winW, uint32_t winH) const;
    float computeStrouhalNumber() const;
    void runHeadlessVerify();

    static void framebufferResizeCallback(GLFWwindow* window, int width, int height);
    static void dropCallback(GLFWwindow* window, int count, const char** paths);

    GLFWwindow* window_ = nullptr;
    bool framebufferResized_ = false;
    bool headlessVerify_ = false;
    std::string headlessOutDir_;
    uint32_t headlessSteps_ = 450;
    bool headlessHasCustomRe_ = false;
    float headlessRe_ = 2000.0f;
    bool headlessHasCustomAoa_ = false;
    float headlessAoa_ = 5.0f;
    bool headlessHasCustomSpeed_ = false;
    float headlessSpeed_ = 50.0f;
    bool headlessCylinder_ = false;
    float headlessCylDiam_ = 50.0f;
    bool headlessValidation_ = false;
    int headlessTurbModel_ = -1;

    std::unique_ptr<VulkanContext> ctx_;
    std::unique_ptr<Swapchain> swapchain_;
    std::unique_ptr<SdfGrid> sdfGrid_;
    std::unique_ptr<LbmSolver> solver_;
    std::unique_ptr<TunnelRenderer> renderer_;
    std::unique_ptr<OverlayUI> ui_;

    std::array<FrameSync, LbmSolver::kMaxFramesInFlight> frames_{};
    std::vector<VkSemaphore> renderFinishedSemaphores_;
    uint32_t currentFrame_ = 0;

    UIState uiState_{};
    SimulationSettings simSettings_{};
    float activeRefLength_ = 160.0f;
    float blockageRatio_ = 0.0f;
    bool customWallsModified_ = false;
    glm::vec2 smoothedForce_{0.0f};
    float smoothedTorque_ = 0.0f;
    bool hasSmoothedForce_ = false;
    float baselineMass_ = 0.0f;
    bool hasBaselineMass_ = false;
    std::deque<std::pair<uint64_t, float>> clStepHistory_;

    bool isDrawing_ = false;
    glm::vec2 prevGridPos_{0.0f};
    glm::vec2 currGridPos_{0.0f};
    bool cursorInViewport_ = false;
};

} // namespace wt
