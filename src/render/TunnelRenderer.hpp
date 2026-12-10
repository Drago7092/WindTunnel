#pragma once

#include "sim/LbmSolver.hpp"
#include "vulkan/Swapchain.hpp"
#include "vulkan/VulkanContext.hpp"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>
#include <array>
#include <cstdint>
#include <vector>

namespace wt {

struct RenderPushConstants {
    glm::vec4 viewportRect{0.0f, 0.0f, 1.0f, 1.0f};
    glm::vec2 gridSize{1024.0f, 512.0f};
    glm::vec2 brushGridPos{0.0f, 0.0f};
    float brushRadius = 10.0f;
    float inletUx = 0.0364f;
    float colorScale = 1.6f;
    uint32_t visMode = 0;        // 0: |u|, 1: vorticity, 2: delta_rho, 3: smoke, 4: LIC
    uint32_t showBrush = 0;      // 0: none, 1: brush, 2: eraser, 3: probe
    uint32_t seqColormap = 0;    // 0: Viridis, 1: Inferno, 2: Batlow
    uint32_t divColormap = 0;    // 0: RdBu, 1: Vik
    uint32_t licOverlay = 0;     // 0: off, 1: overlay LIC streamlines
    float licContrast = 1.0f;    // LIC contrast / blend strength
};

class TunnelRenderer {
public:
    TunnelRenderer(const VulkanContext& context, const Swapchain& swapchain, const LbmSolver& solver);
    ~TunnelRenderer();

    TunnelRenderer(const TunnelRenderer&) = delete;
    TunnelRenderer& operator=(const TunnelRenderer&) = delete;

    void updateSolverDescriptors(const LbmSolver& solver);
    void recordDraw(VkCommandBuffer cmd, VkExtent2D extent, uint32_t smokeIdx, uint32_t licIdx,
                    const RenderPushConstants& pc);

    // Captures an offscreen RGBA8 image using the tunnel fragment shader (for headless verification).
    std::vector<uint8_t> captureOffscreenRgba8(const LbmSolver& solver, uint32_t width, uint32_t height,
                                               const RenderPushConstants& pc);

private:
    VkPipeline createGraphicsPipeline(VkRenderPass renderPass);
    void ensureOffscreenResources();
    void recordDrawWithPipeline(VkCommandBuffer cmd, VkPipeline pipeline, VkExtent2D extent,
                                uint32_t smokeIdx, uint32_t licIdx, const RenderPushConstants& pc);

    const VulkanContext& ctx_;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    VkRenderPass offscreenRenderPass_ = VK_NULL_HANDLE;
    VkPipeline offscreenPipeline_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 4> descriptorSets_{};
};

} // namespace wt
