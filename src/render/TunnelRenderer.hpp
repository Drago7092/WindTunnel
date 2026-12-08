#pragma once

#include "sim/LbmSolver.hpp"
#include "vulkan/Swapchain.hpp"
#include "vulkan/VulkanContext.hpp"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>
#include <array>

namespace wt {

struct RenderPushConstants {
    glm::vec4 viewportRect{0.0f, 0.0f, 1.0f, 1.0f};
    glm::vec2 gridSize{1024.0f, 512.0f};
    glm::vec2 brushGridPos{0.0f, 0.0f};
    float brushRadius = 10.0f;
    float inletUx = 0.08f;
    float colorScale = 1.6f;
    uint32_t visMode = 0;
    uint32_t showBrush = 0;
};

class TunnelRenderer {
public:
    TunnelRenderer(const VulkanContext& context, const Swapchain& swapchain, const LbmSolver& solver);
    ~TunnelRenderer();

    TunnelRenderer(const TunnelRenderer&) = delete;
    TunnelRenderer& operator=(const TunnelRenderer&) = delete;

    void updateSolverDescriptors(const LbmSolver& solver);
    void recordDraw(VkCommandBuffer cmd, VkExtent2D extent, uint32_t smokeIdx, const RenderPushConstants& pc);

private:
    void createPipeline(VkRenderPass renderPass);

    const VulkanContext& ctx_;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    std::array<VkDescriptorSet, 2> descriptorSets_{};
};

} // namespace wt
