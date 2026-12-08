#pragma once

#include "vulkan/VulkanContext.hpp"
#include <vector>

namespace wt {

class Swapchain {
public:
    Swapchain(const VulkanContext& context, uint32_t width, uint32_t height);
    ~Swapchain();

    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    void recreate(uint32_t width, uint32_t height);

    VkSwapchainKHR handle() const { return swapchain_; }
    VkRenderPass renderPass() const { return renderPass_; }
    VkFormat imageFormat() const { return imageFormat_; }
    VkExtent2D extent() const { return extent_; }
    uint32_t imageCount() const { return static_cast<uint32_t>(images_.size()); }
    VkFramebuffer framebuffer(uint32_t index) const { return framebuffers_[index]; }

private:
    void createSwapchain(uint32_t width, uint32_t height);
    void createImageViews();
    void createRenderPass();
    void createFramebuffers();
    void cleanupSwapchain();

    const VulkanContext& ctx_;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat imageFormat_ = VK_FORMAT_UNDEFINED;
    VkExtent2D extent_{};
    std::vector<VkImage> images_;
    std::vector<VkImageView> imageViews_;
    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> framebuffers_;
};

} // namespace wt
