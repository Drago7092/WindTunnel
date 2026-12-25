#pragma once

#include <vulkan/vulkan.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

struct GLFWwindow;

namespace wt {

inline void vkCheck(VkResult result, const char* expr) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string("Vulkan error (") + std::to_string(static_cast<int>(result)) + ") in: " + expr);
    }
}

#define WT_VK_CHECK(expr) ::wt::vkCheck((expr), #expr)

struct BufferResource {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct ImageResource {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
};

struct QueueFamilyIndices {
    uint32_t graphics = UINT32_MAX;
    uint32_t present = UINT32_MAX;
    bool isComplete() const { return graphics != UINT32_MAX && present != UINT32_MAX; }
};

class VulkanContext {
public:
    explicit VulkanContext(GLFWwindow* window, bool enableValidation = true);
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physicalDevice() const { return physicalDevice_; }
    VkDevice device() const { return device_; }
    VkSurfaceKHR surface() const { return surface_; }
    VkQueue graphicsQueue() const { return graphicsQueue_; }
    VkQueue presentQueue() const { return presentQueue_; }
    QueueFamilyIndices queueFamilies() const { return queueFamilies_; }
    VkCommandPool commandPool() const { return commandPool_; }
    VkDescriptorPool imguiDescriptorPool() const { return imguiDescriptorPool_; }
    const VkPhysicalDeviceProperties& deviceProperties() const { return deviceProperties_; }

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const;

    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags properties,
                      BufferResource& outBuffer, bool persistentMap = false) const;
    void destroyBuffer(BufferResource& buffer) const;

    void uploadBufferStaged(const void* data, VkDeviceSize size, VkBuffer dstBuffer, VkDeviceSize dstOffset = 0) const;

    void createImage2D(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                       ImageResource& outImage, bool createSampler = false,
                       VkFilter filter = VK_FILTER_LINEAR) const;
    void destroyImage(ImageResource& image) const;

    void transitionImageLayout(VkCommandBuffer cmd, VkImage image,
                               VkImageLayout oldLayout, VkImageLayout newLayout,
                               VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage,
                               VkAccessFlags srcAccess, VkAccessFlags dstAccess) const;

    void uploadImage2DStaged(const void* data, VkDeviceSize byteSize, ImageResource& dstImage,
                             VkImageLayout finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) const;

    VkCommandBuffer beginSingleTimeCommands() const;
    void endSingleTimeCommands(VkCommandBuffer cmd) const;

    VkShaderModule createShaderModule(const std::filesystem::path& spvPath) const;
    VkShaderModule createShaderModule(const uint32_t* code, size_t sizeBytes) const;
    VkShaderModule loadShaderModule(const std::string& shaderName) const;
    static std::filesystem::path resolveShaderPath(const std::string& shaderName);

    void waitIdle() const;

private:
    void createInstance(bool enableValidation);
    void setupDebugMessenger();
    void createSurface(GLFWwindow* window);
    void pickPhysicalDevice();
    void createLogicalDevice();
    void createCommandPool();
    void createImguiDescriptorPool();

    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device) const;
    bool isDeviceSuitable(VkPhysicalDevice device) const;
    bool checkValidationLayerSupport() const;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties deviceProperties_{};
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphicsQueue_ = VK_NULL_HANDLE;
    VkQueue presentQueue_ = VK_NULL_HANDLE;
    QueueFamilyIndices queueFamilies_{};
    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    VkDescriptorPool imguiDescriptorPool_ = VK_NULL_HANDLE;
    bool validationEnabled_ = false;
};

} // namespace wt
