#pragma once

#include "geometry/SdfGrid.hpp"
#include "sim/LbmParams.hpp"
#include "vulkan/VulkanContext.hpp"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>
#include <array>
#include <cstdint>

namespace wt {

class LbmSolver {
public:
    static constexpr uint32_t kMaxFramesInFlight = 2;

    LbmSolver(const VulkanContext& context, uint32_t width, uint32_t height);
    ~LbmSolver();

    LbmSolver(const LbmSolver&) = delete;
    LbmSolver& operator=(const LbmSolver&) = delete;

    void resizeGrid(uint32_t width, uint32_t height, const SdfGrid& sdfGrid, const SimulationSettings& settings, float refLength);
    void uploadGeometry(SdfGrid& sdfGrid);
    void resetFlow(const SimulationSettings& settings, float refLength, bool clearSmoke = true);

    // Records LBM sub-steps, force reduction, and macro/smoke computation into cmd.
    void recordStep(VkCommandBuffer cmd, uint32_t frameIndex, const SimulationSettings& settings, float refLength);

    // Records a 1-pixel readback from macroImg_ at (gridX, gridY) for the Flow Probe tool.
    void recordProbeReadback(VkCommandBuffer cmd, uint32_t frameIndex, int gridX, int gridY);

    // Reads aerodynamic force (Fx, Fy) from the completed frame slot.
    glm::vec2 readForceForFrame(uint32_t frameIndex) const;

    // Reads probed macroscopic cell (ux, uy, deltaRho, curl) from the completed frame slot.
    glm::vec4 readProbeForFrame(uint32_t frameIndex) const;

    // Reads interpolated far-field static pressure reference deltaRho_ref for gauge pressure / Cp.
    float readProbeDeltaRhoRefForFrame(uint32_t frameIndex, float xNorm) const;

    // Copies population buffer A to CPU for diagnostics/testing.
    void readbackPopulations(std::vector<float>& outF) const;

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint64_t totalSteps() const { return stepCount_; }

    const ImageResource& macroImage() const { return macroImg_; }
    const ImageResource& smokeImage(uint32_t idx) const { return smokeImg_[idx & 1u]; }
    uint32_t currentSmokeIndex() const { return smokeReadIdx_; }
    const ImageResource& sdfImage() const { return sdfImg_; }

private:
    struct ComputePass {
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    void allocateGridResources(uint32_t width, uint32_t height);
    void freeGridResources();
    void createPipelines();
    void destroyPipelines();
    void updateDescriptorSets();

    ComputePass createComputePass(const std::string& shaderName,
                                  const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                  uint32_t pushConstantSize);
    void destroyComputePass(ComputePass& pass);

    const VulkanContext& ctx_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t stepCount_ = 0;
    uint32_t smokeReadIdx_ = 0;
    uint32_t numReduceGroups_ = 1;
    bool pendingRefill_ = false;
    std::array<uint32_t, kMaxFramesInFlight> frameSubstepCounts_{1, 1};

    BufferResource popBufA_{};
    BufferResource popBufB_{};
    BufferResource solidMaskBuf_{};
    BufferResource linkQBuf_{};
    BufferResource forceCellBuf_{};
    BufferResource forcePartialBuf_{};
    BufferResource forceTotalBuf_{};
    std::array<BufferResource, kMaxFramesInFlight> forceReadbackBufs_{};
    std::array<BufferResource, kMaxFramesInFlight> probeReadbackBufs_{};

    ImageResource macroImg_{};
    std::array<ImageResource, 2> smokeImg_{};
    ImageResource sdfImg_{};

    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    ComputePass initPass_{};
    ComputePass collidePass_{};
    ComputePass streamPass_{};
    ComputePass reducePass_{};
    VkDescriptorSet reduceSet1_ = VK_NULL_HANDLE;
    ComputePass refillPass_{};
    std::array<ComputePass, 2> macroSmokePasses_{}; // 0: read smoke0 -> write smoke1, 1: vice versa
};

} // namespace wt
