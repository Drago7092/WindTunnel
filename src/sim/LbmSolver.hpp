#pragma once

#include "geometry/SdfGrid.hpp"
#include "sim/LbmParams.hpp"
#include "vulkan/VulkanContext.hpp"

#include <glm/vec2.hpp>
#include <glm/vec4.hpp>
#include <array>
#include <cstdint>
#include <vector>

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

    // Asynchronous GPU SDF/Refill queue (executed inside recordStep with zero CPU waitIdle stalls)
    void queueClearGeometry(bool protectWalls = true);
    void queuePolygonGeometry(const std::vector<glm::vec2>& polygon, bool protectWalls = true);
    void queueCylinderGeometry(glm::vec2 center, float radius, bool protectWalls = false);
    void queueBrushStrokes(const std::vector<SdfStroke>& strokes, bool protectWalls = true);

    // Records queued GPU SDF/refill, LBM sub-steps, force reduction, Cp profile, macro/smoke, and LIC passes.
    void recordStep(VkCommandBuffer cmd, uint32_t frameIndex, const SimulationSettings& settings, float refLength);

    // Deterministic headless stepping helper (records and submits `steps` substeps synchronously).
    void stepHeadless(uint32_t steps, const SimulationSettings& settings, float refLength);

    // Records a 1-pixel readback from macroImg_ at (gridX, gridY) for the Flow Probe tool.
    void recordProbeReadback(VkCommandBuffer cmd, uint32_t frameIndex, int gridX, int gridY);

    // Reads aerodynamic force (Fx, Fy) from the completed frame slot.
    glm::vec2 readForceForFrame(uint32_t frameIndex) const;

    // Reads aerodynamic torque Mz about refCenter from the completed frame slot.
    float readTorqueForFrame(uint32_t frameIndex) const;

    // Reads instantaneous fluid mass sum from the completed frame slot.
    float readTotalMassForFrame(uint32_t frameIndex) const;

    // Reads probed macroscopic cell (ux, uy, deltaRho, curl) from the completed frame slot.
    glm::vec4 readProbeForFrame(uint32_t frameIndex) const;

    // Reads interpolated far-field static pressure reference deltaRho_ref for gauge pressure / Cp.
    float readProbeDeltaRhoRefForFrame(uint32_t frameIndex, float xNorm) const;

    // Reads chordwise upper/lower Cp(x/c) profile from the completed frame slot.
    std::array<CpBinSample, kCpProfileBins> readCpProfileForFrame(uint32_t frameIndex) const;

    // GPU VkQueryPool timestamp metrics for the completed frame slot.
    float readGpuSubstepsMsForFrame(uint32_t frameIndex) const;
    float readGpuMsPerSubstepForFrame(uint32_t frameIndex) const;
    float readGpuMlupsForFrame(uint32_t frameIndex) const;

    // Copies canonical populations f[i * cellCount + idx] to CPU for diagnostics/testing.
    void readbackPopulations(std::vector<float>& outF) const;

    // Copies GPU SDF image, solidMask, and linkQ buffers to CPU for verification/testing.
    void readbackGeometry(std::vector<float>& outSdf, std::vector<uint32_t>& outMask, std::vector<float>& outLinkQ) const;

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint64_t totalSteps() const { return stepCount_; }
    uint32_t stepParity() const { return stepCount_ & 1u; }

    const ImageResource& macroImage() const { return macroImg_; }
    const ImageResource& smokeImage(uint32_t idx) const { return smokeImg_[idx & 1u]; }
    uint32_t currentSmokeIndex() const { return smokeReadIdx_; }
    const ImageResource& currentSmokeImage() const { return smokeImg_[smokeReadIdx_ & 1u]; }
    const ImageResource& licImage(uint32_t idx) const { return licImg_[idx & 1u]; }
    uint32_t currentLicIndex() const { return licReadIdx_; }
    const ImageResource& currentLicImage() const { return licImg_[licReadIdx_ & 1u]; }
    const ImageResource& sdfImage() const { return sdfImg_; }

private:
    struct ComputePass {
        VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
        VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
        VkDescriptorSet set = VK_NULL_HANDLE;
    };

    struct PendingSdfOp {
        SdfOpType type = SdfOpType::Clear;
        bool protectWalls = true;
        std::vector<glm::vec2> polygon;
        glm::vec2 cylCenter{0.0f};
        float cylRadius = 0.0f;
        std::vector<SdfStroke> strokes;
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
    void dispatchQueuedSdf(VkCommandBuffer cmd, uint32_t frameIndex, const LbmPushConstants& pc);

    const VulkanContext& ctx_;
    uint32_t width_ = 0;
    uint32_t height_ = 0;
    uint32_t stepCount_ = 0;
    uint32_t smokeReadIdx_ = 0;
    uint32_t licReadIdx_ = 0;
    uint32_t numReduceGroups_ = 1;
    bool pendingRefill_ = false;
    std::array<uint32_t, kMaxFramesInFlight> frameSubstepCounts_{1, 1};
    std::vector<PendingSdfOp> pendingSdfOps_;

    // Single-buffer AA-pattern FP32 population storage (36 B/cell)
    BufferResource popBufA_{};
    BufferResource solidMaskBuf_{};
    BufferResource linkQBuf_{};
    BufferResource forceCellBuf_{};
    BufferResource forcePartialBuf_{};
    BufferResource forceTotalBuf_{};
    std::array<BufferResource, 2> velBuf_{};
    std::array<BufferResource, 2> outletBuf_{};
    BufferResource sdfPolyBuf_{};
    BufferResource sdfStrokeBuf_{};
    BufferResource cpProfileBuf_{};

    std::array<BufferResource, kMaxFramesInFlight> sdfPolyStaging_{};
    std::array<BufferResource, kMaxFramesInFlight> sdfStrokeStaging_{};
    std::array<BufferResource, kMaxFramesInFlight> forceReadbackBufs_{};
    std::array<BufferResource, kMaxFramesInFlight> probeReadbackBufs_{};
    std::array<BufferResource, kMaxFramesInFlight> cpReadbackBufs_{};

    ImageResource macroImg_{};
    std::array<ImageResource, 2> smokeImg_{};
    std::array<ImageResource, 2> licImg_{};
    ImageResource sdfImg_{};

    VkQueryPool queryPool_ = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;

    ComputePass initPass_{};
    ComputePass stepAaPass_{};
    std::array<VkPipeline, 4> stepAaPipelines_{}; // 0: Validation, 1: Laminar, 2: WALE, 3: WALE+WallFunc
    VkDescriptorSet stepAaSetOdd_ = VK_NULL_HANDLE;
    ComputePass reducePass_{};
    VkDescriptorSet reduceSet1_ = VK_NULL_HANDLE;
    ComputePass refillPass_{};
    ComputePass sdfPass_{};
    ComputePass cpProfilePass_{};
    std::array<ComputePass, 2> macroSmokePasses_{}; // 0: read smoke0 -> write smoke1, 1: vice versa
    std::array<ComputePass, 2> licPasses_{};        // 0: read lic0 -> write lic1, 1: vice versa
};

} // namespace wt
