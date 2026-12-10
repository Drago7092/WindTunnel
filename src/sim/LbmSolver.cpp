#include "sim/LbmSolver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <deque>
#include <limits>

namespace wt {

namespace {

void insertComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
}

void insertTransferToComputeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &barrier, 0, nullptr, 0, nullptr);
}

VkDescriptorSetLayoutBinding makeBinding(uint32_t binding, VkDescriptorType type) {
    VkDescriptorSetLayoutBinding b{};
    b.binding = binding;
    b.descriptorType = type;
    b.descriptorCount = 1;
    b.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    return b;
}

} // namespace

LbmSolver::LbmSolver(const VulkanContext& context, uint32_t width, uint32_t height)
    : ctx_(context) {
    constexpr std::array<VkDescriptorPoolSize, 3> poolSizes = {{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 32},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16}
    }};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 24;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    WT_VK_CHECK(vkCreateDescriptorPool(ctx_.device(), &poolInfo, nullptr, &descriptorPool_));

    VkQueryPoolCreateInfo qpInfo{};
    qpInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpInfo.queryCount = kMaxFramesInFlight * 2;
    WT_VK_CHECK(vkCreateQueryPool(ctx_.device(), &qpInfo, nullptr, &queryPool_));

    createPipelines();
    allocateGridResources(width, height);
    updateDescriptorSets();
}

LbmSolver::~LbmSolver() {
    ctx_.waitIdle();
    freeGridResources();
    destroyPipelines();
    if (queryPool_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(ctx_.device(), queryPool_, nullptr);
    }
    if (descriptorPool_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(ctx_.device(), descriptorPool_, nullptr);
    }
}

LbmSolver::ComputePass LbmSolver::createComputePass(
    const std::string& shaderName,
    const std::vector<VkDescriptorSetLayoutBinding>& bindings,
    uint32_t pushConstantSize) {
    ComputePass pass;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();
    WT_VK_CHECK(vkCreateDescriptorSetLayout(ctx_.device(), &layoutInfo, nullptr, &pass.setLayout));

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0;
    pcRange.size = pushConstantSize;

    VkPipelineLayoutCreateInfo pipeLayoutInfo{};
    pipeLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipeLayoutInfo.setLayoutCount = 1;
    pipeLayoutInfo.pSetLayouts = &pass.setLayout;
    pipeLayoutInfo.pushConstantRangeCount = pushConstantSize > 0 ? 1u : 0u;
    pipeLayoutInfo.pPushConstantRanges = pushConstantSize > 0 ? &pcRange : nullptr;
    WT_VK_CHECK(vkCreatePipelineLayout(ctx_.device(), &pipeLayoutInfo, nullptr, &pass.pipelineLayout));

    VkShaderModule module = ctx_.createShaderModule(VulkanContext::resolveShaderPath(shaderName));

    VkPipelineShaderStageCreateInfo stageInfo{};
    stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stageInfo.module = module;
    stageInfo.pName = "main";

    VkComputePipelineCreateInfo pipeInfo{};
    pipeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipeInfo.stage = stageInfo;
    pipeInfo.layout = pass.pipelineLayout;
    WT_VK_CHECK(vkCreateComputePipelines(ctx_.device(), VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &pass.pipeline));

    vkDestroyShaderModule(ctx_.device(), module, nullptr);

    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool_;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = &pass.setLayout;
    WT_VK_CHECK(vkAllocateDescriptorSets(ctx_.device(), &allocInfo, &pass.set));

    return pass;
}

void LbmSolver::destroyComputePass(ComputePass& pass) {
    if (pass.pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(ctx_.device(), pass.pipeline, nullptr);
    }
    if (pass.pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(ctx_.device(), pass.pipelineLayout, nullptr);
    }
    if (pass.setLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(ctx_.device(), pass.setLayout, nullptr);
    }
    pass = {};
}

void LbmSolver::createPipelines() {
    const uint32_t lbmPcSize = sizeof(LbmPushConstants);

    initPass_ = createComputePass("lbm_init.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
    }, lbmPcSize);

    stepAaPass_ = createComputePass("lbm_step_aa.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, lbmPcSize);

    {
        if (stepAaPass_.pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx_.device(), stepAaPass_.pipeline, nullptr);
            stepAaPass_.pipeline = VK_NULL_HANDLE;
        }
        VkShaderModule stepModule = ctx_.createShaderModule(VulkanContext::resolveShaderPath("lbm_step_aa.comp"));
        struct SpecData {
            uint32_t validationMode;
            uint32_t turbulenceModel;
        };
        constexpr std::array<SpecData, 4> kVariants = {{
            {1u, 0u}, // 0: Validation (strictly laminar, no WALE/wall-func/sponges)
            {0u, 0u}, // 1: Interactive Laminar
            {0u, 1u}, // 2: Interactive WALE LES
            {0u, 2u}  // 3: Interactive WALE + Musker/Van Driest Wall Function
        }};
        constexpr std::array<VkSpecializationMapEntry, 2> kMapEntries = {{
            {0u, offsetof(SpecData, validationMode), sizeof(uint32_t)},
            {1u, offsetof(SpecData, turbulenceModel), sizeof(uint32_t)}
        }};

        for (size_t v = 0; v < kVariants.size(); ++v) {
            VkSpecializationInfo specInfo{};
            specInfo.mapEntryCount = static_cast<uint32_t>(kMapEntries.size());
            specInfo.pMapEntries = kMapEntries.data();
            specInfo.dataSize = sizeof(SpecData);
            specInfo.pData = &kVariants[v];

            VkPipelineShaderStageCreateInfo stageInfo{};
            stageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stageInfo.module = stepModule;
            stageInfo.pName = "main";
            stageInfo.pSpecializationInfo = &specInfo;

            VkComputePipelineCreateInfo pipeInfo{};
            pipeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pipeInfo.stage = stageInfo;
            pipeInfo.layout = stepAaPass_.pipelineLayout;
            WT_VK_CHECK(vkCreateComputePipelines(ctx_.device(), VK_NULL_HANDLE, 1, &pipeInfo, nullptr, &stepAaPipelines_[v]));
        }
        vkDestroyShaderModule(ctx_.device(), stepModule, nullptr);
    }

    {
        VkDescriptorSetAllocateInfo oddAlloc{};
        oddAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        oddAlloc.descriptorPool = descriptorPool_;
        oddAlloc.descriptorSetCount = 1;
        oddAlloc.pSetLayouts = &stepAaPass_.setLayout;
        WT_VK_CHECK(vkAllocateDescriptorSets(ctx_.device(), &oddAlloc, &stepAaSetOdd_));
    }

    reducePass_ = createComputePass("lbm_reduce.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, sizeof(ReducePushConstants));

    {
        VkDescriptorSetAllocateInfo r1Alloc{};
        r1Alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        r1Alloc.descriptorPool = descriptorPool_;
        r1Alloc.descriptorSetCount = 1;
        r1Alloc.pSetLayouts = &reducePass_.setLayout;
        WT_VK_CHECK(vkAllocateDescriptorSets(ctx_.device(), &r1Alloc, &reduceSet1_));
    }

    refillPass_ = createComputePass("lbm_refill.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, lbmPcSize);

    sdfPass_ = createComputePass("lbm_sdf.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, sizeof(SdfPushConstants));

    cpProfilePass_ = createComputePass("lbm_cp_profile.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, lbmPcSize);

    for (uint32_t i = 0; i < 2; ++i) {
        macroSmokePasses_[i] = createComputePass("lbm_macro_smoke.comp", {
            makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            makeBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
        }, lbmPcSize);

        licPasses_[i] = createComputePass("lbm_lic.comp", {
            makeBinding(0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            makeBinding(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            makeBinding(2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
        }, lbmPcSize);
    }
}

void LbmSolver::destroyPipelines() {
    destroyComputePass(initPass_);
    for (VkPipeline& p : stepAaPipelines_) {
        if (p != VK_NULL_HANDLE) {
            vkDestroyPipeline(ctx_.device(), p, nullptr);
            p = VK_NULL_HANDLE;
        }
    }
    destroyComputePass(stepAaPass_);
    stepAaSetOdd_ = VK_NULL_HANDLE;
    destroyComputePass(reducePass_);
    reduceSet1_ = VK_NULL_HANDLE;
    destroyComputePass(refillPass_);
    destroyComputePass(sdfPass_);
    destroyComputePass(cpProfilePass_);
    destroyComputePass(macroSmokePasses_[0]);
    destroyComputePass(macroSmokePasses_[1]);
    destroyComputePass(licPasses_[0]);
    destroyComputePass(licPasses_[1]);
}

void LbmSolver::allocateGridResources(uint32_t width, uint32_t height) {
    width_ = width;
    height_ = height;
    const VkDeviceSize cells = static_cast<VkDeviceSize>(width_) * height_;
    numReduceGroups_ = static_cast<uint32_t>((cells + 255) / 256);

    const VkMemoryPropertyFlags devLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags hostVis = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    ctx_.createBuffer(cells * 9 * sizeof(float),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, devLocal, popBufA_);
    ctx_.createBuffer(cells * sizeof(uint32_t),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      devLocal, solidMaskBuf_);
    ctx_.createBuffer(cells * 8 * sizeof(float),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      devLocal, linkQBuf_);
    ctx_.createBuffer(cells * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devLocal, forceCellBuf_);
    ctx_.createBuffer(numReduceGroups_ * 4 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devLocal, forcePartialBuf_);
    ctx_.createBuffer(4 * sizeof(float),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, devLocal, forceTotalBuf_);

    for (auto& vb : velBuf_) {
        ctx_.createBuffer(cells * 2 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devLocal, vb);
    }
    for (auto& ob : outletBuf_) {
        ctx_.createBuffer(static_cast<VkDeviceSize>(height_) * 2 * 4 * sizeof(float),
                          VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devLocal, ob);
    }

    ctx_.createBuffer(kMaxGpuPolygonVerts * sizeof(glm::vec2),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devLocal, sdfPolyBuf_);
    ctx_.createBuffer(kMaxGpuBrushStrokes * sizeof(SdfStroke),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devLocal, sdfStrokeBuf_);
    ctx_.createBuffer(kCpProfileBins * sizeof(CpBinSample),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, devLocal, cpProfileBuf_);

    for (auto& s : sdfPolyStaging_) {
        ctx_.createBuffer(kMaxGpuPolygonVerts * sizeof(glm::vec2), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis, s, true);
    }
    for (auto& s : sdfStrokeStaging_) {
        ctx_.createBuffer(kMaxGpuBrushStrokes * sizeof(SdfStroke), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostVis, s, true);
    }
    for (auto& rb : forceReadbackBufs_) {
        ctx_.createBuffer(4 * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis, rb, true);
        std::memset(rb.mapped, 0, 4 * sizeof(float));
    }
    for (auto& pb : probeReadbackBufs_) {
        ctx_.createBuffer(20 * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis, pb, true);
        std::memset(pb.mapped, 0, 20 * sizeof(float));
    }
    for (auto& cb : cpReadbackBufs_) {
        ctx_.createBuffer(kCpProfileBins * sizeof(CpBinSample), VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostVis, cb, true);
        std::memset(cb.mapped, 0, kCpProfileBins * sizeof(CpBinSample));
    }

    ctx_.createImage2D(width_, height_, VK_FORMAT_R32G32B32A32_SFLOAT,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       macroImg_, true, VK_FILTER_LINEAR);
    for (auto& sImg : smokeImg_) {
        ctx_.createImage2D(width_, height_, VK_FORMAT_R32_SFLOAT,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           sImg, true, VK_FILTER_LINEAR);
    }
    for (auto& lImg : licImg_) {
        ctx_.createImage2D(width_, height_, VK_FORMAT_R32_SFLOAT,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           lImg, true, VK_FILTER_LINEAR);
    }
    ctx_.createImage2D(width_, height_, VK_FORMAT_R32_SFLOAT,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       sdfImg_, true, VK_FILTER_LINEAR);

    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();
    ctx_.transitionImageLayout(cmd, macroImg_.image,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    for (auto& sImg : smokeImg_) {
        ctx_.transitionImageLayout(cmd, sImg.image,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    }
    for (auto& lImg : licImg_) {
        ctx_.transitionImageLayout(cmd, lImg.image,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    }
    ctx_.transitionImageLayout(cmd, sdfImg_.image,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    for (auto& ob : outletBuf_) {
        vkCmdFillBuffer(cmd, ob.buffer, 0, ob.size, 0);
    }
    vkCmdFillBuffer(cmd, solidMaskBuf_.buffer, 0, solidMaskBuf_.size, 0);
    vkCmdResetQueryPool(cmd, queryPool_, 0, kMaxFramesInFlight * 2);
    ctx_.endSingleTimeCommands(cmd);

    smokeReadIdx_ = 0;
    licReadIdx_ = 0;
    stepCount_ = 0;
    pendingRefill_ = false;
    pendingSdfOps_.clear();
    frameSubstepCounts_ = {1, 1};
}

void LbmSolver::freeGridResources() {
    ctx_.destroyBuffer(popBufA_);
    ctx_.destroyBuffer(solidMaskBuf_);
    ctx_.destroyBuffer(linkQBuf_);
    ctx_.destroyBuffer(forceCellBuf_);
    ctx_.destroyBuffer(forcePartialBuf_);
    ctx_.destroyBuffer(forceTotalBuf_);
    for (auto& vb : velBuf_) {
        ctx_.destroyBuffer(vb);
    }
    for (auto& ob : outletBuf_) {
        ctx_.destroyBuffer(ob);
    }
    ctx_.destroyBuffer(sdfPolyBuf_);
    ctx_.destroyBuffer(sdfStrokeBuf_);
    ctx_.destroyBuffer(cpProfileBuf_);
    for (auto& s : sdfPolyStaging_) {
        ctx_.destroyBuffer(s);
    }
    for (auto& s : sdfStrokeStaging_) {
        ctx_.destroyBuffer(s);
    }
    for (auto& rb : forceReadbackBufs_) {
        ctx_.destroyBuffer(rb);
    }
    for (auto& pb : probeReadbackBufs_) {
        ctx_.destroyBuffer(pb);
    }
    for (auto& cb : cpReadbackBufs_) {
        ctx_.destroyBuffer(cb);
    }
    ctx_.destroyImage(macroImg_);
    for (auto& sImg : smokeImg_) {
        ctx_.destroyImage(sImg);
    }
    for (auto& lImg : licImg_) {
        ctx_.destroyImage(lImg);
    }
    ctx_.destroyImage(sdfImg_);
}

void LbmSolver::updateDescriptorSets() {
    std::vector<VkWriteDescriptorSet> writes;
    std::deque<VkDescriptorBufferInfo> bufInfos;
    std::deque<VkDescriptorImageInfo> imgInfos;
    writes.reserve(128);

    auto addBuffer = [&](VkDescriptorSet set, uint32_t binding, const BufferResource& buf) {
        bufInfos.push_back({buf.buffer, 0, buf.size});
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bufInfos.back();
        writes.push_back(w);
    };

    auto addStorageImg = [&](VkDescriptorSet set, uint32_t binding, const ImageResource& img) {
        imgInfos.push_back({VK_NULL_HANDLE, img.view, VK_IMAGE_LAYOUT_GENERAL});
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &imgInfos.back();
        writes.push_back(w);
    };

    auto addSampledImg = [&](VkDescriptorSet set, uint32_t binding, const ImageResource& img) {
        imgInfos.push_back({img.sampler, img.view, VK_IMAGE_LAYOUT_GENERAL});
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = set;
        w.dstBinding = binding;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &imgInfos.back();
        writes.push_back(w);
    };

    // Init
    addBuffer(initPass_.set, 0, popBufA_);
    addBuffer(initPass_.set, 1, solidMaskBuf_);
    addStorageImg(initPass_.set, 2, macroImg_);
    addStorageImg(initPass_.set, 3, smokeImg_[0]);
    addStorageImg(initPass_.set, 4, smokeImg_[1]);
    addBuffer(initPass_.set, 5, velBuf_[0]);
    addBuffer(initPass_.set, 6, velBuf_[1]);
    addStorageImg(initPass_.set, 7, licImg_[0]);
    addStorageImg(initPass_.set, 8, licImg_[1]);

    // Step AA (Even parity = set 0: read vel0/outlet0, write vel1/outlet1; Odd parity = set 1: reverse)
    for (uint32_t p = 0; p < 2; ++p) {
        VkDescriptorSet targetSet = (p == 0u) ? stepAaPass_.set : stepAaSetOdd_;
        addBuffer(targetSet, 0, popBufA_);
        addBuffer(targetSet, 1, solidMaskBuf_);
        addBuffer(targetSet, 2, linkQBuf_);
        addBuffer(targetSet, 3, forceCellBuf_);
        addBuffer(targetSet, 4, velBuf_[p]);
        addBuffer(targetSet, 5, velBuf_[1u - p]);
        addStorageImg(targetSet, 6, sdfImg_);
        addBuffer(targetSet, 7, outletBuf_[p]);
        addBuffer(targetSet, 8, outletBuf_[1u - p]);
    }

    // Reduce Pass 0 & Pass 1
    addBuffer(reducePass_.set, 0, forceCellBuf_);
    addBuffer(reducePass_.set, 1, forcePartialBuf_);
    addBuffer(reduceSet1_, 0, forcePartialBuf_);
    addBuffer(reduceSet1_, 1, forceTotalBuf_);

    // Refill
    addBuffer(refillPass_.set, 0, popBufA_);
    addBuffer(refillPass_.set, 1, solidMaskBuf_);
    addSampledImg(refillPass_.set, 2, sdfImg_);
    addBuffer(refillPass_.set, 3, velBuf_[0]);
    addBuffer(refillPass_.set, 4, velBuf_[1]);

    // GPU SDF
    addBuffer(sdfPass_.set, 0, solidMaskBuf_);
    addBuffer(sdfPass_.set, 1, linkQBuf_);
    addStorageImg(sdfPass_.set, 2, sdfImg_);
    addBuffer(sdfPass_.set, 3, sdfPolyBuf_);
    addBuffer(sdfPass_.set, 4, sdfStrokeBuf_);

    // Cp Profile
    addStorageImg(cpProfilePass_.set, 0, macroImg_);
    addStorageImg(cpProfilePass_.set, 1, sdfImg_);
    addBuffer(cpProfilePass_.set, 2, cpProfileBuf_);

    // Macro & Smoke ping-pong + LIC ping-pong
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t readIdx = i;
        const uint32_t writeIdx = 1u - i;
        addBuffer(macroSmokePasses_[i].set, 0, popBufA_);
        addBuffer(macroSmokePasses_[i].set, 1, solidMaskBuf_);
        addStorageImg(macroSmokePasses_[i].set, 2, macroImg_);
        addSampledImg(macroSmokePasses_[i].set, 3, smokeImg_[readIdx]);
        addStorageImg(macroSmokePasses_[i].set, 4, smokeImg_[writeIdx]);

        addSampledImg(licPasses_[i].set, 0, macroImg_);
        addSampledImg(licPasses_[i].set, 1, sdfImg_);
        addSampledImg(licPasses_[i].set, 2, licImg_[readIdx]);
        addStorageImg(licPasses_[i].set, 3, licImg_[writeIdx]);
    }

    vkUpdateDescriptorSets(ctx_.device(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

void LbmSolver::resizeGrid(uint32_t width, uint32_t height, const SdfGrid& sdfGrid,
                           const SimulationSettings& settings, float refLength) {
    ctx_.waitIdle();
    freeGridResources();
    allocateGridResources(width, height);
    updateDescriptorSets();

    SdfGrid copy = sdfGrid;
    uploadGeometry(copy);
    resetFlow(settings, refLength, true);
}

void LbmSolver::uploadGeometry(SdfGrid& sdfGrid) {
    ctx_.waitIdle();
    pendingSdfOps_.clear();
    const VkDeviceSize cells = static_cast<VkDeviceSize>(width_) * height_;
    const VkDeviceSize maskBytes = cells * sizeof(uint32_t);
    const VkDeviceSize qBytes = cells * 8 * sizeof(float);
    const VkDeviceSize sdfBytes = cells * sizeof(float);
    const VkDeviceSize totalBytes = maskBytes + qBytes + sdfBytes;

    BufferResource staging;
    ctx_.createBuffer(totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      staging, true);

    auto* dst = static_cast<uint8_t*>(staging.mapped);
    std::memcpy(dst, sdfGrid.solidMask().data(), static_cast<size_t>(maskBytes));
    std::memcpy(dst + maskBytes, sdfGrid.linkQ().data(), static_cast<size_t>(qBytes));
    std::memcpy(dst + maskBytes + qBytes, sdfGrid.sdf().data(), static_cast<size_t>(sdfBytes));

    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();

    VkBufferCopy maskCopy{0, 0, maskBytes};
    vkCmdCopyBuffer(cmd, staging.buffer, solidMaskBuf_.buffer, 1, &maskCopy);

    VkBufferCopy qCopy{maskBytes, 0, qBytes};
    vkCmdCopyBuffer(cmd, staging.buffer, linkQBuf_.buffer, 1, &qCopy);

    ctx_.transitionImageLayout(cmd, sdfImg_.image,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT);

    VkBufferImageCopy imgRegion{};
    imgRegion.bufferOffset = maskBytes + qBytes;
    imgRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    imgRegion.imageSubresource.mipLevel = 0;
    imgRegion.imageSubresource.baseArrayLayer = 0;
    imgRegion.imageSubresource.layerCount = 1;
    imgRegion.imageExtent = {sdfImg_.width, sdfImg_.height, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, sdfImg_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &imgRegion);

    ctx_.transitionImageLayout(cmd, sdfImg_.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    ctx_.endSingleTimeCommands(cmd);
    ctx_.destroyBuffer(staging);

    if (sdfGrid.hasPendingRefill()) {
        pendingRefill_ = true;
        sdfGrid.clearRefillFlags();
    }
}

void LbmSolver::queueClearGeometry(bool protectWalls) {
    pendingSdfOps_.clear();
    PendingSdfOp op;
    op.type = SdfOpType::Clear;
    op.protectWalls = protectWalls;
    pendingSdfOps_.push_back(std::move(op));
}

void LbmSolver::queuePolygonGeometry(const std::vector<glm::vec2>& polygon, bool protectWalls) {
    if (polygon.size() < 3) {
        return;
    }
    pendingSdfOps_.clear();
    PendingSdfOp op;
    op.type = SdfOpType::SetPolygon;
    op.protectWalls = protectWalls;
    op.polygon = polygon;
    pendingSdfOps_.push_back(std::move(op));
}

void LbmSolver::queueCylinderGeometry(glm::vec2 center, float radius, bool protectWalls) {
    pendingSdfOps_.clear();
    PendingSdfOp op;
    op.type = SdfOpType::SetCylinder;
    op.protectWalls = protectWalls;
    op.cylCenter = center;
    op.cylRadius = radius;
    pendingSdfOps_.push_back(std::move(op));
}

void LbmSolver::queueBrushStrokes(const std::vector<SdfStroke>& strokes, bool protectWalls) {
    if (strokes.empty()) {
        return;
    }
    if (!pendingSdfOps_.empty() && pendingSdfOps_.back().type == SdfOpType::ApplyStrokes) {
        auto& existing = pendingSdfOps_.back().strokes;
        for (const auto& s : strokes) {
            if (existing.size() < kMaxGpuBrushStrokes) {
                existing.push_back(s);
            }
        }
        pendingSdfOps_.back().protectWalls = protectWalls;
        return;
    }
    PendingSdfOp op;
    op.type = SdfOpType::ApplyStrokes;
    op.protectWalls = protectWalls;
    const size_t count = std::min(strokes.size(), static_cast<size_t>(kMaxGpuBrushStrokes));
    op.strokes.assign(strokes.begin(), strokes.begin() + static_cast<std::ptrdiff_t>(count));
    pendingSdfOps_.push_back(std::move(op));
}

void LbmSolver::dispatchQueuedSdf(VkCommandBuffer cmd, uint32_t frameIndex, const LbmPushConstants& /*pc*/) {
    if (pendingSdfOps_.empty()) {
        return;
    }
    const uint32_t gx = (width_ + 15) / 16;
    const uint32_t gy = (height_ + 15) / 16;

    for (const auto& op : pendingSdfOps_) {
        SdfPushConstants spc{};
        spc.width = width_;
        spc.height = height_;
        spc.opType = static_cast<uint32_t>(op.type);
        spc.protectWalls = op.protectWalls ? 1u : 0u;

        if (op.type == SdfOpType::SetPolygon) {
            const uint32_t count = static_cast<uint32_t>(std::min(op.polygon.size(), static_cast<size_t>(kMaxGpuPolygonVerts)));
            spc.vertexCount = count;
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(glm::vec2);
            std::memcpy(sdfPolyStaging_[frameIndex].mapped, op.polygon.data(), static_cast<size_t>(bytes));
            VkBufferCopy copy{0, 0, bytes};
            vkCmdCopyBuffer(cmd, sdfPolyStaging_[frameIndex].buffer, sdfPolyBuf_.buffer, 1, &copy);
            insertTransferToComputeBarrier(cmd);

            glm::vec2 bmin(std::numeric_limits<float>::max());
            glm::vec2 bmax(std::numeric_limits<float>::lowest());
            for (uint32_t i = 0; i < count; ++i) {
                bmin = glm::min(bmin, op.polygon[i]);
                bmax = glm::max(bmax, op.polygon[i]);
            }
            spc.bboxMinX = bmin.x;
            spc.bboxMinY = bmin.y;
            spc.bboxMaxX = bmax.x;
            spc.bboxMaxY = bmax.y;
        } else if (op.type == SdfOpType::SetCylinder) {
            spc.cylCenterX = op.cylCenter.x;
            spc.cylCenterY = op.cylCenter.y;
            spc.cylRadius = op.cylRadius;
            spc.bboxMinX = op.cylCenter.x - op.cylRadius;
            spc.bboxMinY = op.cylCenter.y - op.cylRadius;
            spc.bboxMaxX = op.cylCenter.x + op.cylRadius;
            spc.bboxMaxY = op.cylCenter.y + op.cylRadius;
        } else if (op.type == SdfOpType::ApplyStrokes) {
            const uint32_t count = static_cast<uint32_t>(std::min(op.strokes.size(), static_cast<size_t>(kMaxGpuBrushStrokes)));
            spc.strokeCount = count;
            const VkDeviceSize bytes = static_cast<VkDeviceSize>(count) * sizeof(SdfStroke);
            std::memcpy(sdfStrokeStaging_[frameIndex].mapped, op.strokes.data(), static_cast<size_t>(bytes));
            VkBufferCopy copy{0, 0, bytes};
            vkCmdCopyBuffer(cmd, sdfStrokeStaging_[frameIndex].buffer, sdfStrokeBuf_.buffer, 1, &copy);
            insertTransferToComputeBarrier(cmd);

            glm::vec2 bmin(std::numeric_limits<float>::max());
            glm::vec2 bmax(std::numeric_limits<float>::lowest());
            for (uint32_t i = 0; i < count; ++i) {
                const auto& st = op.strokes[i];
                const float pad = std::max(st.radius, 1.0f) + 20.0f;
                bmin = glm::min(bmin, glm::min(st.p0, st.p1) - glm::vec2(pad));
                bmax = glm::max(bmax, glm::max(st.p0, st.p1) + glm::vec2(pad));
            }
            spc.bboxMinX = bmin.x;
            spc.bboxMinY = bmin.y;
            spc.bboxMaxX = bmax.x;
            spc.bboxMaxY = bmax.y;
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sdfPass_.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sdfPass_.pipelineLayout,
                                0, 1, &sdfPass_.set, 0, nullptr);

        spc.pass = 0u;
        vkCmdPushConstants(cmd, sdfPass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        vkCmdDispatch(cmd, gx, gy, 1);
        insertComputeBarrier(cmd);

        spc.pass = 1u;
        vkCmdPushConstants(cmd, sdfPass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
        vkCmdDispatch(cmd, gx, gy, 1);
        insertComputeBarrier(cmd);

        pendingRefill_ = true;
    }

    pendingSdfOps_.clear();
}

void LbmSolver::resetFlow(const SimulationSettings& settings, float refLength, bool clearSmoke) {
    stepCount_ = 0;
    frameSubstepCounts_ = {1, 1};
    for (auto& rb : forceReadbackBufs_) {
        std::memset(rb.mapped, 0, 4 * sizeof(float));
    }
    for (auto& pb : probeReadbackBufs_) {
        std::memset(pb.mapped, 0, 20 * sizeof(float));
    }
    for (auto& cb : cpReadbackBufs_) {
        std::memset(cb.mapped, 0, kCpProfileBins * sizeof(CpBinSample));
    }

    const float nu0 = settings.computeViscosity(refLength);
    const float sNu = settings.computeSNu(refLength);
    const float tauNu = 0.5f + 3.0f * nu0;
    const float tauQ = 0.5f + 0.25f / std::max(tauNu - 0.5f, 1e-6f);
    const float sBulk = settings.validationMode ? std::min(sNu, 1.85f) : 1.40f;
    const float sEps  = settings.validationMode ? std::min(sNu, 1.85f) : 1.40f;
    const float sGhost = settings.validationMode
        ? std::clamp(1.0f / tauQ, 0.55f, 1.92f)
        : 1.65f;

    LbmPushConstants pc{};
    pc.width = width_;
    pc.height = height_;
    pc.inletUx = settings.inletUx;
    pc.sNu = sNu;
    pc.sBulk = sBulk;
    pc.sEps = sEps;
    pc.sGhost = sGhost;
    pc.stepCount = 0;
    pc.smokeDt = settings.smokeDt;
    pc.clearSmoke = clearSmoke ? 1u : 0u;
    pc.validationMode = settings.validationMode ? 1u : 0u;
    pc.boundaryMode = settings.boundaryMode;
    pc.recordMass = 0u;
    pc.refCenterX = settings.refCenterX;
    pc.refCenterY = settings.refCenterY;
    pc.stepParity = 0u;
    pc.turbulenceModel = settings.effectiveTurbulenceModel();
    pc.licEnabled = settings.isLicEnabled() ? 1u : 0u;
    pc.nu0 = nu0;
    pc.chord = refLength;
    pc.chordMinX = settings.chordMinX;
    pc.chordMaxX = settings.chordMaxX;
    pc.chordMinY = settings.chordMinY;
    pc.chordMaxY = settings.chordMaxY;
    pc.aoaRad = settings.aoaRadians;
    pc.cpBins = kCpProfileBins;

    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();

    if (!pendingSdfOps_.empty()) {
        dispatchQueuedSdf(cmd, 0, pc);
    }
    pendingRefill_ = false;

    for (auto& ob : outletBuf_) {
        vkCmdFillBuffer(cmd, ob.buffer, 0, ob.size, 0);
    }
    insertTransferToComputeBarrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, initPass_.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, initPass_.pipelineLayout,
                            0, 1, &initPass_.set, 0, nullptr);
    vkCmdPushConstants(cmd, initPass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (width_ + 15) / 16, (height_ + 15) / 16, 1);
    insertComputeBarrier(cmd);
    ctx_.endSingleTimeCommands(cmd);
}

void LbmSolver::recordStep(VkCommandBuffer cmd, uint32_t frameIndex,
                           const SimulationSettings& settings, float refLength) {
    const uint32_t gx = (width_ + 15) / 16;
    const uint32_t gy = (height_ + 15) / 16;

    const float nu0 = settings.computeViscosity(refLength);
    const float sNu = settings.computeSNu(refLength);
    const float tauNu = 0.5f + 3.0f * nu0;
    const float tauQ = 0.5f + 0.25f / std::max(tauNu - 0.5f, 1e-6f);
    const float sBulk = settings.validationMode ? std::min(sNu, 1.85f) : 1.40f;
    const float sEps  = settings.validationMode ? std::min(sNu, 1.85f) : 1.40f;
    const float sGhost = settings.validationMode
        ? std::clamp(1.0f / tauQ, 0.55f, 1.92f)
        : 1.65f;

    LbmPushConstants pc{};
    pc.width = width_;
    pc.height = height_;
    pc.inletUx = settings.inletUx;
    pc.sNu = sNu;
    pc.sBulk = sBulk;
    pc.sEps = sEps;
    pc.sGhost = sGhost;
    pc.stepCount = stepCount_;
    pc.smokeDt = settings.smokeDt;
    pc.clearSmoke = 0u;
    pc.validationMode = settings.validationMode ? 1u : 0u;
    pc.boundaryMode = settings.boundaryMode;
    pc.recordMass = 0u;
    pc.refCenterX = settings.refCenterX;
    pc.refCenterY = settings.refCenterY;
    pc.stepParity = stepParity();
    pc.turbulenceModel = settings.effectiveTurbulenceModel();
    pc.licEnabled = settings.isLicEnabled() ? 1u : 0u;
    pc.nu0 = nu0;
    pc.chord = refLength;
    pc.chordMinX = settings.chordMinX;
    pc.chordMaxX = settings.chordMaxX;
    pc.chordMinY = settings.chordMinY;
    pc.chordMaxY = settings.chordMaxY;
    pc.aoaRad = settings.aoaRadians;
    pc.cpBins = kCpProfileBins;

    // 0. Execute any queued GPU SDF updates asynchronously inside this frame's command buffer
    if (!pendingSdfOps_.empty()) {
        dispatchQueuedSdf(cmd, frameIndex, pc);
    }

    if (pendingRefill_) {
        pc.stepParity = stepParity();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, refillPass_.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, refillPass_.pipelineLayout,
                                0, 1, &refillPass_.set, 0, nullptr);
        vkCmdPushConstants(cmd, refillPass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        insertComputeBarrier(cmd);
        pendingRefill_ = false;
    }

    const uint32_t substeps = static_cast<uint32_t>(std::max(1, settings.substepsPerFrame));
    frameSubstepCounts_[frameIndex] = substeps;
    const uint32_t cellCount = width_ * height_;

    vkCmdResetQueryPool(cmd, queryPool_, frameIndex * 2, 2);
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool_, frameIndex * 2);

    // 1. Single-buffer AA-pattern fused collide-stream (1 dispatch + 1 barrier per substep)
    const uint32_t variant = settings.validationMode
        ? 0u
        : (1u + std::min<uint32_t>(static_cast<uint32_t>(settings.turbulenceModel), 2u));
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stepAaPipelines_[variant]);
    for (uint32_t s = 0; s < substeps; ++s) {
        pc.stepCount = stepCount_;
        pc.stepParity = stepCount_ & 1u;
        pc.accumulateForce = (s == 0u) ? 0u : 1u;
        pc.recordMass = (s + 1u == substeps) ? 1u : 0u;

        VkDescriptorSet activeSet = (pc.stepParity == 0u) ? stepAaPass_.set : stepAaSetOdd_;
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stepAaPass_.pipelineLayout,
                                0, 1, &activeSet, 0, nullptr);
        vkCmdPushConstants(cmd, stepAaPass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        insertComputeBarrier(cmd);

        ++stepCount_;
    }

    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, queryPool_, frameIndex * 2 + 1);

    // 2. Parallel MEM Force Reduction once per frame over all accumulated sub-steps
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, reducePass_.pipeline);
    ReducePushConstants rpc{};
    rpc.count = cellCount;
    rpc.passMode = 0u;
    rpc.accumulate = 0u;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, reducePass_.pipelineLayout,
                            0, 1, &reducePass_.set, 0, nullptr);
    vkCmdPushConstants(cmd, reducePass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
    vkCmdDispatch(cmd, numReduceGroups_, 1, 1);
    insertComputeBarrier(cmd);

    rpc.count = numReduceGroups_;
    rpc.passMode = 1u;
    rpc.accumulate = 0u;
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, reducePass_.pipelineLayout,
                            0, 1, &reduceSet1_, 0, nullptr);
    vkCmdPushConstants(cmd, reducePass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
    vkCmdDispatch(cmd, 1, 1, 1);
    insertComputeBarrier(cmd);

    VkMemoryBarrier copyBarrier{};
    copyBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    copyBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    copyBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &copyBarrier, 0, nullptr, 0, nullptr);

    VkBufferCopy forceCopy{0, 0, 4 * sizeof(float)};
    vkCmdCopyBuffer(cmd, forceTotalBuf_.buffer, forceReadbackBufs_[frameIndex].buffer, 1, &forceCopy);

    // 3. Macroscopic fields & smoke advection (using current post-step parity)
    pc.stepCount = stepCount_;
    pc.stepParity = stepParity();
    const auto& msPass = macroSmokePasses_[smokeReadIdx_];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, msPass.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, msPass.pipelineLayout,
                            0, 1, &msPass.set, 0, nullptr);
    vkCmdPushConstants(cmd, msPass.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);
    smokeReadIdx_ = 1u - smokeReadIdx_;

    // Barrier ensuring macroImg_ is visible to Cp profile, LIC compute, and fragment shader
    VkMemoryBarrier macroBarrier{};
    macroBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    macroBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    macroBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 1, &macroBarrier, 0, nullptr, 0, nullptr);

    // 4. Chordwise Cp(x/c) surface profile extraction (when airfoil bounds are active)
    if (settings.hasAirfoilBounds) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cpProfilePass_.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cpProfilePass_.pipelineLayout,
                                0, 1, &cpProfilePass_.set, 0, nullptr);
        vkCmdPushConstants(cmd, cpProfilePass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1, 1, 1);

        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 1, &copyBarrier, 0, nullptr, 0, nullptr);

        VkBufferCopy cpCopy{0, 0, kCpProfileBins * sizeof(CpBinSample)};
        vkCmdCopyBuffer(cmd, cpProfileBuf_.buffer, cpReadbackBufs_[frameIndex].buffer, 1, &cpCopy);
    }

    // 5. Advected IBFV / fast LIC streamline pass (when LIC mode or overlay is enabled)
    if (settings.isLicEnabled()) {
        const auto& lPass = licPasses_[licReadIdx_];
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lPass.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, lPass.pipelineLayout,
                                0, 1, &lPass.set, 0, nullptr);
        vkCmdPushConstants(cmd, lPass.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        licReadIdx_ = 1u - licReadIdx_;

        VkMemoryBarrier licBarrier{};
        licBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        licBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        licBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 1, &licBarrier, 0, nullptr, 0, nullptr);
    }
}

void LbmSolver::stepHeadless(uint32_t steps, const SimulationSettings& settings, float refLength) {
    if (steps == 0u) {
        return;
    }
    constexpr uint32_t kMaxBatch = 250u;
    uint32_t remaining = steps;
    while (remaining > 0u) {
        const uint32_t batch = std::min(remaining, kMaxBatch);
        SimulationSettings batchSettings = settings;
        batchSettings.substepsPerFrame = static_cast<int>(batch);

        VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();
        recordStep(cmd, 0, batchSettings, refLength);
        ctx_.endSingleTimeCommands(cmd);

        remaining -= batch;
    }
}

void LbmSolver::recordProbeReadback(VkCommandBuffer cmd, uint32_t frameIndex, int gridX, int gridY) {
    const uint32_t px = static_cast<uint32_t>(std::clamp(gridX, 0, static_cast<int>(width_) - 1));
    const uint32_t py = static_cast<uint32_t>(std::clamp(gridY, 0, static_cast<int>(height_) - 1));
    const uint32_t refUpX = std::min(static_cast<uint32_t>(0.06f * width_), width_ - 1);
    const uint32_t refDnX = std::min(static_cast<uint32_t>(0.94f * width_), width_ - 1);
    const uint32_t refY0 = std::min(24u, height_ - 1);
    const uint32_t refY1 = (height_ > 25u) ? (height_ - 25u) : 0u;

    ctx_.transitionImageLayout(cmd, macroImg_.image,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT);

    std::array<VkBufferImageCopy, 5> regions{};
    auto makeRegion = [](uint32_t x, uint32_t y, VkDeviceSize offset) {
        VkBufferImageCopy r{};
        r.bufferOffset = offset;
        r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        r.imageSubresource.mipLevel = 0;
        r.imageSubresource.baseArrayLayer = 0;
        r.imageSubresource.layerCount = 1;
        r.imageOffset = {static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
        r.imageExtent = {1, 1, 1};
        return r;
    };
    regions[0] = makeRegion(px, py, 0);
    regions[1] = makeRegion(refUpX, refY0, 4 * sizeof(float));
    regions[2] = makeRegion(refUpX, refY1, 8 * sizeof(float));
    regions[3] = makeRegion(refDnX, refY0, 12 * sizeof(float));
    regions[4] = makeRegion(refDnX, refY1, 16 * sizeof(float));

    vkCmdCopyImageToBuffer(cmd, macroImg_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           probeReadbackBufs_[frameIndex].buffer,
                           static_cast<uint32_t>(regions.size()), regions.data());

    ctx_.transitionImageLayout(cmd, macroImg_.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
}

glm::vec2 LbmSolver::readForceForFrame(uint32_t frameIndex) const {
    const float* data = static_cast<const float*>(forceReadbackBufs_[frameIndex].mapped);
    const float denom = static_cast<float>(std::max(1u, frameSubstepCounts_[frameIndex]));
    return glm::vec2(data[0], data[1]) / denom;
}

float LbmSolver::readTorqueForFrame(uint32_t frameIndex) const {
    const float* data = static_cast<const float*>(forceReadbackBufs_[frameIndex].mapped);
    const float denom = static_cast<float>(std::max(1u, frameSubstepCounts_[frameIndex]));
    return data[2] / denom;
}

float LbmSolver::readTotalMassForFrame(uint32_t frameIndex) const {
    const float* data = static_cast<const float*>(forceReadbackBufs_[frameIndex].mapped);
    return data[3];
}

glm::vec4 LbmSolver::readProbeForFrame(uint32_t frameIndex) const {
    const float* data = static_cast<const float*>(probeReadbackBufs_[frameIndex].mapped);
    return glm::vec4(data[0], data[1], data[2], data[3]);
}

float LbmSolver::readProbeDeltaRhoRefForFrame(uint32_t frameIndex, float xNorm) const {
    const float* data = static_cast<const float*>(probeReadbackBufs_[frameIndex].mapped);
    const float pUp = 0.5f * (data[6] + data[10]);
    const float pDn = 0.5f * (data[14] + data[18]);
    const float t = std::clamp((xNorm - 0.20f) / (0.72f - 0.20f), 0.0f, 1.0f);
    const float s = t * t * (3.0f - 2.0f * t);
    return pUp + (pDn - pUp) * s;
}

std::array<CpBinSample, kCpProfileBins> LbmSolver::readCpProfileForFrame(uint32_t frameIndex) const {
    std::array<CpBinSample, kCpProfileBins> out{};
    std::memcpy(out.data(), cpReadbackBufs_[frameIndex].mapped, kCpProfileBins * sizeof(CpBinSample));
    return out;
}

float LbmSolver::readGpuSubstepsMsForFrame(uint32_t frameIndex) const {
    if (queryPool_ == VK_NULL_HANDLE) {
        return 0.0f;
    }
    const float periodNs = ctx_.deviceProperties().limits.timestampPeriod;
    if (periodNs <= 0.0f) {
        return 0.0f;
    }
    uint64_t timestamps[2] = {0, 0};
    VkResult res = vkGetQueryPoolResults(
        ctx_.device(), queryPool_, frameIndex * 2, 2,
        sizeof(timestamps), timestamps, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT);
    if (res != VK_SUCCESS || timestamps[1] <= timestamps[0]) {
        return 0.0f;
    }
    const double deltaNs = static_cast<double>(timestamps[1] - timestamps[0]) * static_cast<double>(periodNs);
    return static_cast<float>(deltaNs * 1e-6);
}

float LbmSolver::readGpuMsPerSubstepForFrame(uint32_t frameIndex) const {
    const float totalMs = readGpuSubstepsMsForFrame(frameIndex);
    const float substeps = static_cast<float>(std::max(1u, frameSubstepCounts_[frameIndex]));
    return totalMs / substeps;
}

float LbmSolver::readGpuMlupsForFrame(uint32_t frameIndex) const {
    const float totalMs = readGpuSubstepsMsForFrame(frameIndex);
    if (totalMs <= 1e-6f) {
        return 0.0f;
    }
    const double cells = static_cast<double>(width_) * static_cast<double>(height_);
    const double substeps = static_cast<double>(std::max(1u, frameSubstepCounts_[frameIndex]));
    return static_cast<float>((cells * substeps) / (static_cast<double>(totalMs) * 1000.0));
}

void LbmSolver::readbackPopulations(std::vector<float>& outF) const {
    ctx_.waitIdle();
    const VkDeviceSize byteSize = popBufA_.size;
    const size_t floatCount = static_cast<size_t>(byteSize / sizeof(float));
    const uint32_t cells = width_ * height_;
    const VkDeviceSize maskBytes = static_cast<VkDeviceSize>(cells) * sizeof(uint32_t);
    const VkDeviceSize qBytes = static_cast<VkDeviceSize>(cells) * 8 * sizeof(float);

    BufferResource staging;
    ctx_.createBuffer(byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      staging, true);

    BufferResource maskStaging;
    ctx_.createBuffer(maskBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      maskStaging, true);

    BufferResource qStaging;
    ctx_.createBuffer(qBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      qStaging, true);

    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();
    VkBufferCopy copy{0, 0, byteSize};
    vkCmdCopyBuffer(cmd, popBufA_.buffer, staging.buffer, 1, &copy);
    VkBufferCopy mCopy{0, 0, maskBytes};
    vkCmdCopyBuffer(cmd, solidMaskBuf_.buffer, maskStaging.buffer, 1, &mCopy);
    VkBufferCopy qCopy{0, 0, qBytes};
    vkCmdCopyBuffer(cmd, linkQBuf_.buffer, qStaging.buffer, 1, &qCopy);
    ctx_.endSingleTimeCommands(cmd);

    const float* raw = static_cast<const float*>(staging.mapped);
    const uint32_t* mask = static_cast<const uint32_t*>(maskStaging.mapped);
    const float* qData = static_cast<const float*>(qStaging.mapped);
    outF.resize(floatCount);

    constexpr int cx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr int cy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    constexpr int opp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};

    const uint32_t parity = stepParity();
    if (parity == 0u) {
        std::memcpy(outF.data(), raw, static_cast<size_t>(byteSize));
    } else {
        // Odd parity: un-permute AA-pattern layout back into canonical f[i * cellCount + idx]
        for (uint32_t y = 0; y < height_; ++y) {
            for (uint32_t x = 0; x < width_; ++x) {
                const uint32_t idx = y * width_ + x;
                outF[idx] = raw[idx];
                if (mask[idx] == 1u) {
                    for (int k = 1; k < 9; ++k) {
                        outF[static_cast<size_t>(k) * cells + idx] = raw[static_cast<size_t>(k) * cells + idx];
                    }
                    continue;
                }
                for (int k = 1; k < 9; ++k) {
                    const int i = opp[k];
                    const int nx = static_cast<int>(x) + cx[i];
                    const int ny = static_cast<int>(y) + cy[i];
                    if (nx >= 0 && nx < static_cast<int>(width_) && ny >= 0 && ny < static_cast<int>(height_)) {
                        const uint32_t nIdx = static_cast<uint32_t>(ny) * width_ + static_cast<uint32_t>(nx);
                        if (mask[nIdx] != 1u) {
                            outF[static_cast<size_t>(k) * cells + idx] = raw[static_cast<size_t>(i) * cells + nIdx];
                            continue;
                        }
                    }
                    outF[static_cast<size_t>(k) * cells + idx] = raw[static_cast<size_t>(k) * cells + idx];
                }
            }
        }
    }

    // Reconstruct q < 0.5 Bouzidi links (stored un-interpolated in AA buffer until bcPreCollision)
    if (stepCount_ > 0u) {
        for (uint32_t y = 0; y < height_; ++y) {
            for (uint32_t x = 0; x < width_; ++x) {
                const uint32_t idx = y * width_ + x;
                if (mask[idx] == 1u) {
                    continue;
                }
                for (int k = 1; k < 9; ++k) {
                    const int i = opp[k];
                    const int nx = static_cast<int>(x) + cx[i];
                    const int ny = static_cast<int>(y) + cy[i];
                    if (nx < 0 || nx >= static_cast<int>(width_) || ny < 0 || ny >= static_cast<int>(height_)) {
                        continue;
                    }
                    const uint32_t nIdx = static_cast<uint32_t>(ny) * width_ + static_cast<uint32_t>(nx);
                    if (mask[nIdx] != 1u) {
                        continue;
                    }
                    const float q = qData[static_cast<size_t>(i - 1) * cells + idx];
                    if (q < 0.0f || q >= 0.5f) {
                        continue;
                    }
                    const float fStarI = raw[static_cast<size_t>(k) * cells + idx];
                    float fNewK = fStarI;
                    const int ffx = static_cast<int>(x) - cx[i];
                    const int ffy = static_cast<int>(y) - cy[i];
                    if (ffx >= 0 && ffx < static_cast<int>(width_) && ffy >= 0 && ffy < static_cast<int>(height_)) {
                        const uint32_t ffIdx = static_cast<uint32_t>(ffy) * width_ + static_cast<uint32_t>(ffx);
                        if (mask[ffIdx] != 1u) {
                            const float fStarI_ff = (parity == 0u)
                                ? raw[static_cast<size_t>(i) * cells + idx]
                                : raw[static_cast<size_t>(k) * cells + ffIdx];
                            fNewK = 2.0f * q * fStarI + (1.0f - 2.0f * q) * fStarI_ff;
                        }
                    }
                    outF[static_cast<size_t>(k) * cells + idx] = fNewK;
                }
            }
        }
    }

    ctx_.destroyBuffer(qStaging);
    ctx_.destroyBuffer(maskStaging);
    ctx_.destroyBuffer(staging);
}

void LbmSolver::readbackGeometry(std::vector<float>& outSdf, std::vector<uint32_t>& outMask,
                                 std::vector<float>& outLinkQ) const {
    ctx_.waitIdle();
    const uint32_t cells = width_ * height_;
    const VkDeviceSize sdfBytes = static_cast<VkDeviceSize>(cells) * sizeof(float);
    const VkDeviceSize maskBytes = static_cast<VkDeviceSize>(cells) * sizeof(uint32_t);
    const VkDeviceSize qBytes = static_cast<VkDeviceSize>(cells) * 8 * sizeof(float);
    const VkDeviceSize totalBytes = sdfBytes + maskBytes + qBytes;

    BufferResource staging;
    ctx_.createBuffer(totalBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      staging, true);

    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();

    ctx_.transitionImageLayout(cmd, sdfImg_.image,
                               VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT);

    VkBufferImageCopy imgRegion{};
    imgRegion.bufferOffset = 0;
    imgRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    imgRegion.imageSubresource.mipLevel = 0;
    imgRegion.imageSubresource.baseArrayLayer = 0;
    imgRegion.imageSubresource.layerCount = 1;
    imgRegion.imageExtent = {sdfImg_.width, sdfImg_.height, 1};
    vkCmdCopyImageToBuffer(cmd, sdfImg_.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           staging.buffer, 1, &imgRegion);

    ctx_.transitionImageLayout(cmd, sdfImg_.image,
                               VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT,
                               VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    VkBufferCopy maskCopy{0, sdfBytes, maskBytes};
    vkCmdCopyBuffer(cmd, solidMaskBuf_.buffer, staging.buffer, 1, &maskCopy);

    VkBufferCopy qCopy{0, sdfBytes + maskBytes, qBytes};
    vkCmdCopyBuffer(cmd, linkQBuf_.buffer, staging.buffer, 1, &qCopy);

    ctx_.endSingleTimeCommands(cmd);

    outSdf.resize(cells);
    outMask.resize(cells);
    outLinkQ.resize(static_cast<size_t>(cells) * 8);

    const auto* src = static_cast<const uint8_t*>(staging.mapped);
    std::memcpy(outSdf.data(), src, static_cast<size_t>(sdfBytes));
    std::memcpy(outMask.data(), src + sdfBytes, static_cast<size_t>(maskBytes));
    std::memcpy(outLinkQ.data(), src + sdfBytes + maskBytes, static_cast<size_t>(qBytes));

    ctx_.destroyBuffer(staging);
}

} // namespace wt
