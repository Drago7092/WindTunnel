#include "sim/LbmSolver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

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
    // Dedicated descriptor pool for all compute passes
    constexpr std::array<VkDescriptorPoolSize, 3> poolSizes = {{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 32},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 16},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8}
    }};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 16;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    WT_VK_CHECK(vkCreateDescriptorPool(ctx_.device(), &poolInfo, nullptr, &descriptorPool_));

    createPipelines();
    allocateGridResources(width, height);
    updateDescriptorSets();
}

LbmSolver::~LbmSolver() {
    ctx_.waitIdle();
    freeGridResources();
    destroyPipelines();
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
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
        makeBinding(5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
    }, lbmPcSize);

    collidePass_ = createComputePass("lbm_collide.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, lbmPcSize);

    streamPass_ = createComputePass("lbm_stream.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, lbmPcSize);

    reducePass_ = createComputePass("lbm_reduce.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
    }, sizeof(ReducePushConstants));

    VkDescriptorSetAllocateInfo r1Alloc{};
    r1Alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    r1Alloc.descriptorPool = descriptorPool_;
    r1Alloc.descriptorSetCount = 1;
    r1Alloc.pSetLayouts = &reducePass_.setLayout;
    WT_VK_CHECK(vkAllocateDescriptorSets(ctx_.device(), &r1Alloc, &reduceSet1_));

    refillPass_ = createComputePass("lbm_refill.comp", {
        makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
        makeBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)
    }, lbmPcSize);

    for (uint32_t i = 0; i < 2; ++i) {
        macroSmokePasses_[i] = createComputePass("lbm_macro_smoke.comp", {
            makeBinding(0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            makeBinding(1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER),
            makeBinding(2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE),
            makeBinding(3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER),
            makeBinding(4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
        }, lbmPcSize);
    }
}

void LbmSolver::destroyPipelines() {
    destroyComputePass(initPass_);
    destroyComputePass(collidePass_);
    destroyComputePass(streamPass_);
    destroyComputePass(reducePass_);
    destroyComputePass(refillPass_);
    destroyComputePass(macroSmokePasses_[0]);
    destroyComputePass(macroSmokePasses_[1]);
}

void LbmSolver::allocateGridResources(uint32_t width, uint32_t height) {
    width_ = width;
    height_ = height;
    const VkDeviceSize cells = static_cast<VkDeviceSize>(width_) * height_;
    numReduceGroups_ = static_cast<uint32_t>((cells + 255) / 256);

    const VkMemoryPropertyFlags devLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    ctx_.createBuffer(cells * 9 * sizeof(float),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, devLocal, popBufA_);
    ctx_.createBuffer(cells * 9 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devLocal, popBufB_);
    ctx_.createBuffer(cells * sizeof(uint32_t),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devLocal, solidMaskBuf_);
    ctx_.createBuffer(cells * 8 * sizeof(float),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, devLocal, linkQBuf_);
    ctx_.createBuffer(cells * 2 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devLocal, forceCellBuf_);
    ctx_.createBuffer(numReduceGroups_ * 2 * sizeof(float), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, devLocal, forcePartialBuf_);
    ctx_.createBuffer(2 * sizeof(float),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, devLocal, forceTotalBuf_);

    for (auto& rb : forceReadbackBufs_) {
        ctx_.createBuffer(2 * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          rb, true);
        std::memset(rb.mapped, 0, 2 * sizeof(float));
    }
    for (auto& pb : probeReadbackBufs_) {
        ctx_.createBuffer(20 * sizeof(float), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          pb, true);
        std::memset(pb.mapped, 0, 20 * sizeof(float));
    }

    ctx_.createImage2D(width_, height_, VK_FORMAT_R32G32B32A32_SFLOAT,
                       VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                       macroImg_, true, VK_FILTER_LINEAR);
    for (auto& sImg : smokeImg_) {
        ctx_.createImage2D(width_, height_, VK_FORMAT_R32_SFLOAT,
                           VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                           sImg, true, VK_FILTER_LINEAR);
    }
    ctx_.createImage2D(width_, height_, VK_FORMAT_R32_SFLOAT,
                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                       sdfImg_, true, VK_FILTER_LINEAR);

    // Transition compute images to GENERAL and sdfImg to SHADER_READ_ONLY_OPTIMAL
    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();
    ctx_.transitionImageLayout(cmd, macroImg_.image,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               0, VK_ACCESS_SHADER_WRITE_BIT);
    for (auto& sImg : smokeImg_) {
        ctx_.transitionImageLayout(cmd, sImg.image,
                                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                   VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                   0, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
    }
    ctx_.transitionImageLayout(cmd, sdfImg_.image,
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               0, VK_ACCESS_SHADER_READ_BIT);
    ctx_.endSingleTimeCommands(cmd);

    smokeReadIdx_ = 0;
    stepCount_ = 0;
    frameSubstepCounts_ = {1, 1};
}

void LbmSolver::freeGridResources() {
    ctx_.destroyBuffer(popBufA_);
    ctx_.destroyBuffer(popBufB_);
    ctx_.destroyBuffer(solidMaskBuf_);
    ctx_.destroyBuffer(linkQBuf_);
    ctx_.destroyBuffer(forceCellBuf_);
    ctx_.destroyBuffer(forcePartialBuf_);
    ctx_.destroyBuffer(forceTotalBuf_);
    for (auto& rb : forceReadbackBufs_) {
        ctx_.destroyBuffer(rb);
    }
    for (auto& pb : probeReadbackBufs_) {
        ctx_.destroyBuffer(pb);
    }
    ctx_.destroyImage(macroImg_);
    for (auto& sImg : smokeImg_) {
        ctx_.destroyImage(sImg);
    }
    ctx_.destroyImage(sdfImg_);
}

void LbmSolver::updateDescriptorSets() {
    std::vector<VkWriteDescriptorSet> writes;
    std::vector<VkDescriptorBufferInfo> bufInfos;
    std::vector<VkDescriptorImageInfo> imgInfos;
    writes.reserve(32);
    bufInfos.reserve(24);
    imgInfos.reserve(10);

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
    addBuffer(initPass_.set, 1, popBufB_);
    addBuffer(initPass_.set, 2, solidMaskBuf_);
    addStorageImg(initPass_.set, 3, macroImg_);
    addStorageImg(initPass_.set, 4, smokeImg_[0]);
    addStorageImg(initPass_.set, 5, smokeImg_[1]);

    // Collide
    addBuffer(collidePass_.set, 0, popBufA_);
    addBuffer(collidePass_.set, 1, popBufB_);
    addBuffer(collidePass_.set, 2, solidMaskBuf_);

    // Stream
    addBuffer(streamPass_.set, 0, popBufA_);
    addBuffer(streamPass_.set, 1, popBufB_);
    addBuffer(streamPass_.set, 2, solidMaskBuf_);
    addBuffer(streamPass_.set, 3, linkQBuf_);
    addBuffer(streamPass_.set, 4, forceCellBuf_);

    // Reduce Pass 0 (forceCellBuf -> forcePartialBuf) & Pass 1 (forcePartialBuf -> forceTotalBuf)
    addBuffer(reducePass_.set, 0, forceCellBuf_);
    addBuffer(reducePass_.set, 1, forcePartialBuf_);
    addBuffer(reduceSet1_, 0, forcePartialBuf_);
    addBuffer(reduceSet1_, 1, forceTotalBuf_);

    // Refill
    addBuffer(refillPass_.set, 0, popBufA_);
    addBuffer(refillPass_.set, 1, popBufB_);
    addBuffer(refillPass_.set, 2, solidMaskBuf_);
    {
        imgInfos.push_back({sdfImg_.sampler, sdfImg_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = refillPass_.set;
        w.dstBinding = 3;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &imgInfos.back();
        writes.push_back(w);
    }

    // Macro & Smoke ping-pong
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t readIdx = i;
        const uint32_t writeIdx = 1u - i;
        addBuffer(macroSmokePasses_[i].set, 0, popBufA_);
        addBuffer(macroSmokePasses_[i].set, 1, solidMaskBuf_);
        addStorageImg(macroSmokePasses_[i].set, 2, macroImg_);
        addSampledImg(macroSmokePasses_[i].set, 3, smokeImg_[readIdx]);
        addStorageImg(macroSmokePasses_[i].set, 4, smokeImg_[writeIdx]);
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
                               VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               0, VK_ACCESS_TRANSFER_WRITE_BIT);

    VkBufferImageCopy imgRegion{};
    imgRegion.bufferOffset = maskBytes + qBytes;
    imgRegion.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    imgRegion.imageSubresource.mipLevel = 0;
    imgRegion.imageSubresource.baseArrayLayer = 0;
    imgRegion.imageSubresource.layerCount = 1;
    imgRegion.imageExtent = {sdfImg_.width, sdfImg_.height, 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, sdfImg_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &imgRegion);

    ctx_.transitionImageLayout(cmd, sdfImg_.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT);

    ctx_.endSingleTimeCommands(cmd);
    ctx_.destroyBuffer(staging);

    if (sdfGrid.hasPendingRefill()) {
        pendingRefill_ = true;
        sdfGrid.clearRefillFlags();
    }
}

void LbmSolver::resetFlow(const SimulationSettings& settings, float refLength, bool clearSmoke) {
    stepCount_ = 0;
    pendingRefill_ = false;
    frameSubstepCounts_ = {1, 1};
    for (auto& rb : forceReadbackBufs_) {
        std::memset(rb.mapped, 0, 2 * sizeof(float));
    }
    for (auto& pb : probeReadbackBufs_) {
        std::memset(pb.mapped, 0, 20 * sizeof(float));
    }

    const float sNu = settings.computeSNu(refLength);
    const float sGhost = 1.65f;

    LbmPushConstants pc{};
    pc.width = width_;
    pc.height = height_;
    pc.inletUx = settings.inletUx;
    pc.sNu = sNu;
    pc.sBulk = 1.40f;
    pc.sEps = 1.40f;
    pc.sGhost = sGhost;
    pc.stepCount = 0;
    pc.smokeDt = settings.smokeDt;
    pc.clearSmoke = clearSmoke ? 1u : 0u;

    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();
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

    const float sNu = settings.computeSNu(refLength);
    const float sGhost = 1.65f;

    LbmPushConstants pc{};
    pc.width = width_;
    pc.height = height_;
    pc.inletUx = settings.inletUx;
    pc.sNu = sNu;
    pc.sBulk = 1.40f;
    pc.sEps = 1.40f;
    pc.sGhost = sGhost;
    pc.stepCount = stepCount_;
    pc.smokeDt = settings.smokeDt;
    pc.clearSmoke = 0u;

    if (pendingRefill_) {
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

    for (uint32_t s = 0; s < substeps; ++s) {
        pc.stepCount = stepCount_;
        pc.accumulateForce = (s == 0u) ? 0u : 1u;

        // 1. MRT Collision (fA -> fB)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, collidePass_.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, collidePass_.pipelineLayout,
                                0, 1, &collidePass_.set, 0, nullptr);
        vkCmdPushConstants(cmd, collidePass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        insertComputeBarrier(cmd);

        // 2. Streaming + Bouzidi + Tunnel BCs + MEM accumulation into forceCellBuf (fB -> fA)
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, streamPass_.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, streamPass_.pipelineLayout,
                                0, 1, &streamPass_.set, 0, nullptr);
        vkCmdPushConstants(cmd, streamPass_.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, gx, gy, 1);
        insertComputeBarrier(cmd);

        ++stepCount_;
    }

    // 3. Parallel MEM Force Reduction once per frame over all accumulated sub-steps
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

    // Copy summed frame force to host-visible readback buffer for this frame-in-flight slot
    VkMemoryBarrier copyBarrier{};
    copyBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    copyBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    copyBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &copyBarrier, 0, nullptr, 0, nullptr);

    VkBufferCopy forceCopy{0, 0, 2 * sizeof(float)};
    vkCmdCopyBuffer(cmd, forceTotalBuf_.buffer, forceReadbackBufs_[frameIndex].buffer, 1, &forceCopy);

    // Macroscopic fields & smoke advection once per frame
    const auto& msPass = macroSmokePasses_[smokeReadIdx_];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, msPass.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, msPass.pipelineLayout,
                            0, 1, &msPass.set, 0, nullptr);
    vkCmdPushConstants(cmd, msPass.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);

    // Barrier before fragment shader samples macroImg_ and smokeImg_[writeIdx]
    VkMemoryBarrier renderBarrier{};
    renderBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    renderBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    renderBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 1, &renderBarrier, 0, nullptr, 0, nullptr);

    smokeReadIdx_ = 1u - smokeReadIdx_;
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

void LbmSolver::readbackPopulations(std::vector<float>& outF) const {
    ctx_.waitIdle();
    const VkDeviceSize byteSize = popBufA_.size;
    outF.resize(byteSize / sizeof(float));

    BufferResource staging;
    ctx_.createBuffer(byteSize, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                      staging, true);

    VkCommandBuffer cmd = ctx_.beginSingleTimeCommands();
    VkBufferCopy copy{0, 0, byteSize};
    vkCmdCopyBuffer(cmd, popBufA_.buffer, staging.buffer, 1, &copy);
    ctx_.endSingleTimeCommands(cmd);

    std::memcpy(outF.data(), staging.mapped, static_cast<size_t>(byteSize));
    ctx_.destroyBuffer(staging);
}

} // namespace wt
