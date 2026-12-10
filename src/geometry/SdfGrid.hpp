#pragma once

#include <glm/glm.hpp>
#include <cstdint>
#include <vector>

namespace wt {

class SdfGrid {
public:
    static constexpr glm::ivec2 kDirs[8] = {
        { 1,  0}, // 1: E
        { 0,  1}, // 2: N
        {-1,  0}, // 3: W
        { 0, -1}, // 4: S
        { 1,  1}, // 5: NE
        {-1,  1}, // 6: NW
        {-1, -1}, // 7: SW
        { 1, -1}  // 8: SE
    };

    SdfGrid(uint32_t width, uint32_t height);

    void resize(uint32_t width, uint32_t height);
    void clear();

    // Replaces geometry with a closed airfoil polygon (computing exact sub-grid link distances q).
    bool setAirfoilPolygon(const std::vector<glm::vec2>& polygon);

    // Replaces geometry with an analytical circular cylinder and exact sub-grid link fractions q.
    void setCylinder(glm::vec2 center, float radius);

    // Applies a swept-capsule brush or eraser stroke in grid coordinates.
    // Returns true if any cell solid state changed and needs GPU upload.
    bool applyStroke(glm::vec2 p0, glm::vec2 p1, float radius, bool erase);

    // Clears pending refill markers (value 2 -> 0) after GPU refill dispatch.
    void clearRefillFlags();

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint32_t cellCount() const { return width_ * height_; }

    const std::vector<float>& sdf() const { return sdf_; }
    const std::vector<uint32_t>& solidMask() const { return solidMask_; }
    const std::vector<float>& linkQ() const { return linkQ_; }

    bool hasPendingRefill() const { return pendingRefill_; }
    float estimateReferenceLength() const;

private:
    void recomputeLinkQRegion(int minX, int minY, int maxX, int maxY);
    void enforceTunnelMargin(int x, int y);
    bool isWallProtected(int x, int y) const;

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    std::vector<float> sdf_;
    std::vector<uint32_t> solidMask_; // 0 = fluid, 1 = solid, 2 = newly uncovered fluid
    std::vector<float> linkQ_;        // SoA: (dir - 1) * cellCount + idx, -1.0 if fluid neighbor
    bool pendingRefill_ = false;
};

} // namespace wt
