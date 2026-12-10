#include "geometry/SdfGrid.hpp"

#include <glm/common.hpp>
#include <glm/geometric.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

namespace wt {

namespace {

float distancePointToSegmentSq(glm::vec2 p, glm::vec2 a, glm::vec2 b) {
    const glm::vec2 ab = b - a;
    const float lenSq = glm::dot(ab, ab);
    if (lenSq <= 1e-12f) {
        const glm::vec2 d = p - a;
        return glm::dot(d, d);
    }
    const float t = std::clamp(glm::dot(p - a, ab) / lenSq, 0.0f, 1.0f);
    const glm::vec2 proj = a + t * ab;
    const glm::vec2 d = p - proj;
    return glm::dot(d, d);
}

// Ray p + t * d (t >= 0) vs segment a -> b. Returns true if hit with t in [0, 1).
bool raySegmentIntersect(glm::vec2 p, glm::vec2 d, glm::vec2 a, glm::vec2 b, float& outT) {
    const glm::vec2 v = b - a;
    const float denom = d.x * v.y - d.y * v.x;
    if (std::abs(denom) < 1e-9f) {
        return false;
    }
    const glm::vec2 ap = a - p;
    const float t = (ap.x * v.y - ap.y * v.x) / denom;
    const float u = (ap.x * d.y - ap.y * d.x) / denom;
    if (t >= 0.0f && t < 1.0f && u >= -1e-6f && u <= 1.0f + 1e-6f) {
        outT = t;
        return true;
    }
    return false;
}

bool pointInPolygon(glm::vec2 p, const std::vector<glm::vec2>& poly) {
    bool inside = false;
    const size_t n = poly.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        const glm::vec2& a = poly[j];
        const glm::vec2& b = poly[i];
        const bool intersect = ((a.y > p.y) != (b.y > p.y)) &&
                               (p.x < (b.x - a.x) * (p.y - a.y) / ((b.y - a.y) + 1e-12f) + a.x);
        if (intersect) {
            inside = !inside;
        }
    }
    return inside;
}

} // namespace

SdfGrid::SdfGrid(uint32_t width, uint32_t height) {
    resize(width, height);
}

void SdfGrid::resize(uint32_t width, uint32_t height) {
    width_ = width;
    height_ = height;
    const size_t n = static_cast<size_t>(width_) * height_;
    sdf_.assign(n, 1000.0f);
    solidMask_.assign(n, 0u);
    linkQ_.assign(8 * n, -1.0f);
    pendingRefill_ = false;
}

void SdfGrid::clear() {
    bool hadSolid = false;
    const size_t n = cellCount();
    for (size_t i = 0; i < n; ++i) {
        if (solidMask_[i] == 1u) {
            solidMask_[i] = 2u;
            hadSolid = true;
        }
        sdf_[i] = 1000.0f;
    }
    std::fill(linkQ_.begin(), linkQ_.end(), -1.0f);
    pendingRefill_ = pendingRefill_ || hadSolid;
}

bool SdfGrid::isWallProtected(int x, int /*y*/) const {
    return x <= 2 || x >= static_cast<int>(width_) - 3;
}

void SdfGrid::enforceTunnelMargin(int x, int y) {
    if (isWallProtected(x, y)) {
        const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
        if (solidMask_[idx] == 1u) {
            solidMask_[idx] = 2u;
            pendingRefill_ = true;
        }
        sdf_[idx] = std::max(sdf_[idx], 2.0f);
    }
}

bool SdfGrid::setAirfoilPolygon(const std::vector<glm::vec2>& polygon) {
    if (polygon.size() < 3) {
        return false;
    }

    const size_t nCells = cellCount();
    glm::vec2 bmin(std::numeric_limits<float>::max());
    glm::vec2 bmax(std::numeric_limits<float>::lowest());
    for (const auto& pt : polygon) {
        bmin = glm::min(bmin, pt);
        bmax = glm::max(bmax, pt);
    }

    const int pad = 24;
    const int minX = std::max(0, static_cast<int>(std::floor(bmin.x)) - pad);
    const int minY = std::max(0, static_cast<int>(std::floor(bmin.y)) - pad);
    const int maxX = std::min(static_cast<int>(width_) - 1, static_cast<int>(std::ceil(bmax.x)) + pad);
    const int maxY = std::min(static_cast<int>(height_) - 1, static_cast<int>(std::ceil(bmax.y)) + pad);

    // Clear existing solid cells cleanly (marking newly uncovered ones for refill)
    for (size_t i = 0; i < nCells; ++i) {
        if (solidMask_[i] == 1u) {
            solidMask_[i] = 2u;
            pendingRefill_ = true;
        }
        sdf_[i] = 1000.0f;
    }
    std::fill(linkQ_.begin(), linkQ_.end(), -1.0f);

    const size_t nVerts = polygon.size();
    struct SegBox {
        glm::vec2 a;
        glm::vec2 b;
        float minX, minY, maxX, maxY;
    };
    std::vector<SegBox> segs;
    segs.reserve(nVerts);
    for (size_t i = 0, j = nVerts - 1; i < nVerts; j = i++) {
        const glm::vec2& a = polygon[j];
        const glm::vec2& b = polygon[i];
        segs.push_back({
            a, b,
            std::min(a.x, b.x), std::min(a.y, b.y),
            std::max(a.x, b.x), std::max(a.y, b.y)
        });
    }

    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            if (isWallProtected(x, y)) {
                sdf_[idx] = 10.0f;
                continue;
            }
            const glm::vec2 p(static_cast<float>(x), static_cast<float>(y));
            float minDistSq = std::numeric_limits<float>::max();
            for (const auto& s : segs) {
                const float dx = (p.x < s.minX) ? (s.minX - p.x) : ((p.x > s.maxX) ? (p.x - s.maxX) : 0.0f);
                const float dy = (p.y < s.minY) ? (s.minY - p.y) : ((p.y > s.maxY) ? (p.y - s.maxY) : 0.0f);
                if (dx * dx + dy * dy >= minDistSq) {
                    continue;
                }
                const float d2 = distancePointToSegmentSq(p, s.a, s.b);
                if (d2 < minDistSq) {
                    minDistSq = d2;
                }
            }
            const bool inside = pointInPolygon(p, polygon);
            const float dist = std::sqrt(minDistSq);
            sdf_[idx] = inside ? -dist : dist;

            if (inside) {
                solidMask_[idx] = 1u;
            } else if (solidMask_[idx] == 2u) {
                // Remains marked for refill
            }
        }
    }

    // Compute exact analytical ray-polygon sub-grid link distances q in [0, 1)
    const int qMinX = std::max(0, minX - 1);
    const int qMinY = std::max(0, minY - 1);
    const int qMaxX = std::min(static_cast<int>(width_) - 1, maxX + 1);
    const int qMaxY = std::min(static_cast<int>(height_) - 1, maxY + 1);

    for (int y = qMinY; y <= qMaxY; ++y) {
        for (int x = qMinX; x <= qMaxX; ++x) {
            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            if (solidMask_[idx] == 1u) {
                continue;
            }
            const glm::vec2 pf(static_cast<float>(x), static_cast<float>(y));
            for (int dir = 0; dir < 8; ++dir) {
                const int nx = x + kDirs[dir].x;
                const int ny = y + kDirs[dir].y;
                if (nx < 0 || nx >= static_cast<int>(width_) || ny < 0 || ny >= static_cast<int>(height_)) {
                    continue;
                }
                const size_t nIdx = static_cast<size_t>(ny) * width_ + static_cast<size_t>(nx);
                if (solidMask_[nIdx] != 1u) {
                    continue;
                }

                // Exact ray-polygon intersection along link vector c_i
                const glm::vec2 d(static_cast<float>(kDirs[dir].x), static_cast<float>(kDirs[dir].y));
                float bestT = std::numeric_limits<float>::max();
                bool hit = false;
                for (size_t i = 0, j = nVerts - 1; i < nVerts; j = i++) {
                    float t = 0.0f;
                    if (raySegmentIntersect(pf, d, polygon[j], polygon[i], t)) {
                        if (t < bestT) {
                            bestT = t;
                            hit = true;
                        }
                    }
                }
                if (!hit) {
                    const float sf = sdf_[idx];
                    const float ss = sdf_[nIdx];
                    const float denom = sf - ss;
                    bestT = (denom > 1e-6f) ? (sf / denom) : 0.5f;
                }
                linkQ_[static_cast<size_t>(dir) * nCells + idx] = std::clamp(bestT, 0.0f, 0.9999f);
            }
        }
    }

    return true;
}

bool SdfGrid::applyStroke(glm::vec2 p0, glm::vec2 p1, float radius, bool erase) {
    const float r = std::max(radius, 1.0f);
    const int haloPad = 18;
    const int pad = static_cast<int>(std::ceil(r)) + haloPad + 2;
    const int minX = std::max(0, static_cast<int>(std::floor(std::min(p0.x, p1.x))) - pad);
    const int minY = std::max(0, static_cast<int>(std::floor(std::min(p0.y, p1.y))) - pad);
    const int maxX = std::min(static_cast<int>(width_) - 1, static_cast<int>(std::ceil(std::max(p0.x, p1.x))) + pad);
    const int maxY = std::min(static_cast<int>(height_) - 1, static_cast<int>(std::ceil(std::max(p0.y, p1.y))) + pad);

    if (minX > maxX || minY > maxY) {
        return false;
    }

    bool changed = false;
    bool addedSolid = false;
    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            if (isWallProtected(x, y)) {
                continue;
            }
            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            const glm::vec2 p(static_cast<float>(x), static_cast<float>(y));
            const float dCapsule = std::sqrt(distancePointToSegmentSq(p, p0, p1)) - r;

            const float oldSdf = sdf_[idx];
            const float newSdf = erase ? std::max(oldSdf, -dCapsule) : std::min(oldSdf, dCapsule);
            if (newSdf != oldSdf) {
                sdf_[idx] = newSdf;
                changed = true;
            }

            const bool wasSolid = (solidMask_[idx] == 1u);
            const bool nowSolid = (newSdf <= 0.0f);
            if (!wasSolid && nowSolid) {
                solidMask_[idx] = 1u;
                addedSolid = true;
                changed = true;
            } else if (wasSolid && !nowSolid) {
                solidMask_[idx] = 2u; // Flag for GPU equilibrium refill
                pendingRefill_ = true;
                changed = true;
            }
        }
    }

    // Mark an 18-cell fluid halo around newly painted solid for divergence-free doublet pre-conditioning
    if (addedSolid) {
        const int hMinX = std::max(0, minX);
        const int hMinY = std::max(0, minY);
        const int hMaxX = std::min(static_cast<int>(width_) - 1, maxX);
        const int hMaxY = std::min(static_cast<int>(height_) - 1, maxY);
        for (int y = hMinY; y <= hMaxY; ++y) {
            for (int x = hMinX; x <= hMaxX; ++x) {
                const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
                if (solidMask_[idx] == 0u && sdf_[idx] > 0.0f && sdf_[idx] <= static_cast<float>(haloPad)) {
                    solidMask_[idx] = 3u;
                    pendingRefill_ = true;
                }
            }
        }
    }

    if (changed) {
        recomputeLinkQRegion(minX - 1, minY - 1, maxX + 1, maxY + 1);
    }
    return changed;
}

void SdfGrid::recomputeLinkQRegion(int minX, int minY, int maxX, int maxY) {
    const int x0 = std::max(0, minX);
    const int y0 = std::max(0, minY);
    const int x1 = std::min(static_cast<int>(width_) - 1, maxX);
    const int y1 = std::min(static_cast<int>(height_) - 1, maxY);
    const size_t nCells = cellCount();

    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            const bool isSolid = (solidMask_[idx] == 1u);
            for (int dir = 0; dir < 8; ++dir) {
                const size_t qOffset = static_cast<size_t>(dir) * nCells + idx;
                if (isSolid) {
                    linkQ_[qOffset] = -1.0f;
                    continue;
                }
                const int nx = x + kDirs[dir].x;
                const int ny = y + kDirs[dir].y;
                if (nx < 0 || nx >= static_cast<int>(width_) || ny < 0 || ny >= static_cast<int>(height_)) {
                    linkQ_[qOffset] = -1.0f;
                    continue;
                }
                const size_t nIdx = static_cast<size_t>(ny) * width_ + static_cast<size_t>(nx);
                if (solidMask_[nIdx] != 1u) {
                    linkQ_[qOffset] = -1.0f;
                } else {
                    const float sf = std::max(sdf_[idx], 0.0f);
                    const float ss = std::min(sdf_[nIdx], 0.0f);
                    const float denom = sf - ss;
                    const float q = (denom > 1e-6f) ? (sf / denom) : 0.5f;
                    linkQ_[qOffset] = std::clamp(q, 0.0f, 0.9999f);
                }
            }
        }
    }
}

void SdfGrid::setCylinder(glm::vec2 center, float radius) {
    const size_t nCells = cellCount();
    std::fill(solidMask_.begin(), solidMask_.end(), 0u);
    std::fill(linkQ_.begin(), linkQ_.end(), -1.0f);
    pendingRefill_ = false;

    const float r = std::max(radius, 1.0f);
    const float rSq = r * r;

    for (uint32_t y = 0; y < height_; ++y) {
        for (uint32_t x = 0; x < width_; ++x) {
            const size_t idx = static_cast<size_t>(y) * width_ + x;
            const glm::vec2 p(static_cast<float>(x), static_cast<float>(y));
            const float d = glm::length(p - center) - r;
            sdf_[idx] = d;
            if (d <= 0.0f) {
                solidMask_[idx] = 1u;
            }
        }
    }

    const int minX = std::max(0, static_cast<int>(std::floor(center.x - r)) - 2);
    const int minY = std::max(0, static_cast<int>(std::floor(center.y - r)) - 2);
    const int maxX = std::min(static_cast<int>(width_) - 1, static_cast<int>(std::ceil(center.x + r)) + 2);
    const int maxY = std::min(static_cast<int>(height_) - 1, static_cast<int>(std::ceil(center.y + r)) + 2);

    for (int y = minY; y <= maxY; ++y) {
        for (int x = minX; x <= maxX; ++x) {
            const size_t idx = static_cast<size_t>(y) * width_ + static_cast<size_t>(x);
            if (solidMask_[idx] == 1u) {
                continue;
            }
            const glm::vec2 p = glm::vec2(static_cast<float>(x), static_cast<float>(y)) - center;
            const float c = glm::dot(p, p) - rSq;
            for (int dir = 0; dir < 8; ++dir) {
                const int nx = x + kDirs[dir].x;
                const int ny = y + kDirs[dir].y;
                if (nx < 0 || nx >= static_cast<int>(width_) || ny < 0 || ny >= static_cast<int>(height_)) {
                    continue;
                }
                const size_t nIdx = static_cast<size_t>(ny) * width_ + static_cast<size_t>(nx);
                if (solidMask_[nIdx] != 1u) {
                    continue;
                }
                const glm::vec2 ci(static_cast<float>(kDirs[dir].x), static_cast<float>(kDirs[dir].y));
                const float a = glm::dot(ci, ci);
                const float b = glm::dot(p, ci);
                const float disc = std::max(b * b - a * c, 0.0f);
                const float q = (-b - std::sqrt(disc)) / a;
                linkQ_[static_cast<size_t>(dir) * nCells + idx] = std::clamp(q, 0.0f, 0.9999f);
            }
        }
    }
}

void SdfGrid::clearRefillFlags() {
    for (uint32_t& s : solidMask_) {
        if (s == 2u || s == 3u) {
            s = 0u;
        }
    }
    pendingRefill_ = false;
}

float SdfGrid::estimateReferenceLength() const {
    int minY = static_cast<int>(height_);
    int maxY = -1;
    int minX = static_cast<int>(width_);
    int maxX = -1;
    for (uint32_t y = 0; y < height_; ++y) {
        for (uint32_t x = 0; x < width_; ++x) {
            if (solidMask_[static_cast<size_t>(y) * width_ + x] == 1u) {
                minX = std::min(minX, static_cast<int>(x));
                maxX = std::max(maxX, static_cast<int>(x));
                minY = std::min(minY, static_cast<int>(y));
                maxY = std::max(maxY, static_cast<int>(y));
            }
        }
    }
    if (maxX < minX) {
        return 100.0f;
    }
    return std::max({static_cast<float>(maxX - minX + 1), static_cast<float>(maxY - minY + 1), 16.0f});
}

} // namespace wt
