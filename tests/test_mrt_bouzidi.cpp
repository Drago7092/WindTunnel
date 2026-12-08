#include "geometry/AirfoilGenerator.hpp"
#include "geometry/SdfGrid.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>

namespace {

void toMoments(const std::array<double, 9>& f, std::array<double, 9>& m) {
    double f1234 = f[1] + f[2] + f[3] + f[4];
    double f5678 = f[5] + f[6] + f[7] + f[8];
    double f1m3 = f[1] - f[3];
    double f2m4 = f[2] - f[4];
    double f5m6m7p8 = f[5] - f[6] - f[7] + f[8];
    double f5p6m7m8 = f[5] + f[6] - f[7] - f[8];

    m[0] = f[0] + f1234 + f5678;
    m[1] = -4.0 * f[0] - f1234 + 2.0 * f5678;
    m[2] = 4.0 * f[0] - 2.0 * f1234 + f5678;
    m[3] = f1m3 + f5m6m7p8;
    m[4] = -2.0 * f1m3 + f5m6m7p8;
    m[5] = f2m4 + f5p6m7m8;
    m[6] = -2.0 * f2m4 + f5p6m7m8;
    m[7] = (f[1] + f[3]) - (f[2] + f[4]);
    m[8] = f[5] - f[6] + f[7] - f[8];
}

void toPopulations(const std::array<double, 9>& m, std::array<double, 9>& f) {
    double s0 = m[0] / 9.0;
    double s1 = m[1] / 36.0;
    double s2 = m[2] / 36.0;
    double s3 = m[3] / 6.0;
    double s4 = m[4] / 12.0;
    double s5 = m[5] / 6.0;
    double s6 = m[6] / 12.0;
    double s7 = m[7] * 0.25;
    double s8 = m[8] * 0.25;

    f[0] = s0 - 4.0 * s1 + 4.0 * s2;
    f[1] = s0 - s1 - 2.0 * s2 + s3 - 2.0 * s4 + s7;
    f[2] = s0 - s1 - 2.0 * s2 + s5 - 2.0 * s6 - s7;
    f[3] = s0 - s1 - 2.0 * s2 - s3 + 2.0 * s4 + s7;
    f[4] = s0 - s1 - 2.0 * s2 - s5 + 2.0 * s6 - s7;
    f[5] = s0 + 2.0 * s1 + s2 + s3 + s4 + s5 + s6 + s8;
    f[6] = s0 + 2.0 * s1 + s2 - s3 - s4 + s5 + s6 - s8;
    f[7] = s0 + 2.0 * s1 + s2 - s3 - s4 - s5 - s6 + s8;
    f[8] = s0 + 2.0 * s1 + s2 + s3 + s4 - s5 - s6 - s8;
}

} // namespace

int main() {
    // 1. Verify M^-1 * M = I for all 9 basis vectors
    for (int col = 0; col < 9; ++col) {
        std::array<double, 9> e{};
        e[col] = 1.0;
        std::array<double, 9> m{};
        std::array<double, 9> fBack{};
        toMoments(e, m);
        toPopulations(m, fBack);
        for (int row = 0; row < 9; ++row) {
            double expected = (row == col) ? 1.0 : 0.0;
            assert(std::abs(fBack[row] - expected) < 1e-12);
        }
    }

    // 2. Verify SdfGrid airfoil placement & Bouzidi q in [0, 1)
    wt::SdfGrid grid(256, 128);
    wt::AirfoilSpec spec;
    spec.code = "2412";
    spec.chord = 80.0f;
    spec.aoaDegrees = 8.0f;
    spec.center = {80.0f, 64.0f};
    auto airfoil = wt::AirfoilGenerator::generate(spec);
    assert(airfoil.valid);
    assert(grid.setAirfoilPolygon(airfoil.polygon));

    size_t solidCount = 0;
    size_t bouzidiLinks = 0;
    const size_t nCells = grid.cellCount();
    const auto& mask = grid.solidMask();
    const auto& linkQ = grid.linkQ();

    for (uint32_t y = 0; y < grid.height(); ++y) {
        for (uint32_t x = 0; x < grid.width(); ++x) {
            const size_t idx = static_cast<size_t>(y) * grid.width() + x;
            if (mask[idx] == 1u) {
                ++solidCount;
                continue;
            }
            for (int dir = 0; dir < 8; ++dir) {
                const int nx = static_cast<int>(x) + wt::SdfGrid::kDirs[dir].x;
                const int ny = static_cast<int>(y) + wt::SdfGrid::kDirs[dir].y;
                const float q = linkQ[static_cast<size_t>(dir) * nCells + idx];
                if (nx >= 0 && nx < static_cast<int>(grid.width()) &&
                    ny >= 0 && ny < static_cast<int>(grid.height()) &&
                    mask[static_cast<size_t>(ny) * grid.width() + static_cast<size_t>(nx)] == 1u) {
                    assert(q >= 0.0f && q < 1.0f);
                    ++bouzidiLinks;
                } else {
                    assert(q < 0.0f);
                }
            }
        }
    }
    assert(solidCount > 100);
    assert(bouzidiLinks > 100);

    // 3. Verify brush + eraser refill flagging
    assert(grid.applyStroke({180.0f, 64.0f}, {190.0f, 64.0f}, 6.0f, false));
    assert(grid.applyStroke({180.0f, 64.0f}, {190.0f, 64.0f}, 7.0f, true));
    assert(grid.hasPendingRefill());
    grid.clearRefillFlags();
    assert(!grid.hasPendingRefill());

    std::cout << "All MRT & Bouzidi SDF tests passed (solid cells=" << solidCount
              << ", boundary links=" << bouzidiLinks << ").\n";
    return 0;
}
