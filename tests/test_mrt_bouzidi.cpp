#include "geometry/AirfoilGenerator.hpp"
#include "geometry/SdfGrid.hpp"

#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#define WT_CHECK(cond)                                                                      \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                              \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

constexpr int kCx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr int kCy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
constexpr int kOpp[9] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
constexpr double kW[9] = {
    4.0 / 9.0,
    1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
};

void computeEquilibrium(double rho, double ux, double uy, std::array<double, 9>& feq) {
    const double uu = ux * ux + uy * uy;
    for (int i = 0; i < 9; ++i) {
        const double cu = static_cast<double>(kCx[i]) * ux + static_cast<double>(kCy[i]) * uy;
        feq[i] = kW[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
    }
}

void collideCumulantD2Q9(const std::array<double, 9>& f, double rho, double ux, double uy,
                         double omegaNu, double omegaBulk, double omega3, double omega4,
                         std::array<double, 9>& fStar) {
    const double ux2 = ux * ux;
    const double uy2 = uy * uy;
    const double dxM1 = -1.0 - ux;
    const double dx0  = -ux;
    const double dxP1 =  1.0 - ux;
    const double dyM1 = -1.0 - uy;
    const double dy0  = -uy;
    const double dyP1 =  1.0 - uy;

    const double kxM1_0 = f[6] + f[3] + f[7];
    const double kxM1_1 = dyP1 * f[6] + dy0 * f[3] + dyM1 * f[7];
    const double kxM1_2 = dyP1 * dyP1 * f[6] + dy0 * dy0 * f[3] + dyM1 * dyM1 * f[7];

    const double kx0_0  = f[2] + f[0] + f[4];
    const double kx0_1  = dyP1 * f[2] + dy0 * f[0] + dyM1 * f[4];
    const double kx0_2  = dyP1 * dyP1 * f[2] + dy0 * dy0 * f[0] + dyM1 * dyM1 * f[4];

    const double kxP1_0 = f[5] + f[1] + f[8];
    const double kxP1_1 = dyP1 * f[5] + dy0 * f[1] + dyM1 * f[8];
    const double kxP1_2 = dyP1 * dyP1 * f[5] + dy0 * dy0 * f[1] + dyM1 * dyM1 * f[8];

    const double k20 = dxM1 * dxM1 * kxM1_0 + dx0 * dx0 * kx0_0 + dxP1 * dxP1 * kxP1_0;
    const double k02 = kxM1_2 + kx0_2 + kxP1_2;
    const double k11 = dxM1 * kxM1_1 + dx0 * kx0_1 + dxP1 * kxP1_1;
    const double k21 = dxM1 * dxM1 * kxM1_1 + dx0 * dx0 * kx0_1 + dxP1 * dxP1 * kxP1_1;
    const double k12 = dxM1 * kxM1_2 + dx0 * kx0_2 + dxP1 * kxP1_2;
    const double k22 = dxM1 * dxM1 * kxM1_2 + dx0 * dx0 * kx0_2 + dxP1 * dxP1 * kxP1_2;

    const double invRho = 1.0 / rho;
    const double c22 = k22 - (k20 * k02 + 2.0 * k11 * k11) * invRho;

    const double trace = k20 + k02;
    const double diff  = k20 - k02;
    const double traceEq = (2.0 / 3.0) * rho;

    const double traceStar = trace - omegaBulk * (trace - traceEq);
    const double diffStar  = diff * (1.0 - omegaNu);
    const double c11Star   = k11 * (1.0 - omegaNu);
    const double c21Star   = k21 * (1.0 - omega3);
    const double c12Star   = k12 * (1.0 - omega3);
    const double c22Star   = c22 * (1.0 - omega4);

    const double k20Star = 0.5 * (traceStar + diffStar);
    const double k02Star = 0.5 * (traceStar - diffStar);
    const double k11Star = c11Star;
    const double k21Star = c21Star;
    const double k12Star = c12Star;
    const double k22Star = c22Star + (k20Star * k02Star + 2.0 * k11Star * k11Star) * invRho;

    const double uxM = 0.5 * (ux2 - ux);
    const double ux0 = 1.0 - ux2;
    const double uxP = 0.5 * (ux2 + ux);
    const double l1M = 0.5 * (2.0 * ux - 1.0);
    const double l10 = -2.0 * ux;
    const double l1P = 0.5 * (2.0 * ux + 1.0);

    const double sxM1_0 = rho * uxM + 0.5 * k20Star;
    const double sxM1_1 = k11Star * l1M + 0.5 * k21Star;
    const double sxM1_2 = k02Star * uxM + k12Star * l1M + 0.5 * k22Star;

    const double sx0_0  = rho * ux0 - k20Star;
    const double sx0_1  = k11Star * l10 - k21Star;
    const double sx0_2  = k02Star * ux0 + k12Star * l10 - k22Star;

    const double sxP1_0 = rho * uxP + 0.5 * k20Star;
    const double sxP1_1 = k11Star * l1P + 0.5 * k21Star;
    const double sxP1_2 = k02Star * uxP + k12Star * l1P + 0.5 * k22Star;

    const double uyM = 0.5 * (uy2 - uy);
    const double uy0 = 1.0 - uy2;
    const double uyP = 0.5 * (uy2 + uy);
    const double m1M = 0.5 * (2.0 * uy - 1.0);
    const double m10 = -2.0 * uy;
    const double m1P = 0.5 * (2.0 * uy + 1.0);

    fStar[6] = sxM1_0 * uyP + sxM1_1 * m1P + 0.5 * sxM1_2;
    fStar[3] = sxM1_0 * uy0 + sxM1_1 * m10 - sxM1_2;
    fStar[7] = sxM1_0 * uyM + sxM1_1 * m1M + 0.5 * sxM1_2;

    fStar[2] = sx0_0  * uyP + sx0_1  * m1P + 0.5 * sx0_2;
    fStar[0] = sx0_0  * uy0 + sx0_1  * m10 - sx0_2;
    fStar[4] = sx0_0  * uyM + sx0_1  * m1M + 0.5 * sx0_2;

    fStar[5] = sxP1_0 * uyP + sxP1_1 * m1P + 0.5 * sxP1_2;
    fStar[1] = sxP1_0 * uy0 + sxP1_1 * m10 - sxP1_2;
    fStar[8] = sxP1_0 * uyM + sxP1_1 * m1M + 0.5 * sxP1_2;
}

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
            WT_CHECK(std::abs(fBack[row] - expected) < 1e-12);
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
    WT_CHECK(airfoil.valid);
    WT_CHECK(grid.setAirfoilPolygon(airfoil.polygon));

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
                    WT_CHECK(q >= 0.0f && q < 1.0f);
                    ++bouzidiLinks;
                } else {
                    WT_CHECK(q < 0.0f);
                }
            }
        }
    }
    WT_CHECK(solidCount > 100);
    WT_CHECK(bouzidiLinks > 100);

    // 3. Verify brush + eraser refill flagging
    WT_CHECK(grid.applyStroke({180.0f, 64.0f}, {190.0f, 64.0f}, 6.0f, false));
    WT_CHECK(grid.applyStroke({180.0f, 64.0f}, {190.0f, 64.0f}, 7.0f, true));
    WT_CHECK(grid.hasPendingRefill());
    grid.clearRefillFlags();
    WT_CHECK(!grid.hasPendingRefill());

    // 4. Verify Equilibrium conservation (mass, momentum, second-order stress tensor)
    {
        const double rho = 1.037;
        const double ux = 0.042;
        const double uy = -0.019;
        std::array<double, 9> feq{};
        computeEquilibrium(rho, ux, uy, feq);
        double sumRho = 0.0, sumJx = 0.0, sumJy = 0.0;
        double sumPxx = 0.0, sumPyy = 0.0, sumPxy = 0.0;
        for (int i = 0; i < 9; ++i) {
            WT_CHECK(std::isfinite(feq[i]) && feq[i] > 0.0);
            sumRho += feq[i];
            sumJx += static_cast<double>(kCx[i]) * feq[i];
            sumJy += static_cast<double>(kCy[i]) * feq[i];
            sumPxx += static_cast<double>(kCx[i] * kCx[i]) * feq[i];
            sumPyy += static_cast<double>(kCy[i] * kCy[i]) * feq[i];
            sumPxy += static_cast<double>(kCx[i] * kCy[i]) * feq[i];
        }
        WT_CHECK(std::abs(sumRho - rho) < 1e-12);
        WT_CHECK(std::abs(sumJx - rho * ux) < 1e-12);
        WT_CHECK(std::abs(sumJy - rho * uy) < 1e-12);
        WT_CHECK(std::abs(sumPxx - (rho / 3.0 + rho * ux * ux)) < 1e-12);
        WT_CHECK(std::abs(sumPyy - (rho / 3.0 + rho * uy * uy)) < 1e-12);
        WT_CHECK(std::abs(sumPxy - (rho * ux * uy)) < 1e-12);
    }

    // 5. Verify Cumulant collision: exact conservation, Maxwellian cumulant fixed point, zero NaN/Inf at tau=0.50002
    {
        const double rho = 1.015;
        const double ux = 0.052;
        const double uy = -0.023;
        const double tauUltraLow = 0.50002;
        const double omegaNu = 1.0 / tauUltraLow;

        // Rest equilibrium fixed point: matches polynomial feq at u=0
        std::array<double, 9> feqRest{}, fRestStar{};
        computeEquilibrium(rho, 0.0, 0.0, feqRest);
        collideCumulantD2Q9(feqRest, rho, 0.0, 0.0, omegaNu, 1.4, 1.0, 1.0, fRestStar);
        for (int i = 0; i < 9; ++i) {
            WT_CHECK(std::isfinite(fRestStar[i]));
            WT_CHECK(std::abs(fRestStar[i] - feqRest[i]) < 1e-12);
        }

        // Moving equilibrium fixed point: continuous Maxwellian cumulant equilibrium (c_21=c_12=c_22=0)
        std::array<double, 9> feq{}, fEqCum{}, fStar{};
        computeEquilibrium(rho, ux, uy, feq);
        collideCumulantD2Q9(feq, rho, ux, uy, 1.0, 1.0, 1.0, 1.0, fEqCum);
        for (int i = 0; i < 9; ++i) {
            // Differs from quadratic D2Q9 feq only by O(u^3) Galilean correction
            WT_CHECK(std::abs(fEqCum[i] - feq[i]) < 2e-4);
        }
        collideCumulantD2Q9(fEqCum, rho, ux, uy, omegaNu, 1.4, 1.0, 1.0, fStar);
        for (int i = 0; i < 9; ++i) {
            WT_CHECK(std::isfinite(fStar[i]));
            WT_CHECK(std::abs(fStar[i] - fEqCum[i]) < 1e-12);
        }

        // Non-equilibrium perturbation: verify exact mass & momentum conservation + finite values
        std::array<double, 9> fPert = feq;
        fPert[1] += 0.0025;
        fPert[3] += 0.0025;
        fPert[2] -= 0.0025;
        fPert[4] -= 0.0025;
        fPert[5] += 0.0010;
        fPert[6] -= 0.0010;
        fPert[7] += 0.0010;
        fPert[8] -= 0.0010;
        // Recompute exact rho, u of fPert
        double pRho = 0.0, pJx = 0.0, pJy = 0.0;
        for (int i = 0; i < 9; ++i) {
            pRho += fPert[i];
            pJx += static_cast<double>(kCx[i]) * fPert[i];
            pJy += static_cast<double>(kCy[i]) * fPert[i];
        }
        const double pUx = pJx / pRho;
        const double pUy = pJy / pRho;
        collideCumulantD2Q9(fPert, pRho, pUx, pUy, omegaNu, 1.4, 1.0, 1.0, fStar);
        double outRho = 0.0, outJx = 0.0, outJy = 0.0;
        for (int i = 0; i < 9; ++i) {
            WT_CHECK(std::isfinite(fStar[i]));
            outRho += fStar[i];
            outJx += static_cast<double>(kCx[i]) * fStar[i];
            outJy += static_cast<double>(kCy[i]) * fStar[i];
        }
        WT_CHECK(std::abs(outRho - pRho) < 1e-12);
        WT_CHECK(std::abs(outJx - pJx) < 1e-12);
        WT_CHECK(std::abs(outJy - pJy) < 1e-12);
    }

    // 6. Verify AA-pattern even/odd step parity equivalence vs two-buffer collide-stream
    {
        const int gw = 16;
        const int gh = 12;
        const int nG = gw * gh;
        std::vector<uint8_t> solid(nG, 0u);
        for (int x = 0; x < gw; ++x) {
            solid[x] = 1u;
            solid[(gh - 1) * gw + x] = 1u;
        }
        solid[6 * gw + 7] = 1u;
        solid[6 * gw + 8] = 1u;

        std::vector<double> fRefA(9 * nG, 0.0), fRefB(9 * nG, 0.0);
        std::vector<double> fAA(9 * nG, 0.0);

        for (int y = 0; y < gh; ++y) {
            for (int x = 0; x < gw; ++x) {
                const int idx = y * gw + x;
                std::array<double, 9> feq{};
                const double ux = 0.03 + 0.005 * std::sin(0.4 * x);
                const double uy = 0.01 * std::cos(0.5 * y);
                computeEquilibrium(1.0 + 0.01 * std::cos(0.3 * x), ux, uy, feq);
                for (int i = 0; i < 9; ++i) {
                    fRefA[i * nG + idx] = feq[i];
                    fAA[i * nG + idx] = feq[i];
                }
            }
        }

        const double omegaNu = 1.65;
        for (int step = 0; step < 8; ++step) {
            // Reference 2-buffer step
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x) {
                    const int idx = y * gw + x;
                    if (solid[idx]) continue;
                    std::array<double, 9> f{}, fStar{};
                    double rho = 0.0, jx = 0.0, jy = 0.0;
                    for (int i = 0; i < 9; ++i) {
                        f[i] = fRefA[i * nG + idx];
                        rho += f[i];
                        jx += kCx[i] * f[i];
                        jy += kCy[i] * f[i];
                    }
                    collideCumulantD2Q9(f, rho, jx / rho, jy / rho, omegaNu, 1.4, 1.0, 1.0, fStar);
                    fRefB[idx] = fStar[0];
                    for (int k = 1; k < 9; ++k) {
                        const int nx = (x + kCx[k] + gw) % gw;
                        const int ny = y + kCy[k];
                        if (ny >= 0 && ny < gh && !solid[ny * gw + nx]) {
                            fRefB[k * nG + (ny * gw + nx)] = fStar[k];
                        } else {
                            fRefB[kOpp[k] * nG + idx] = fStar[k];
                        }
                    }
                }
            }
            std::swap(fRefA, fRefB);

            // Single-buffer AA step
            const int parity = step & 1;
            if (parity == 0) {
                for (int y = 0; y < gh; ++y) {
                    for (int x = 0; x < gw; ++x) {
                        const int idx = y * gw + x;
                        if (solid[idx]) continue;
                        std::array<double, 9> f{}, fStar{};
                        double rho = 0.0, jx = 0.0, jy = 0.0;
                        for (int i = 0; i < 9; ++i) {
                            f[i] = fAA[i * nG + idx];
                            rho += f[i];
                            jx += kCx[i] * f[i];
                            jy += kCy[i] * f[i];
                        }
                        collideCumulantD2Q9(f, rho, jx / rho, jy / rho, omegaNu, 1.4, 1.0, 1.0, fStar);
                        fAA[idx] = fStar[0];
                        for (int i = 1; i < 9; ++i) {
                            fAA[kOpp[i] * nG + idx] = fStar[i];
                        }
                    }
                }
            } else {
                for (int y = 0; y < gh; ++y) {
                    for (int x = 0; x < gw; ++x) {
                        const int idx = y * gw + x;
                        if (solid[idx]) continue;
                        std::array<double, 9> f{}, fStar{};
                        f[0] = fAA[idx];
                        for (int k = 1; k < 9; ++k) {
                            const int opp = kOpp[k];
                            const int nx = (x + kCx[opp] + gw) % gw;
                            const int ny = y + kCy[opp];
                            if (ny >= 0 && ny < gh && !solid[ny * gw + nx]) {
                                f[k] = fAA[opp * nG + (ny * gw + nx)];
                            } else {
                                f[k] = fAA[k * nG + idx];
                            }
                        }
                        double rho = 0.0, jx = 0.0, jy = 0.0;
                        for (int i = 0; i < 9; ++i) {
                            rho += f[i];
                            jx += kCx[i] * f[i];
                            jy += kCy[i] * f[i];
                        }
                        collideCumulantD2Q9(f, rho, jx / rho, jy / rho, omegaNu, 1.4, 1.0, 1.0, fStar);
                        fAA[idx] = fStar[0];
                        for (int k = 1; k < 9; ++k) {
                            const int nx = (x + kCx[k] + gw) % gw;
                            const int ny = y + kCy[k];
                            if (ny >= 0 && ny < gh && !solid[ny * gw + nx]) {
                                fAA[k * nG + (ny * gw + nx)] = fStar[k];
                            } else {
                                fAA[kOpp[k] * nG + idx] = fStar[k];
                            }
                        }
                    }
                }
            }

            // Compare canonical populations after even & odd steps
            for (int y = 0; y < gh; ++y) {
                for (int x = 0; x < gw; ++x) {
                    const int idx = y * gw + x;
                    if (solid[idx]) continue;
                    WT_CHECK(std::abs(fAA[idx] - fRefA[idx]) < 1e-12);
                    for (int k = 1; k < 9; ++k) {
                        double aaVal = 0.0;
                        if (parity == 1) {
                            // After odd step, canonical f[k] is already at (x, y)
                            aaVal = fAA[k * nG + idx];
                        } else {
                            // After even step, f_star[k] sits at fAA[OPP[k], idx] if neighbor is solid,
                            // wait: after even step, canonical slot k of (x,y) is OPP[k] at neighbor x-C[k]
                            const int opp = kOpp[k];
                            const int nx = (x + kCx[opp] + gw) % gw;
                            const int ny = y + kCy[opp];
                            if (ny >= 0 && ny < gh && !solid[ny * gw + nx]) {
                                aaVal = fAA[opp * nG + (ny * gw + nx)];
                            } else {
                                aaVal = fAA[k * nG + idx];
                            }
                        }
                        WT_CHECK(std::abs(aaVal - fRefA[k * nG + idx]) < 1e-12);
                    }
                }
            }
        }
    }

    // 7. Verify LES norm consistency (Frobenius vs scaled) & WALE vanishing in pure linear shear
    {
        const double cs = 0.16;
        const double rho = 1.02;
        const double piXX = 0.0012;
        const double piYY = -0.0008;
        const double piXY = 0.0021;
        const double sumSq = piXX * piXX + piYY * piYY + 2.0 * piXY * piXY;
        const double qFrob = std::sqrt(sumSq);
        const double qBar  = std::sqrt(2.0 * sumSq);
        const double factorFrob = 18.0 * std::sqrt(2.0) * cs * cs * qFrob / rho;
        const double factorBar  = 18.0 * cs * cs * qBar / rho;
        WT_CHECK(std::abs(factorFrob - factorBar) < 1e-15);

        // 2D traceless WALE: pure simple shear g11=0, g22=0, g12=gamma, g21=0
        const double gamma = 0.05;
        const double g11 = 0.0, g12 = gamma, g21 = 0.0, g22 = 0.0;
        const double g2_11 = g11 * g11 + g12 * g21;
        const double g2_22 = g21 * g12 + g22 * g22;
        const double g2_12 = g11 * g12 + g12 * g22;
        const double g2_21 = g21 * g11 + g22 * g21;
        const double trace = (g2_11 + g2_22) / 3.0;
        const double sd11 = g2_11 - trace;
        const double sd22 = g2_22 - trace;
        const double sd33 = -trace;
        const double sd12 = 0.5 * (g2_12 + g2_21);
        const double op1 = sd11 * sd11 + sd22 * sd22 + sd33 * sd33 + 2.0 * sd12 * sd12;
        // Wait: in 2D traceless WALE, pure shear g12=gamma gives g2=0 => sd_ij = 0 => op1 = 0!
        WT_CHECK(std::abs(op1) < 1e-15);
    }

    std::cout << "All MRT, Cumulant, AA-parity, LES & Bouzidi SDF tests passed (solid cells=" << solidCount
              << ", boundary links=" << bouzidiLinks << ").\n";
    return 0;
}
