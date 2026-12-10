// Shared D2Q9 constants, moment transforms, and AA-pattern helpers for WindTunnel LBM shaders

const ivec2 C[9] = ivec2[9](
    ivec2( 0,  0), // 0: rest
    ivec2( 1,  0), // 1: E
    ivec2( 0,  1), // 2: N
    ivec2(-1,  0), // 3: W
    ivec2( 0, -1), // 4: S
    ivec2( 1,  1), // 5: NE
    ivec2(-1,  1), // 6: NW
    ivec2(-1, -1), // 7: SW
    ivec2( 1, -1)  // 8: SE
);

const int OPP[9] = int[9](0, 3, 4, 1, 2, 7, 8, 5, 6);

const float W[9] = float[9](
    4.0 / 9.0,
    1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0, 1.0 / 9.0,
    1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0
);

struct SdfStroke {
    vec2 p0;
    vec2 p1;
    float radius;
    uint erase;
    uint pad0;
    uint pad1;
};

struct CpBinSample {
    float cpUpper;
    float cpLower;
    uint hasUpper;
    uint hasLower;
};

void computeEquilibrium(float rho, vec2 u, out float feq[9]) {
    float uu = dot(u, u);
    for (int i = 0; i < 9; ++i) {
        float cu = float(C[i].x) * u.x + float(C[i].y) * u.y;
        feq[i] = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
    }
}

void computeMacroscopic(in float f[9], out float rho, out vec2 u) {
    rho = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
    vec2 j = vec2(
        (f[1] + f[5] + f[8]) - (f[3] + f[6] + f[7]),
        (f[2] + f[5] + f[6]) - (f[4] + f[7] + f[8])
    );
    rho = clamp(rho, 0.1, 10.0);
    u = j / rho;
}

// Gram-Schmidt orthogonalized D2Q9 transformation: m = M * f
// Moments: (rho, e, eps, jx, qx, jy, qy, pxx, pxy)
void toMoments(in float f[9], out float m[9]) {
    float f1234 = f[1] + f[2] + f[3] + f[4];
    float f5678 = f[5] + f[6] + f[7] + f[8];
    float f1m3  = f[1] - f[3];
    float f2m4  = f[2] - f[4];
    float f5m6m7p8 = f[5] - f[6] - f[7] + f[8];
    float f5p6m7m8 = f[5] + f[6] - f[7] - f[8];

    m[0] = f[0] + f1234 + f5678;
    m[1] = -4.0 * f[0] - f1234 + 2.0 * f5678;
    m[2] =  4.0 * f[0] - 2.0 * f1234 + f5678;
    m[3] = f1m3 + f5m6m7p8;
    m[4] = -2.0 * f1m3 + f5m6m7p8;
    m[5] = f2m4 + f5p6m7m8;
    m[6] = -2.0 * f2m4 + f5p6m7m8;
    m[7] = (f[1] + f[3]) - (f[2] + f[4]);
    m[8] = f[5] - f[6] + f[7] - f[8];
}

// Inverse transformation: f = M^-1 * m
void toPopulations(in float m[9], out float f[9]) {
    float s0 = m[0] * (1.0 / 9.0);
    float s1 = m[1] * (1.0 / 36.0);
    float s2 = m[2] * (1.0 / 36.0);
    float s3 = m[3] * (1.0 / 6.0);
    float s4 = m[4] * (1.0 / 12.0);
    float s5 = m[5] * (1.0 / 6.0);
    float s6 = m[6] * (1.0 / 12.0);
    float s7 = m[7] * 0.25;
    float s8 = m[8] * 0.25;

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

// D2Q9 Central-Moment Cumulant / Hybrid Recursive Regularized collision (Geier et al. 2015)
// Works cleanly in FP32 down to tau_nu -> 0.50002 (Re = 1e6).
// omegaNu = 1 / tau_nu, omegaBulk = sBulk, omega3 = third-order relaxation, omega4 = fourth-order relaxation.
void collideCumulantD2Q9(
    in float f[9],
    float rho,
    vec2 u,
    float omegaNu,
    float omegaBulk,
    float omega3,
    float omega4,
    out float fStar[9]
) {
    float ux = u.x;
    float uy = u.y;
    float ux2 = ux * ux;
    float uy2 = uy * uy;
    float uxy = ux * uy;

    // 1. Raw moments up to order 4 (via separable 1D Pascal transforms along x then y)
    // Nodal indices:
    //  x=-1: (3,6,7), x=0: (0,2,4), x=+1: (1,5,8)
    //  y=-1: (4,7,8), y=0: (0,1,3), y=+1: (2,5,6)
    // Central moments k_{ab} = sum_{i} f_i * (c_{ix} - ux)^a * (c_{iy} - uy)^b
    // Using shifted central velocities dx = c_{ix} - ux, dy = c_{iy} - uy:
    float dxM1 = -1.0 - ux;
    float dx0  = -ux;
    float dxP1 =  1.0 - ux;
    float dyM1 = -1.0 - uy;
    float dy0  = -uy;
    float dyP1 =  1.0 - uy;

    // 1D y-central sums per x-column: (m_x, y^0), (m_x, y^1), (m_x, y^2)
    float kxM1_0 = f[6] + f[3] + f[7];
    float kxM1_1 = dyP1 * f[6] + dy0 * f[3] + dyM1 * f[7];
    float kxM1_2 = dyP1 * dyP1 * f[6] + dy0 * dy0 * f[3] + dyM1 * dyM1 * f[7];

    float kx0_0  = f[2] + f[0] + f[4];
    float kx0_1  = dyP1 * f[2] + dy0 * f[0] + dyM1 * f[4];
    float kx0_2  = dyP1 * dyP1 * f[2] + dy0 * dy0 * f[0] + dyM1 * dyM1 * f[4];

    float kxP1_0 = f[5] + f[1] + f[8];
    float kxP1_1 = dyP1 * f[5] + dy0 * f[1] + dyM1 * f[8];
    float kxP1_2 = dyP1 * dyP1 * f[5] + dy0 * dy0 * f[1] + dyM1 * dyM1 * f[8];

    // 2D central moments kappa_{ab} (note kappa_{00}=rho, kappa_{10}=0, kappa_{01}=0)
    float k20 = dxM1 * dxM1 * kxM1_0 + dx0 * dx0 * kx0_0 + dxP1 * dxP1 * kxP1_0;
    float k02 = kxM1_2 + kx0_2 + kxP1_2;
    float k11 = dxM1 * kxM1_1 + dx0 * kx0_1 + dxP1 * kxP1_1;
    float k21 = dxM1 * dxM1 * kxM1_1 + dx0 * dx0 * kx0_1 + dxP1 * dxP1 * kxP1_1;
    float k12 = dxM1 * kxM1_2 + dx0 * kx0_2 + dxP1 * kxP1_2;
    float k22 = dxM1 * dxM1 * kxM1_2 + dx0 * dx0 * kx0_2 + dxP1 * dxP1 * kxP1_2;

    // 2. Transform central moments -> cumulants (for D2Q9: c20=k20, c02=k02, c11=k11, c21=k21, c12=k12)
    //    c22 = k22 - (k20*k02 + 2*k11*k11) / rho
    float invRho = 1.0 / rho;
    float c22 = k22 - (k20 * k02 + 2.0 * k11 * k11) * invRho;

    // 3. Relax cumulants (with Geier 2015 Galilean-invariant 2nd-order equilibria:
    //    c20_eq = c02_eq = rho/3, c11_eq = 0, c21_eq = c12_eq = 0, c22_eq = 0)
    float trace = k20 + k02;
    float diff  = k20 - k02;
    float traceEq = (2.0 / 3.0) * rho;

    float traceStar = trace - omegaBulk * (trace - traceEq);
    float diffStar  = diff * (1.0 - omegaNu);
    float c11Star   = k11 * (1.0 - omegaNu);
    float c21Star   = k21 * (1.0 - omega3);
    float c12Star   = k12 * (1.0 - omega3);
    float c22Star   = c22 * (1.0 - omega4);

    float k20Star = 0.5 * (traceStar + diffStar);
    float k02Star = 0.5 * (traceStar - diffStar);
    float k11Star = c11Star;
    float k21Star = c21Star;
    float k12Star = c12Star;
    float k22Star = c22Star + (k20Star * k02Star + 2.0 * k11Star * k11Star) * invRho;

    // 4. Inverse transform: post-collision central moments -> populations (via separable 1D inverse)
    // 1D along x first for y-central moments (y^0, y^1, y^2):
    // For basis {1, (cx-ux), (cx-ux)^2}:
    //   m_0 = fM1 + f0 + fP1
    //   m_1 = (-1 - ux)*fM1 + (-ux)*f0 + (1 - ux)*fP1 = (fP1 - fM1) - ux * m_0
    //   m_2 = (-1 - ux)^2*fM1 + ux^2*f0 + (1 - ux)^2*fP1 = (fM1 + fP1) - 2*ux*(fP1 - fM1) + ux^2*m_0
    // Solving for (fM1, f0, fP1) from (m_0, m_1, m_2):
    //   fM1 = 0.5 * (m_0 * (ux2 - ux) + m_1 * (2*ux - 1) + m_2)
    //   f0  = m_0 * (1 - ux2) - 2*ux*m_1 - m_2
    //   fP1 = 0.5 * (m_0 * (ux2 + ux) + m_1 * (2*ux + 1) + m_2)
    // Note: for b = 0,1,2: (m_0, m_1, m_2) = (k_{0b}, k_{1b}, k_{2b})!
    //   b=0: (rho, 0, k20Star)
    //   b=1: (0, k11Star, k21Star)
    //   b=2: (k02Star, k12Star, k22Star)
    float uxM = 0.5 * (ux2 - ux);
    float ux0 = 1.0 - ux2;
    float uxP = 0.5 * (ux2 + ux);
    float l1M = 0.5 * (2.0 * ux - 1.0);
    float l10 = -2.0 * ux;
    float l1P = 0.5 * (2.0 * ux + 1.0);

    // Column x = -1: y-central moments (0, 1, 2)
    float sxM1_0 = rho * uxM + 0.5 * k20Star;
    float sxM1_1 = k11Star * l1M + 0.5 * k21Star;
    float sxM1_2 = k02Star * uxM + k12Star * l1M + 0.5 * k22Star;

    // Column x = 0: y-central moments (0, 1, 2)
    float sx0_0  = rho * ux0 - k20Star;
    float sx0_1  = k11Star * l10 - k21Star;
    float sx0_2  = k02Star * ux0 + k12Star * l10 - k22Star;

    // Column x = +1: y-central moments (0, 1, 2)
    float sxP1_0 = rho * uxP + 0.5 * k20Star;
    float sxP1_1 = k11Star * l1P + 0.5 * k21Star;
    float sxP1_2 = k02Star * uxP + k12Star * l1P + 0.5 * k22Star;

    // Now 1D inverse along y for each column
    float uyM = 0.5 * (uy2 - uy);
    float uy0 = 1.0 - uy2;
    float uyP = 0.5 * (uy2 + uy);
    float m1M = 0.5 * (2.0 * uy - 1.0);
    float m10 = -2.0 * uy;
    float m1P = 0.5 * (2.0 * uy + 1.0);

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
