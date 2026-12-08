// Shared D2Q9 MRT constants and helpers for WindTunnel LBM shaders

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

void computeEquilibrium(float rho, vec2 u, out float feq[9]) {
    float uu = dot(u, u);
    for (int i = 0; i < 9; ++i) {
        float cu = float(C[i].x) * u.x + float(C[i].y) * u.y;
        feq[i] = W[i] * rho * (1.0 + 3.0 * cu + 4.5 * cu * cu - 1.5 * uu);
    }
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
// M^-1 = M^T * diag(1/9, 1/36, 1/36, 1/6, 1/12, 1/6, 1/12, 1/4, 1/4)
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
