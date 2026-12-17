// Boundary condition & Galilean-invariant MEM force helpers for lbm_step_aa.comp.
// Expects lbm_common.glsl, PushConstants `pc`, and descriptor bindings (fBuf, solidMask,
// linkQ, outletIn, outletOut) to be declared before #include "lbm_bc.glsl".

// Wen et al. (2014) Galilean-invariant Momentum Exchange Method (matches Ladd 1994 when uw = 0).
void accumulateLinkForce(
    vec2 ci,
    vec2 uw,
    vec2 xw,
    float fOutLink,
    float fInLink,
    inout vec2 localForce,
    inout float localTorque
) {
    vec2 linkForce = (ci - uw) * fOutLink + (ci + uw) * fInLink;
    localForce += linkForce;
    vec2 r = xw - vec2(pc.refCenterX, pc.refCenterY);
    localTorque += r.x * linkForce.y - r.y * linkForce.x;
}

void bcPreCollision(
    int x,
    int y,
    uint idx,
    uint cellCount,
    inout float f[9],
    inout vec2 localForce,
    inout float localTorque
) {
    int Nx = int(pc.width);
    int Ny = int(pc.height);

    // 1. Second-order Bouzidi linear interpolated bounce-back for q < 0.5
    //    (with half-way bounce-back fallback when x_ff is solid or out-of-bounds).
    for (int k = 1; k < 9; ++k) {
        int i = OPP[k]; // Direction from x_f to solid neighbor x_n
        ivec2 xn = ivec2(x, y) + C[i];
        if (xn.x < 0 || xn.x >= Nx || xn.y < 0 || xn.y >= Ny) {
            continue;
        }
        uint nIdx = uint(xn.y) * pc.width + uint(xn.x);
        if (solidMask[nIdx] != 1u) {
            continue;
        }
        float q = linkQ[uint(i - 1) * cellCount + idx];
        if (q < 0.0 || q >= 0.5) {
            continue;
        }

        float fStarI = f[k]; // Post-collision f*_i(x_f, t-1) stored in slot k
        float fNewK = fStarI;
        ivec2 xff = ivec2(x, y) - C[i];
        if (xff.x >= 0 && xff.x < Nx && xff.y >= 0 && xff.y < Ny) {
            uint ffIdx = uint(xff.y) * pc.width + uint(xff.x);
            if (solidMask[ffIdx] != 1u) {
                float fStarI_ff = (pc.stepParity == 0u)
                    ? f[i]
                    : fBuf[uint(k) * cellCount + ffIdx];
                fNewK = 2.0 * q * fStarI + (1.0 - 2.0 * q) * fStarI_ff;
            }
        }
        f[k] = fNewK;

        vec2 xw = vec2(float(x), float(y)) + q * vec2(C[i]);
        accumulateLinkForce(vec2(C[i]), vec2(0.0), xw, fStarI, fNewK, localForce, localTorque);
    }

    if (pc.boundaryMode == 1u) {
        return;
    }

    // 2. Left Boundary (x == 0): Regularized Zou-He velocity inlet (Latt & Chopard 2008)
    if (x == 0) {
        float uIn = pc.inletUx;
        if (pc.boundaryMode == 2u) {
            float yn = (float(y) + 0.5) / float(Ny);
            uIn = 4.0 * pc.inletUx * yn * (1.0 - yn);
        }
        float rhoIn = (f[0] + f[2] + f[4] + 2.0 * (f[3] + f[6] + f[7])) / max(1.0 - uIn, 0.1);
        float feqIn[9];
        computeEquilibrium(rhoIn, vec2(uIn, 0.0), feqIn);

        float fneq[9];
        fneq[0] = f[0] - feqIn[0];
        fneq[2] = f[2] - feqIn[2];
        fneq[3] = f[3] - feqIn[3];
        fneq[4] = f[4] - feqIn[4];
        fneq[6] = f[6] - feqIn[6];
        fneq[7] = f[7] - feqIn[7];
        fneq[1] = fneq[3];
        fneq[5] = fneq[7];
        fneq[8] = fneq[6];

        float pxx = 0.0;
        float pyy = 0.0;
        float pxy = 0.0;
        for (int ii = 0; ii < 9; ++ii) {
            pxx += float(C[ii].x * C[ii].x) * fneq[ii];
            pyy += float(C[ii].y * C[ii].y) * fneq[ii];
            pxy += float(C[ii].x * C[ii].y) * fneq[ii];
        }
        for (int ii = 0; ii < 9; ++ii) {
            float qxx = float(C[ii].x * C[ii].x) - (1.0 / 3.0);
            float qyy = float(C[ii].y * C[ii].y) - (1.0 / 3.0);
            float qxy = float(C[ii].x * C[ii].y);
            f[ii] = feqIn[ii] + 4.5 * W[ii] * (qxx * pxx + qyy * pyy + 2.0 * qxy * pxy);
        }
    }

    // 3. Right Boundary (x == Nx - 1)
    if (x == Nx - 1 && Nx >= 2) {
        vec4 fPrev = outletIn[uint(y)];
        vec4 leftData = outletIn[pc.height + uint(y)];
        float lambda = leftData.w;
        float invOnePlusL = 1.0 / (1.0 + lambda);

        if (pc.validationMode == 0u && pc.boundaryMode == 0u) {
            // Interactive WindTunnel Mode: Regularized LODI Characteristic Non-Reflecting Outflow
            // Combines outgoing convective transverse velocity with an exact 1D Riemann invariant
            // (R_- = (rho_b - 1) - sqrt(3)*(ux_b - u0) = -sigma * (rho_prev - 1)) so both
            // acoustic waves (c_s) and fast vortices exit smoothly with near-zero reflection.
            float fConv3 = (fPrev.x + lambda * leftData.x) * invOnePlusL;
            float fConv6 = (fPrev.y + lambda * leftData.y) * invOnePlusL;
            float fConv7 = (fPrev.z + lambda * leftData.z) * invOnePlusL;

            float fTmp[9];
            fTmp[0] = f[0]; fTmp[1] = f[1]; fTmp[2] = f[2];
            fTmp[3] = fConv3; fTmp[4] = f[4]; fTmp[5] = f[5];
            fTmp[6] = fConv6; fTmp[7] = fConv7; fTmp[8] = f[8];
            float rhoConv;
            vec2 uConv;
            computeMacroscopic(fTmp, rhoConv, uConv);

            float uyB = (y == 0 || y == Ny - 1) ? 0.0 : clamp(uConv.y, -0.25, 0.25);
            float S0 = f[0] + f[2] + f[4];
            float SPlus = f[1] + f[5] + f[8];
            float S = S0 + 2.0 * SPlus;

            const float invSqrt3 = 0.57735027;
            float rhoPrev = (fPrev.w > 0.1) ? fPrev.w : rhoConv;
            float rAnchor = 0.06 * (rhoPrev - 1.0);

            float a = invSqrt3;
            float b = 1.0 + pc.inletUx + (rAnchor - 1.0) * invSqrt3;
            float c = -S;
            float disc = max(b * b - 4.0 * a * c, 0.0);
            float rhoB = clamp((-b + sqrt(disc)) / (2.0 * a), 0.70, 1.30);
            float uxB = clamp(pc.inletUx + (rhoB - 1.0 + rAnchor) * invSqrt3,
                              0.15 * pc.inletUx, 0.40);

            float feqB[9];
            computeEquilibrium(rhoB, vec2(uxB, uyB), feqB);

            float fneq[9];
            fneq[0] = f[0] - feqB[0];
            fneq[1] = f[1] - feqB[1];
            fneq[2] = f[2] - feqB[2];
            fneq[4] = f[4] - feqB[4];
            fneq[5] = f[5] - feqB[5];
            fneq[8] = f[8] - feqB[8];
            fneq[3] = fneq[1];
            fneq[7] = fneq[5];
            fneq[6] = fneq[8];

            // Dynamic Lou-LODI blend: stays pure Lou (0.0) in gentle steady wakes, and
            // smoothly activates 100% LODI characteristic non-reflecting outflow when strong
            // turbulent pressure or velocity waves reach the exit plane.
            float waveMag = abs(rhoB - 1.0) / max(pc.inletUx * pc.inletUx, 1e-4)
                          + length(vec2(uxB - pc.inletUx, uyB)) / max(pc.inletUx, 1e-3);
            float lodiWeight = smoothstep(0.42, 0.90, waveMag);

            float pxx = 0.0;
            float pyy = 0.0;
            float pxy = 0.0;
            for (int ii = 0; ii < 9; ++ii) {
                pxx += float(C[ii].x * C[ii].x) * fneq[ii];
                pyy += float(C[ii].y * C[ii].y) * fneq[ii];
                pxy += float(C[ii].x * C[ii].y) * fneq[ii];
            }
            float fLodi[9];
            for (int ii = 0; ii < 9; ++ii) {
                float qxx = float(C[ii].x * C[ii].x) - (1.0 / 3.0);
                float qyy = float(C[ii].y * C[ii].y) - (1.0 / 3.0);
                float qxy = float(C[ii].x * C[ii].y);
                fLodi[ii] = feqB[ii] + 4.5 * W[ii] * (qxx * pxx + qyy * pyy + 2.0 * qxy * pxy);
            }
            f[3] = mix(fConv3, fLodi[3], lodiWeight);
            f[6] = mix(fConv6, fLodi[6], lodiWeight);
            f[7] = mix(fConv7, fLodi[7], lodiWeight);

            float rhoOut = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
            float sigmaOut = 0.001 * (1.0 - 0.5 * lodiWeight);
            float dRho = sigmaOut * (1.0 - rhoOut);
            for (int ii = 0; ii < 9; ++ii) {
                f[ii] += W[ii] * dRho;
            }
        } else {
            // Validation / Channel Mode: Exact Lou et al. (2013) convective outflow + weak static pressure anchor
            f[3] = (fPrev.x + lambda * leftData.x) * invOnePlusL;
            f[6] = (fPrev.y + lambda * leftData.y) * invOnePlusL;
            f[7] = (fPrev.z + lambda * leftData.z) * invOnePlusL;

            if (pc.boundaryMode == 0u) {
                float rhoOut = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
                float dRho = 0.001 * (1.0 - rhoOut);
                for (int ii = 0; ii < 9; ++ii) {
                    f[ii] += W[ii] * dRho;
                }
            }
        }
    }
}

void bcPostCollision(
    int x,
    int y,
    uint idx,
    uint cellCount,
    in float f[9],
    in float fStar[9],
    inout vec2 localForce,
    inout float localTorque
) {
    int Nx = int(pc.width);
    int Ny = int(pc.height);

    // 1. AA-pattern store / stream-on-write
    if (pc.stepParity == 0u) {
        for (int i = 0; i < 9; ++i) {
            fBuf[uint(OPP[i]) * cellCount + idx] = fStar[i];
        }
    } else {
        fBuf[idx] = fStar[0];
        for (int i = 1; i < 9; ++i) {
            ivec2 xn = ivec2(x, y) + C[i];
            if (xn.x >= 0 && xn.x < Nx && xn.y >= 0 && xn.y < Ny) {
                uint nIdx = uint(xn.y) * pc.width + uint(xn.x);
                if (solidMask[nIdx] != 1u) {
                    fBuf[uint(i) * cellCount + nIdx] = fStar[i];
                    continue;
                }
            }
            int k = OPP[i];
            fBuf[uint(k) * cellCount + idx] = fStar[i];
        }
    }

    // 2. Second-order Bouzidi interpolation for q >= 0.5 + MEM force & torque
    for (int i = 1; i < 9; ++i) {
        ivec2 xn = ivec2(x, y) + C[i];
        if (xn.x < 0 || xn.x >= Nx || xn.y < 0 || xn.y >= Ny) {
            continue;
        }
        uint nIdx = uint(xn.y) * pc.width + uint(xn.x);
        if (solidMask[nIdx] != 1u) {
            continue;
        }
        float q = linkQ[uint(i - 1) * cellCount + idx];
        if (q >= 0.5) {
            int k = OPP[i];
            float inv2q = 1.0 / (2.0 * q);
            float fNewK = inv2q * fStar[i] + (2.0 * q - 1.0) * inv2q * fStar[k];
            fBuf[uint(k) * cellCount + idx] = fNewK;

            vec2 xw = vec2(float(x), float(y)) + q * vec2(C[i]);
            accumulateLinkForce(vec2(C[i]), vec2(0.0), xw, fStar[i], fNewK, localForce, localTorque);
        }
    }

    // 3. Domain wall boundary overrides (written directly into incoming slots at idx)
    if (pc.boundaryMode == 1u) {
        // Lid-driven cavity: half-way bounce-back on left/right/bottom walls, moving top lid
        if (x == 0) {
            fBuf[1u * cellCount + idx] = fStar[3];
            fBuf[5u * cellCount + idx] = fStar[7];
            fBuf[8u * cellCount + idx] = fStar[6];
        } else if (x == Nx - 1) {
            fBuf[3u * cellCount + idx] = fStar[1];
            fBuf[6u * cellCount + idx] = fStar[8];
            fBuf[7u * cellCount + idx] = fStar[5];
        }
        if (y == 0) {
            fBuf[2u * cellCount + idx] = fStar[4];
            fBuf[5u * cellCount + idx] = fStar[7];
            fBuf[6u * cellCount + idx] = fStar[8];
        } else if (y == Ny - 1 && x > 0 && x < Nx - 1) {
            float uLid = pc.inletUx;
            fBuf[4u * cellCount + idx] = fStar[2];
            fBuf[7u * cellCount + idx] = fStar[5] - (1.0 / 6.0) * uLid;
            fBuf[8u * cellCount + idx] = fStar[6] + (1.0 / 6.0) * uLid;
        } else if (y == Ny - 1) {
            fBuf[4u * cellCount + idx] = fStar[2];
            fBuf[7u * cellCount + idx] = fStar[5];
            fBuf[8u * cellCount + idx] = fStar[6];
        }
    } else {
        if (pc.boundaryMode == 2u) {
            // Channel Poiseuille: no-slip half-way bounce-back on top/bottom walls
            if (y == 0) {
                fBuf[2u * cellCount + idx] = fStar[4];
                fBuf[5u * cellCount + idx] = fStar[7];
                fBuf[6u * cellCount + idx] = fStar[8];
            } else if (y == Ny - 1) {
                fBuf[4u * cellCount + idx] = fStar[2];
                fBuf[7u * cellCount + idx] = fStar[5];
                fBuf[8u * cellCount + idx] = fStar[6];
            }
        } else {
            // WindTunnel: free-slip top/bottom walls
            if (y == 0) {
                fBuf[2u * cellCount + idx] = fStar[4];
                fBuf[5u * cellCount + idx] = fStar[8];
                fBuf[6u * cellCount + idx] = fStar[7];
            } else if (y == Ny - 1) {
                fBuf[4u * cellCount + idx] = fStar[2];
                fBuf[7u * cellCount + idx] = fStar[6];
                fBuf[8u * cellCount + idx] = fStar[5];
            }
        }

        // 4. Preserve incoming boundary populations for readback/macro and stage outlet history
        if (x == 0) {
            fBuf[1u * cellCount + idx] = f[1];
            fBuf[5u * cellCount + idx] = f[5];
            fBuf[8u * cellCount + idx] = f[8];
        }
        if (Nx >= 2) {
            if (x == Nx - 1) {
                fBuf[3u * cellCount + idx] = f[3];
                fBuf[6u * cellCount + idx] = f[6];
                fBuf[7u * cellCount + idx] = f[7];
                float rhoExit = f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7] + f[8];
                outletOut[uint(y)] = vec4(f[3], f[6], f[7], rhoExit);
            } else if (x == Nx - 2) {
                float lambda = pc.inletUx;
                if (pc.boundaryMode == 2u) {
                    lambda = clamp((2.0 / 3.0) * pc.inletUx, 0.005, 0.30);
                } else {
                    lambda = clamp(pc.inletUx, 0.01, 0.35);
                }
                outletOut[pc.height + uint(y)] = vec4(fStar[3], fStar[6], fStar[7], lambda);
            }
        }
    }
}
