#pragma once

#include <algorithm>
#include <cstdint>

namespace wt {

enum class VisualizationMode : uint32_t {
    VelocityMagnitude = 0,
    Vorticity = 1,
    Pressure = 2,
    SmokeTracers = 3
};

enum class DrawToolMode : uint32_t {
    None = 0,
    Brush = 1,
    Eraser = 2,
    Probe = 3
};

struct SimulationSettings {
    static constexpr float kMinSpeedMps = 5.0f;
    static constexpr float kMaxSpeedMps = 200.0f;
    static constexpr float kMinInletUx = 0.035f;
    static constexpr float kMaxInletUx = 0.20f;
    static constexpr float kSqrt3 = 1.7320508f;
    static constexpr float kSpeedOfSoundMps = 340.29f; // Sea-level ISA air

    float inletSpeedMps = 50.0f;    // Physical wind-tunnel airspeed (m/s)
    float inletUx = 0.035f + (0.20f - 0.035f) * ((50.0f - 5.0f) / 195.0f);
    float reynoldsNumber = 2000.0f;   // Re = u0 * L_ref / nu
    int substepsPerFrame = 20;      // LBM iterations per rendered frame (10..50)
    float forceEmaAlpha = 0.10f;    // EMA smoothing factor for CL/CD (lower = smoother)
    bool paused = false;

    VisualizationMode visMode = VisualizationMode::VelocityMagnitude;
    float colorScale = 1.6f;
    float smokeDt = 14.0f;

    float speedMetersPerSecond() const {
        return inletSpeedMps;
    }

    void setSpeedMetersPerSecond(float mps) {
        inletSpeedMps = std::clamp(mps, kMinSpeedMps, kMaxSpeedMps);
        const float t = (inletSpeedMps - kMinSpeedMps) / (kMaxSpeedMps - kMinSpeedMps);
        inletUx = kMinInletUx + (kMaxInletUx - kMinInletUx) * t;
    }

    float physicalMach() const {
        return inletSpeedMps / kSpeedOfSoundMps;
    }

    float latticeMach() const {
        return inletUx * kSqrt3;
    }

    float computeViscosity(float refLength) const {
        return (inletUx * std::max(refLength, 1.0f)) / std::max(reynoldsNumber, 1.0f);
    }

    float computeTauNu(float refLength) const {
        return 3.0f * computeViscosity(refLength) + 0.5f;
    }

    float computeSNu(float refLength) const {
        const float tau = std::max(computeTauNu(refLength), 0.5005f);
        return std::min(1.0f / tau, 1.998f);
    }
};

struct LbmPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    float inletUx = 0.08f;
    float sNu = 1.9f;
    float sBulk = 1.4f;
    float sEps = 1.2f;
    float sGhost = 1.2f;
    uint32_t stepCount = 0;
    float smokeDt = 14.0f;
    uint32_t clearSmoke = 1;
    uint32_t accumulateForce = 0;
};

struct ReducePushConstants {
    uint32_t count = 0;
    uint32_t passMode = 0;
    uint32_t accumulate = 0;
};

} // namespace wt
