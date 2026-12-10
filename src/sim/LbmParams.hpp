#pragma once

#include <algorithm>
#include <cstdint>
#include <glm/vec2.hpp>

namespace wt {

enum class VisualizationMode : uint32_t {
    VelocityMagnitude = 0,
    Vorticity = 1,
    Pressure = 2,
    SmokeTracers = 3,
    LicStreamlines = 4
};

enum class TurbulenceModel : uint32_t {
    Laminar = 0,       // Exact laminar (forced in Validation Mode)
    Wale = 1,          // 2D traceless WALE LES (Cw = 0.325)
    WaleWallFunc = 2   // WALE LES + Musker/Spalding Wall Function (Re up to 1e6)
};

enum class DrawToolMode : uint32_t {
    None = 0,
    Brush = 1,
    Eraser = 2,
    Probe = 3
};

enum class SequentialColormap : uint32_t {
    Viridis = 0,
    Inferno = 1,
    Batlow = 2
};

enum class DivergingColormap : uint32_t {
    RdBu = 0,
    Vik = 1
};

enum class SdfOpType : uint32_t {
    Clear = 0,
    SetPolygon = 1,
    SetCylinder = 2,
    ApplyStrokes = 3
};

static constexpr uint32_t kCpProfileBins = 64;
static constexpr uint32_t kMaxGpuPolygonVerts = 512;
static constexpr uint32_t kMaxGpuBrushStrokes = 128;

struct alignas(16) SdfStroke {
    glm::vec2 p0{0.0f};
    glm::vec2 p1{0.0f};
    float radius = 10.0f;
    uint32_t erase = 0; // 0 = paint solid, 1 = erase to fluid
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(SdfStroke) == 32, "SdfStroke std430 alignment");

struct alignas(16) CpBinSample {
    float cpUpper = 0.0f;
    float cpLower = 0.0f;
    uint32_t hasUpper = 0;
    uint32_t hasLower = 0;
};
static_assert(sizeof(CpBinSample) == 16, "CpBinSample std430 layout");

struct SimulationSettings {
    static constexpr float kMinSpeedMps = 5.0f;
    static constexpr float kMaxSpeedMps = 200.0f;
    // Strict incompressible LBM Mach bound: Ma = u_lb * sqrt(3) <= 0.1 => u_lb <= 0.0577
    static constexpr float kMinInletUx = 0.030f;
    static constexpr float kMaxInletUx = 0.0577f;
    static constexpr float kSqrt3 = 1.7320508f;
    static constexpr float kSpeedOfSoundMps = 340.29f; // Sea-level ISA air

    float inletSpeedMps = 50.0f;    // Physical wind-tunnel airspeed (m/s)
    float inletUx = kMinInletUx + (kMaxInletUx - kMinInletUx) * ((50.0f - kMinSpeedMps) / (kMaxSpeedMps - kMinSpeedMps));
    float reynoldsNumber = 2000.0f; // Re = u0 * L_ref / nu
    int substepsPerFrame = 30;      // LBM iterations per rendered frame (10..60)
    float forceEmaAlpha = 0.10f;    // EMA smoothing factor for CL/CD/CM in Interactive mode
    bool paused = false;
    bool validationMode = false;    // Quantitative/Validation Mode: disables LES/wall-func/sponges/EMA smoothing

    uint32_t boundaryMode = 0u;     // 0: WindTunnel, 1: LidDrivenCavity, 2: ChannelPoiseuille
    TurbulenceModel turbulenceModel = TurbulenceModel::Wale;
    float refCenterX = 0.0f;        // Torque / airfoil quarter-chord center X (grid cells)
    float refCenterY = 0.0f;        // Torque / airfoil quarter-chord center Y (grid cells)

    VisualizationMode visMode = VisualizationMode::VelocityMagnitude;
    SequentialColormap seqColormap = SequentialColormap::Viridis;
    DivergingColormap divColormap = DivergingColormap::RdBu;
    float colorScale = 1.6f;
    float smokeDt = 14.0f;
    bool licOverlay = false;        // Overlay LIC streamlines on Velocity/Vorticity/Pressure
    float licContrast = 1.0f;       // LIC contrast / blend strength

    // Airfoil geometry metadata for chordwise Cp(x/c) extraction
    float aoaRadians = 0.0f;        // Positive pitches LE up (+Y)
    float chordMinX = 0.0f;
    float chordMaxX = 0.0f;
    float chordMinY = 0.0f;
    float chordMaxY = 0.0f;
    bool hasAirfoilBounds = false;

    uint32_t effectiveTurbulenceModel() const {
        return validationMode ? 0u : static_cast<uint32_t>(turbulenceModel);
    }

    bool isLicEnabled() const {
        return visMode == VisualizationMode::LicStreamlines || licOverlay;
    }

    float speedMetersPerSecond() const {
        return inletSpeedMps;
    }

    void setSpeedMetersPerSecond(float mps) {
        inletSpeedMps = std::clamp(mps, kMinSpeedMps, kMaxSpeedMps);
        const float t = (inletSpeedMps - kMinSpeedMps) / (kMaxSpeedMps - kMinSpeedMps);
        inletUx = std::clamp(kMinInletUx + (kMaxInletUx - kMinInletUx) * t, 0.0f, kMaxInletUx);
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
        const float tau = std::max(computeTauNu(refLength), 0.50002f);
        return std::min(1.0f / tau, 1.99992f);
    }
};

struct LbmPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    float inletUx = 0.0364f;
    float sNu = 1.9f;
    float sBulk = 1.4f;
    float sEps = 1.4f;
    float sGhost = 1.65f;
    uint32_t stepCount = 0;
    float smokeDt = 14.0f;
    uint32_t clearSmoke = 1;
    uint32_t accumulateForce = 0;
    uint32_t validationMode = 0;
    uint32_t boundaryMode = 0;
    uint32_t recordMass = 0;
    float refCenterX = 0.0f;
    float refCenterY = 0.0f;
    // Extended fields (total 108 B <= 128 B Vulkan minimum guarantee)
    uint32_t stepParity = 0;      // 0 = even step, 1 = odd step (AA-pattern)
    uint32_t turbulenceModel = 1; // 0=Laminar/Validation, 1=WALE, 2=WALE+WallFunc
    uint32_t licEnabled = 0;      // 0 or 1
    float nu0 = 0.0f;             // Exact laminar lattice viscosity nu0 = u0 * L / Re
    float chord = 160.0f;         // Reference chord/length (lattice cells)
    float chordMinX = 0.0f;       // Airfoil bounding box min X (grid cells)
    float chordMaxX = 0.0f;       // Airfoil bounding box max X (grid cells)
    float chordMinY = 0.0f;       // Airfoil bounding box min Y (grid cells)
    float chordMaxY = 0.0f;       // Airfoil bounding box max Y (grid cells)
    float aoaRad = 0.0f;          // Airfoil angle of attack (radians, + pitches LE up)
    uint32_t cpBins = kCpProfileBins;
};
static_assert(sizeof(LbmPushConstants) <= 128, "LbmPushConstants must be <= 128 bytes");

struct SdfPushConstants {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t opType = 0;       // SdfOpType
    uint32_t pass = 0;         // 0 = rasterize SDF + solidMask, 1 = compute linkQ + halo
    uint32_t vertexCount = 0;  // Number of vec2 vertices in PolygonBuf
    uint32_t strokeCount = 0;  // Number of SdfStroke entries in StrokeBuf
    uint32_t protectWalls = 1; // 1 = keep x <= 2 || x >= width - 3 fluid
    float cylCenterX = 0.0f;
    float cylCenterY = 0.0f;
    float cylRadius = 0.0f;
    float bboxMinX = 0.0f;
    float bboxMinY = 0.0f;
    float bboxMaxX = 0.0f;
    float bboxMaxY = 0.0f;
};
static_assert(sizeof(SdfPushConstants) <= 128, "SdfPushConstants must be <= 128 bytes");

struct ReducePushConstants {
    uint32_t count = 0;
    uint32_t passMode = 0;
    uint32_t accumulate = 0;
};
static_assert(sizeof(ReducePushConstants) <= 128, "ReducePushConstants must be <= 128 bytes");

} // namespace wt
