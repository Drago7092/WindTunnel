#pragma once

#include <glm/vec2.hpp>
#include <string>
#include <vector>

namespace wt {

struct AirfoilSpec {
    std::string code = "2412";
    float chord = 160.0f;       // Chord length in lattice cells
    float aoaDegrees = 6.0f;    // Angle of attack in degrees (+ pitches LE up)
    glm::vec2 center{0.0f};     // Placement center (quarter-chord) in grid coords
    int samplesPerSurface = 128;
};

struct AirfoilResult {
    bool valid = false;
    std::string errorMessage;
    std::vector<glm::vec2> polygon; // Closed CCW polygon (TE -> Upper -> LE -> Lower)
    std::string name;               // Optional airfoil name (.dat header or NACA code)
};

class AirfoilGenerator {
public:
    static AirfoilResult generate(const AirfoilSpec& spec);

    // Loads a Selig or Lednicer .dat airfoil coordinate file, normalizes chord to [0, 1],
    // enforces trailing-edge closure, and applies chord/AoA/center placement.
    // Default transform keeps normalized [0, 1] chord coordinates with LE at (0, 0) and TE at (1, 0).
    static AirfoilResult loadSeligDat(const std::string& filePath,
                                      float chord = 1.0f,
                                      float aoaDegrees = 0.0f,
                                      glm::vec2 center = {0.25f, 0.0f});

    // Parses Selig or Lednicer .dat text contents directly (also used by loadSeligDat).
    static AirfoilResult parseSeligDatText(const std::string& contents,
                                           float chord = 1.0f,
                                           float aoaDegrees = 0.0f,
                                           glm::vec2 center = {0.25f, 0.0f});

    // Applies quarter-chord scaling, AoA rotation, and grid translation to a unit-chord polygon.
    static std::vector<glm::vec2> transformPolygon(const std::vector<glm::vec2>& unitChordPolygon,
                                                   float chord,
                                                   float aoaDegrees,
                                                   glm::vec2 center);

    // Evaluates normalized thickness y_t(x) for x in [0, 1] with closed trailing edge.
    static float thicknessDistribution(float x, float maxThicknessRatio);
};

} // namespace wt
