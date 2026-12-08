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
};

class AirfoilGenerator {
public:
    static AirfoilResult generate(const AirfoilSpec& spec);

    // Evaluates normalized thickness y_t(x) for x in [0, 1] with closed trailing edge.
    static float thicknessDistribution(float x, float maxThicknessRatio);
};

} // namespace wt
