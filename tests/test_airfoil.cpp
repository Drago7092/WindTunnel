#include "geometry/AirfoilGenerator.hpp"

#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    // 1. NACA 0012 symmetry and closed trailing edge
    {
        wt::AirfoilSpec spec;
        spec.code = "0012";
        spec.chord = 100.0f;
        spec.aoaDegrees = 0.0f;
        spec.center = {25.0f, 0.0f};
        spec.samplesPerSurface = 64;

        auto res = wt::AirfoilGenerator::generate(spec);
        assert(res.valid);
        assert(res.polygon.size() == 128);

        // Trailing edge closed at (100, 0)
        assert(std::abs(res.polygon.front().x - 100.0f) < 1e-4f);
        assert(std::abs(res.polygon.front().y) < 1e-4f);

        // Check thickness closure at x = 1.0
        assert(std::abs(wt::AirfoilGenerator::thicknessDistribution(1.0f, 0.12f)) < 1e-6f);
    }

    // 2. NACA 2412 cambered 4-digit check
    {
        wt::AirfoilSpec spec;
        spec.code = "2412";
        spec.chord = 200.0f;
        spec.aoaDegrees = 5.0f;
        spec.center = {200.0f, 200.0f};

        auto res = wt::AirfoilGenerator::generate(spec);
        assert(res.valid);
        assert(!res.polygon.empty());
    }

    // 3. NACA 23015 & 23112 (5-digit standard & reflexed)
    {
        wt::AirfoilSpec spec;
        spec.code = "23015";
        spec.chord = 150.0f;
        spec.aoaDegrees = 0.0f;
        spec.center = {100.0f, 100.0f};
        auto resStd = wt::AirfoilGenerator::generate(spec);
        assert(resStd.valid);

        spec.code = "23112";
        auto resRef = wt::AirfoilGenerator::generate(spec);
        assert(resRef.valid);
    }

    // 4. Invalid codes rejected cleanly
    {
        wt::AirfoilSpec spec;
        spec.code = "12A4";
        assert(!wt::AirfoilGenerator::generate(spec).valid);
        spec.code = "999";
        assert(!wt::AirfoilGenerator::generate(spec).valid);
        spec.code = "21112"; // P=1 reflexed not tabulated
        assert(!wt::AirfoilGenerator::generate(spec).valid);
    }

    std::cout << "All AirfoilGenerator tests passed.\n";
    return 0;
}
