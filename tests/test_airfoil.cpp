#include "geometry/AirfoilGenerator.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

#define WT_CHECK(cond)                                                                      \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond    \
                      << "\n";                                                              \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (false)

namespace {

double signedArea2(const std::vector<glm::vec2>& poly) {
    double area2 = 0.0;
    for (size_t i = 0; i < poly.size(); ++i) {
        const glm::vec2& a = poly[i];
        const glm::vec2& b = poly[(i + 1) % poly.size()];
        area2 += static_cast<double>(a.x) * static_cast<double>(b.y) -
                 static_cast<double>(b.x) * static_cast<double>(a.y);
    }
    return area2;
}

} // namespace

int main() {
    // 1. NACA 0012 symmetry and closed trailing edge (-0.1036 coefficient, y_t(1) = 0)
    {
        wt::AirfoilSpec spec;
        spec.code = "0012";
        spec.chord = 100.0f;
        spec.aoaDegrees = 0.0f;
        spec.center = {25.0f, 0.0f};
        spec.samplesPerSurface = 64;

        auto res = wt::AirfoilGenerator::generate(spec);
        WT_CHECK(res.valid);
        WT_CHECK(res.polygon.size() == 128);

        // Trailing edge closed at (100, 0)
        WT_CHECK(std::abs(res.polygon.front().x - 100.0f) < 1e-4f);
        WT_CHECK(std::abs(res.polygon.front().y) < 1e-4f);

        // Check thickness closure at x = 1.0 across thickness ratios (must use -0.1036, not -0.1015)
        for (float t : {0.06f, 0.12f, 0.18f, 0.24f}) {
            WT_CHECK(std::abs(wt::AirfoilGenerator::thicknessDistribution(1.0f, t)) < 1e-6f);
            const float ytMid = wt::AirfoilGenerator::thicknessDistribution(0.5f, t);
            const float expectedMid = 5.0f * t *
                (0.2969f * std::sqrt(0.5f) - 0.1260f * 0.5f - 0.3516f * 0.25f +
                 0.2843f * 0.125f - 0.1036f * 0.0625f);
            WT_CHECK(std::abs(ytMid - expectedMid) < 1e-6f);
        }
    }

    // 2. NACA 2412 cambered 4-digit check
    {
        wt::AirfoilSpec spec;
        spec.code = "2412";
        spec.chord = 200.0f;
        spec.aoaDegrees = 5.0f;
        spec.center = {200.0f, 200.0f};

        auto res = wt::AirfoilGenerator::generate(spec);
        WT_CHECK(res.valid);
        WT_CHECK(!res.polygon.empty());
    }

    // 3. NACA 23015 & 23112 (5-digit standard & reflexed)
    {
        wt::AirfoilSpec spec;
        spec.code = "23015";
        spec.chord = 150.0f;
        spec.aoaDegrees = 0.0f;
        spec.center = {100.0f, 100.0f};
        auto resStd = wt::AirfoilGenerator::generate(spec);
        WT_CHECK(resStd.valid);

        spec.code = "23112";
        auto resRef = wt::AirfoilGenerator::generate(spec);
        WT_CHECK(resRef.valid);
    }

    // 4. Invalid codes rejected cleanly
    {
        wt::AirfoilSpec spec;
        spec.code = "12A4";
        WT_CHECK(!wt::AirfoilGenerator::generate(spec).valid);
        spec.code = "999";
        WT_CHECK(!wt::AirfoilGenerator::generate(spec).valid);
        spec.code = "21112"; // P=1 reflexed not tabulated
        WT_CHECK(!wt::AirfoilGenerator::generate(spec).valid);
    }

    // 5. Selig .dat parsing: normalization to [0, 1], open TE closure, CCW winding
    {
        // Unnormalized chord [10, 110] with tiny open trailing edge gap (y = +/-0.10)
        const std::string seligDat = R"(CLARK-Y TEST AIRFOIL
  110.0   0.10  # upper TE
   85.0   6.00
   60.0   9.50
   35.0   9.00
   10.0   0.00  ! LE
   35.0  -4.00
   60.0  -3.50
   85.0  -2.00
  110.0  -0.10  ; lower TE
)";
        auto res = wt::AirfoilGenerator::parseSeligDatText(seligDat);
        WT_CHECK(res.valid);
        WT_CHECK(res.name == "CLARK-Y TEST AIRFOIL");
        // Normalized to [0, 1] with TE merged/closed at x = 1.0
        WT_CHECK(res.polygon.size() == 8);
        WT_CHECK(std::abs(res.polygon.front().x - 1.0f) < 1e-4f);
        WT_CHECK(std::abs(res.polygon.front().y) < 1e-4f);
        WT_CHECK(signedArea2(res.polygon) > 0.0);

        float minX = 1e9f, maxX = -1e9f;
        for (const auto& pt : res.polygon) {
            minX = std::min(minX, pt.x);
            maxX = std::max(maxX, pt.x);
        }
        WT_CHECK(std::abs(minX - 0.0f) < 1e-4f);
        WT_CHECK(std::abs(maxX - 1.0f) < 1e-4f);

        // Placement transform check (chord=100, center=(200,100), AoA=0 -> TE at 275, LE at 175)
        auto placed = wt::AirfoilGenerator::parseSeligDatText(seligDat, 100.0f, 0.0f, {200.0f, 100.0f});
        WT_CHECK(placed.valid);
        WT_CHECK(std::abs(placed.polygon.front().x - 275.0f) < 1e-3f);
        WT_CHECK(std::abs(placed.polygon.front().y - 100.0f) < 1e-3f);
    }

    // 6. Lednicer .dat parsing and file loading via loadSeligDat
    {
        const std::string lednicerDat = R"(NACA 0012 LEDNICER TEST
     6.     6.

  0.0000  0.0000
  0.1000  0.0468
  0.3000  0.0600
  0.6000  0.0456
  0.8000  0.0262
  1.0000  0.0000

  0.0000  0.0000
  0.1000 -0.0468
  0.3000 -0.0600
  0.6000 -0.0456
  0.8000 -0.0262
  1.0000  0.0000
)";
        const auto tmpPath = std::filesystem::temp_directory_path() / "wt_test_lednicer.dat";
        {
            std::ofstream out(tmpPath);
            WT_CHECK(out.is_open());
            out << lednicerDat;
        }
        auto res = wt::AirfoilGenerator::loadSeligDat(tmpPath.string(), 80.0f, 0.0f, {100.0f, 50.0f});
        std::filesystem::remove(tmpPath);

        WT_CHECK(res.valid);
        WT_CHECK(res.name == "NACA 0012 LEDNICER TEST");
        WT_CHECK(signedArea2(res.polygon) > 0.0);
        // TE is at x = 100 + 0.75 * 80 = 160, y = 50
        WT_CHECK(std::abs(res.polygon.front().x - 160.0f) < 1e-3f);
        WT_CHECK(std::abs(res.polygon.front().y - 50.0f) < 1e-3f);

        // Missing file and malformed text must fail gracefully
        WT_CHECK(!wt::AirfoilGenerator::loadSeligDat("nonexistent_airfoil_12345.dat").valid);
        WT_CHECK(!wt::AirfoilGenerator::parseSeligDatText("BAD\n0.0 0.0\n1.0 0.0\n").valid);
    }

    std::cout << "All AirfoilGenerator tests passed.\n";
    return 0;
}
