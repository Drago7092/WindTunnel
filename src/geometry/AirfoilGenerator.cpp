#include "geometry/AirfoilGenerator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <string>

namespace wt {

namespace {

struct FiveDigitParams {
    float m;
    float k1;
    float k2OverK1;
};

bool lookupFiveDigitStandard(int pDigit, FiveDigitParams& out) {
    switch (pDigit) {
        case 1: out = {0.0580f, 361.400f, 0.0f}; return true;
        case 2: out = {0.1260f, 51.640f,  0.0f}; return true;
        case 3: out = {0.2025f, 15.957f,  0.0f}; return true;
        case 4: out = {0.2900f, 6.643f,   0.0f}; return true;
        case 5: out = {0.3910f, 3.230f,   0.0f}; return true;
        default: return false;
    }
}

bool lookupFiveDigitReflexed(int pDigit, FiveDigitParams& out) {
    switch (pDigit) {
        case 2: out = {0.1300f, 51.990f, 0.000764f}; return true;
        case 3: out = {0.2170f, 15.793f, 0.00677f};  return true;
        case 4: out = {0.3180f, 6.520f,  0.0303f};   return true;
        case 5: out = {0.4410f, 3.191f,  0.1355f};   return true;
        default: return false;
    }
}

void evaluateCamber4Digit(float x, float m, float p, float& yc, float& dycDx) {
    if (m <= 0.0f || p <= 0.0f || p >= 1.0f) {
        yc = 0.0f;
        dycDx = 0.0f;
        return;
    }
    if (x < p) {
        yc = (m / (p * p)) * (2.0f * p * x - x * x);
        dycDx = (2.0f * m / (p * p)) * (p - x);
    } else {
        float oneMinusP = 1.0f - p;
        yc = (m / (oneMinusP * oneMinusP)) * ((1.0f - 2.0f * p) + 2.0f * p * x - x * x);
        dycDx = (2.0f * m / (oneMinusP * oneMinusP)) * (p - x);
    }
}

void evaluateCamber5Digit(float x, int lDigit, const FiveDigitParams& params, bool reflexed,
                          float& yc, float& dycDx) {
    // Base tables assume design Cl = 0.3 (L = 2), scale linearly by (0.15 * L) / 0.3 = L / 2
    const float scale = static_cast<float>(lDigit) * 0.5f;
    const float m = params.m;
    const float k1 = params.k1;
    const float m3 = m * m * m;

    if (!reflexed) {
        if (x < m) {
            yc = (k1 / 6.0f) * (x * x * x - 3.0f * m * x * x + m * m * (3.0f - m) * x);
            dycDx = (k1 / 6.0f) * (3.0f * x * x - 6.0f * m * x + m * m * (3.0f - m));
        } else {
            yc = (k1 * m3 / 6.0f) * (1.0f - x);
            dycDx = -(k1 * m3 / 6.0f);
        }
    } else {
        const float r = params.k2OverK1;
        const float oneMinusM3 = (1.0f - m) * (1.0f - m) * (1.0f - m);
        const float xm = x - m;
        if (x < m) {
            yc = (k1 / 6.0f) * (xm * xm * xm - r * oneMinusM3 * x - m3 * x + m3);
            dycDx = (k1 / 6.0f) * (3.0f * xm * xm - r * oneMinusM3 - m3);
        } else {
            yc = (k1 / 6.0f) * (r * xm * xm * xm - r * oneMinusM3 * x - m3 * x + m3);
            dycDx = (k1 / 6.0f) * (3.0f * r * xm * xm - r * oneMinusM3 - m3);
        }
    }

    yc *= scale;
    dycDx *= scale;
}

} // namespace

float AirfoilGenerator::thicknessDistribution(float x, float maxThicknessRatio) {
    const float cx = std::clamp(x, 0.0f, 1.0f);
    const float x2 = cx * cx;
    const float x3 = x2 * cx;
    const float x4 = x2 * x2;
    // Closed trailing edge coefficient (-0.1036 instead of -0.1015)
    return 5.0f * maxThicknessRatio *
           (0.2969f * std::sqrt(cx) - 0.1260f * cx - 0.3516f * x2 + 0.2843f * x3 - 0.1036f * x4);
}

AirfoilResult AirfoilGenerator::generate(const AirfoilSpec& spec) {
    AirfoilResult result;

    std::string digits;
    digits.reserve(spec.code.size());
    for (char ch : spec.code) {
        if (!std::isspace(static_cast<unsigned char>(ch))) {
            if (!std::isdigit(static_cast<unsigned char>(ch))) {
                result.errorMessage = "NACA code must contain only 4 or 5 digits.";
                return result;
            }
            digits.push_back(ch);
        }
    }

    if (digits.size() != 4 && digits.size() != 5) {
        result.errorMessage = "Enter a 4-digit (e.g. 2412) or 5-digit (e.g. 23015) NACA code.";
        return result;
    }

    const bool isFiveDigit = (digits.size() == 5);
    float m4 = 0.0f;
    float p4 = 0.0f;
    float thickness = 0.0f;

    int l5 = 0;
    int p5 = 0;
    bool reflexed5 = false;
    FiveDigitParams params5{};

    if (!isFiveDigit) {
        m4 = static_cast<float>(digits[0] - '0') * 0.01f;
        p4 = static_cast<float>(digits[1] - '0') * 0.1f;
        thickness = static_cast<float>(std::stoi(digits.substr(2, 2))) * 0.01f;
        if (m4 > 0.0f && (p4 <= 0.0f || p4 >= 1.0f)) {
            result.errorMessage = "For cambered 4-digit airfoils, digit 2 must be in [1..9].";
            return result;
        }
    } else {
        l5 = digits[0] - '0';
        p5 = digits[1] - '0';
        int q5 = digits[2] - '0';
        thickness = static_cast<float>(std::stoi(digits.substr(3, 2))) * 0.01f;

        if (q5 != 0 && q5 != 1) {
            result.errorMessage = "5-digit camber type (digit 3) must be 0 (standard) or 1 (reflexed).";
            return result;
        }
        reflexed5 = (q5 == 1);
        if (!reflexed5 && !lookupFiveDigitStandard(p5, params5)) {
            result.errorMessage = "5-digit camber position (digit 2) must be in [1..5].";
            return result;
        }
        if (reflexed5 && !lookupFiveDigitReflexed(p5, params5)) {
            result.errorMessage = "5-digit reflexed camber requires digit 2 in [2..5].";
            return result;
        }
    }

    if (thickness <= 0.0f || thickness > 0.50f) {
        result.errorMessage = "Thickness (last 2 digits) must be between 01 and 50.";
        return result;
    }

    const int n = std::max(32, spec.samplesPerSurface);
    std::vector<glm::vec2> upper(n + 1);
    std::vector<glm::vec2> lower(n + 1);

    for (int i = 0; i <= n; ++i) {
        const float beta = std::numbers::pi_v<float> * static_cast<float>(i) / static_cast<float>(n);
        const float x = 0.5f * (1.0f - std::cos(beta));

        float yc = 0.0f;
        float dycDx = 0.0f;
        if (!isFiveDigit) {
            evaluateCamber4Digit(x, m4, p4, yc, dycDx);
        } else {
            evaluateCamber5Digit(x, l5, params5, reflexed5, yc, dycDx);
        }

        const float yt = thicknessDistribution(x, thickness);
        const float theta = std::atan(dycDx);
        const float sinT = std::sin(theta);
        const float cosT = std::cos(theta);

        upper[i] = {x - yt * sinT, yc + yt * cosT};
        lower[i] = {x + yt * sinT, yc - yt * cosT};
    }

    // Force exact trailing-edge closure at (1, 0)
    upper[n] = {1.0f, 0.0f};
    lower[n] = {1.0f, 0.0f};
    upper[0] = {0.0f, 0.0f};
    lower[0] = {0.0f, 0.0f};

    // Assemble closed CCW loop: TE -> upper -> LE -> lower (excluding duplicate TE & LE)
    result.polygon.reserve(2 * n);
    for (int i = n; i >= 0; --i) {
        result.polygon.push_back(upper[i]);
    }
    for (int i = 1; i < n; ++i) {
        result.polygon.push_back(lower[i]);
    }

    // Rotate around quarter-chord (0.25, 0) by -AoA so +AoA pitches LE up (+Y)
    result.polygon = transformPolygon(result.polygon, spec.chord, spec.aoaDegrees, spec.center);
    result.name = "NACA " + digits;
    result.valid = true;
    return result;
}

std::vector<glm::vec2> AirfoilGenerator::transformPolygon(const std::vector<glm::vec2>& unitChordPolygon,
                                                          float chord,
                                                          float aoaDegrees,
                                                          glm::vec2 center) {
    std::vector<glm::vec2> out = unitChordPolygon;
    const float aoaRad = -aoaDegrees * (std::numbers::pi_v<float> / 180.0f);
    const float c = std::cos(aoaRad);
    const float s = std::sin(aoaRad);

    for (glm::vec2& pt : out) {
        const float px = (pt.x - 0.25f) * chord;
        const float py = pt.y * chord;
        pt.x = center.x + (px * c - py * s);
        pt.y = center.y + (px * s + py * c);
    }
    return out;
}

namespace {

std::string trimWhitespace(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) {
        --end;
    }
    return s.substr(start, end - start);
}

bool tryParseTwoFloats(const std::string& line, float& outX, float& outY) {
    std::istringstream iss(line);
    float x = 0.0f;
    float y = 0.0f;
    if (!(iss >> x >> y)) {
        return false;
    }
    if (!std::isfinite(x) || !std::isfinite(y)) {
        return false;
    }
    std::string extra;
    if (iss >> extra) {
        // Allow inline comments starting with #, !, %, or ;
        if (extra[0] != '#' && extra[0] != '!' && extra[0] != '%' && extra[0] != ';') {
            return false;
        }
    }
    outX = x;
    outY = y;
    return true;
}

double signedPolygonArea2(const std::vector<glm::vec2>& poly) {
    double area2 = 0.0;
    const size_t n = poly.size();
    for (size_t i = 0; i < n; ++i) {
        const glm::vec2& a = poly[i];
        const glm::vec2& b = poly[(i + 1) % n];
        area2 += static_cast<double>(a.x) * static_cast<double>(b.y) -
                 static_cast<double>(b.x) * static_cast<double>(a.y);
    }
    return area2;
}

} // namespace

AirfoilResult AirfoilGenerator::parseSeligDatText(const std::string& contents,
                                                  float chord,
                                                  float aoaDegrees,
                                                  glm::vec2 center) {
    AirfoilResult result;

    std::istringstream stream(contents);
    std::string line;
    std::vector<glm::vec2> pairs;
    bool seenCoords = false;

    while (std::getline(stream, line)) {
        const std::string trimmed = trimWhitespace(line);
        if (trimmed.empty()) {
            continue;
        }
        const char first = trimmed[0];
        if (first == '#' || first == '!' || first == '%' || first == ';') {
            continue;
        }

        float x = 0.0f;
        float y = 0.0f;
        if (tryParseTwoFloats(trimmed, x, y)) {
            seenCoords = true;
            pairs.emplace_back(x, y);
        } else if (!seenCoords && result.name.empty()) {
            result.name = trimmed;
        } else if (!seenCoords) {
            // Allow multi-line descriptive header before coordinates begin
            result.name += " " + trimmed;
        } else {
            result.errorMessage = "Malformed coordinate line in .dat file: " + trimmed;
            return result;
        }
    }

    if (pairs.size() < 6) {
        result.errorMessage = "Airfoil .dat file must contain at least 6 coordinate pairs.";
        return result;
    }

    // Detect Lednicer format: first line is (nUpper, nLower) counts >= 3
    bool isLednicer = false;
    size_t nUpper = 0;
    size_t nLower = 0;
    {
        const glm::vec2 p0 = pairs.front();
        if (p0.x >= 3.0f && p0.y >= 3.0f &&
            std::abs(p0.x - std::round(p0.x)) < 1e-3f &&
            std::abs(p0.y - std::round(p0.y)) < 1e-3f) {
            const size_t nu = static_cast<size_t>(std::lround(p0.x));
            const size_t nl = static_cast<size_t>(std::lround(p0.y));
            if (1u + nu + nl == pairs.size()) {
                isLednicer = true;
                nUpper = nu;
                nLower = nl;
            }
        }
    }

    std::vector<glm::vec2> poly;
    if (isLednicer) {
        std::vector<glm::vec2> upper(pairs.begin() + 1, pairs.begin() + 1 + static_cast<ptrdiff_t>(nUpper));
        std::vector<glm::vec2> lower(pairs.begin() + 1 + static_cast<ptrdiff_t>(nUpper), pairs.end());

        if (upper.front().x > upper.back().x) {
            std::reverse(upper.begin(), upper.end());
        }
        if (lower.front().x > lower.back().x) {
            std::reverse(lower.begin(), lower.end());
        }

        // Assemble TE -> Upper -> LE -> Lower
        poly.reserve(upper.size() + lower.size());
        for (auto it = upper.rbegin(); it != upper.rend(); ++it) {
            poly.push_back(*it);
        }
        const float epsSq = 1e-10f;
        for (size_t i = 0; i < lower.size(); ++i) {
            if (i == 0 && !poly.empty()) {
                const glm::vec2 d = lower[i] - poly.back();
                if (d.x * d.x + d.y * d.y < epsSq) {
                    continue;
                }
            }
            poly.push_back(lower[i]);
        }
    } else {
        poly = std::move(pairs);
    }

    // Compute X bounds for chord [0, 1] normalization
    float minX = std::numeric_limits<float>::max();
    float maxX = std::numeric_limits<float>::lowest();
    for (const glm::vec2& pt : poly) {
        minX = std::min(minX, pt.x);
        maxX = std::max(maxX, pt.x);
    }
    const float chordSpan = maxX - minX;
    if (chordSpan <= 1e-6f) {
        result.errorMessage = "Airfoil .dat file has zero or degenerate chord length.";
        return result;
    }

    const float invChord = 1.0f / chordSpan;
    for (glm::vec2& pt : poly) {
        pt.x = (pt.x - minX) * invChord;
        pt.y = pt.y * invChord;
    }

    // Remove consecutive duplicate vertices
    std::vector<glm::vec2> deduped;
    deduped.reserve(poly.size());
    for (const glm::vec2& pt : poly) {
        if (deduped.empty()) {
            deduped.push_back(pt);
        } else {
            const glm::vec2 d = pt - deduped.back();
            if (d.x * d.x + d.y * d.y > 1e-12f) {
                deduped.push_back(pt);
            }
        }
    }
    poly = std::move(deduped);

    if (poly.size() < 5) {
        result.errorMessage = "Airfoil .dat file has too few distinct vertices.";
        return result;
    }

    // For Selig files that start at LE (x ~ 0) rather than TE (x ~ 1), rotate so TE is index 0
    if (!isLednicer) {
        const glm::vec2 dEnd = poly.back() - poly.front();
        const bool endpointsCoincide = (dEnd.x * dEnd.x + dEnd.y * dEnd.y < 1e-10f);
        if (endpointsCoincide) {
            poly.pop_back();
        }
        if (poly.front().x < 0.5f) {
            auto maxIt = std::max_element(poly.begin(), poly.end(),
                                          [](const glm::vec2& a, const glm::vec2& b) { return a.x < b.x; });
            std::rotate(poly.begin(), maxIt, poly.end());
        }
    }

    // Enforce CCW winding (TE -> Upper -> LE -> Lower) while keeping TE at index 0
    const double area2 = signedPolygonArea2(poly);
    if (std::abs(area2) <= 1e-9) {
        result.errorMessage = "Airfoil .dat polygon has zero enclosed area.";
        return result;
    }
    if (area2 < 0.0) {
        std::reverse(poly.begin() + 1, poly.end());
    }

    // Enforce trailing-edge closure at x = 1.0
    {
        const glm::vec2 teA = poly.front();
        const glm::vec2 diffBack = teA - poly.back();
        const glm::vec2 diffNext = teA - poly[1];
        const float gapBackSq = diffBack.x * diffBack.x + diffBack.y * diffBack.y;
        const float gapNextSq = diffNext.x * diffNext.x + diffNext.y * diffNext.y;

        if (gapBackSq < 1e-10f) {
            poly.pop_back();
        } else if (gapNextSq < 1e-10f) {
            poly.erase(poly.begin() + 1);
        } else if (teA.x > 0.90f && poly.back().x > 0.90f && std::sqrt(gapBackSq) < 0.05f) {
            poly.front() = glm::vec2(1.0f, 0.5f * (teA.y + poly.back().y));
            poly.pop_back();
        } else if (teA.x > 0.90f && poly[1].x > 0.90f && std::sqrt(gapNextSq) < 0.05f) {
            poly.front() = glm::vec2(1.0f, 0.5f * (teA.y + poly[1].y));
            poly.erase(poly.begin() + 1);
        }
    }

    if (poly.size() < 4) {
        result.errorMessage = "Airfoil .dat file collapsed to fewer than 4 vertices.";
        return result;
    }

    if (result.name.empty()) {
        result.name = "Custom .dat";
    }

    result.polygon = transformPolygon(poly, chord, aoaDegrees, center);
    result.valid = true;
    return result;
}

AirfoilResult AirfoilGenerator::loadSeligDat(const std::string& filePath,
                                             float chord,
                                             float aoaDegrees,
                                             glm::vec2 center) {
    AirfoilResult result;
    std::ifstream file(filePath);
    if (!file.is_open()) {
        result.errorMessage = "Failed to open airfoil file: " + filePath;
        return result;
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return parseSeligDatText(buffer.str(), chord, aoaDegrees, center);
}

} // namespace wt
