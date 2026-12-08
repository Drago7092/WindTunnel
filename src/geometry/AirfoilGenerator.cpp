#include "geometry/AirfoilGenerator.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numbers>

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
    const float aoaRad = -spec.aoaDegrees * (std::numbers::pi_v<float> / 180.0f);
    const float c = std::cos(aoaRad);
    const float s = std::sin(aoaRad);

    for (glm::vec2& pt : result.polygon) {
        const float px = (pt.x - 0.25f) * spec.chord;
        const float py = pt.y * spec.chord;
        pt.x = spec.center.x + (px * c - py * s);
        pt.y = spec.center.y + (px * s + py * c);
    }

    result.valid = true;
    return result;
}

} // namespace wt
