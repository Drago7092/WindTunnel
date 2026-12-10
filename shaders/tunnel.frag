#version 450

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform RenderPushConstants {
    vec4 viewportRect;   // (x, y, w, h) in normalized screen [0..1]
    vec2 gridSize;       // (Nx, Ny)
    vec2 brushGridPos;   // current mouse pos in grid coords
    float brushRadius;
    float inletUx;
    float colorScale;
    uint visMode;        // 0: |u|, 1: vorticity, 2: delta_rho, 3: smoke, 4: LIC
    uint showBrush;      // 0: none, 1: brush, 2: eraser, 3: probe
    uint seqColormap;    // 0: Viridis, 1: Inferno, 2: Batlow
    uint divColormap;    // 0: RdBu, 1: Vik
    uint licOverlay;     // 0: off, 1: overlay LIC streamlines on active field
    float licContrast;   // LIC contrast / blend strength
} pc;

layout(binding = 0) uniform sampler2D macroTex;
layout(binding = 1) uniform sampler2D smokeTex;
layout(binding = 2) uniform sampler2D sdfTex;
layout(binding = 3) uniform sampler2D licTex;

vec3 evalStopLUT6(float t, vec3 c0, vec3 c1, vec3 c2, vec3 c3, vec3 c4, vec3 c5) {
    float x = clamp(t, 0.0, 1.0) * 5.0;
    int idx = min(int(floor(x)), 4);
    float f = x - float(idx);
    vec3 stops[6] = vec3[6](c0, c1, c2, c3, c4, c5);
    return mix(stops[idx], stops[idx + 1], f);
}

vec3 colormapViridis(float t) {
    return evalStopLUT6(t,
        vec3(0.267, 0.005, 0.329),
        vec3(0.254, 0.265, 0.530),
        vec3(0.164, 0.471, 0.558),
        vec3(0.134, 0.659, 0.518),
        vec3(0.478, 0.821, 0.318),
        vec3(0.993, 0.906, 0.144)
    );
}

vec3 colormapInferno(float t) {
    return evalStopLUT6(t,
        vec3(0.001, 0.000, 0.014),
        vec3(0.258, 0.039, 0.406),
        vec3(0.578, 0.148, 0.404),
        vec3(0.865, 0.317, 0.226),
        vec3(0.988, 0.645, 0.039),
        vec3(0.988, 0.998, 0.645)
    );
}

vec3 colormapBatlow(float t) {
    return evalStopLUT6(t,
        vec3(0.004, 0.098, 0.349),
        vec3(0.110, 0.298, 0.388),
        vec3(0.322, 0.443, 0.294),
        vec3(0.659, 0.478, 0.200),
        vec3(0.949, 0.592, 0.545),
        vec3(0.980, 0.800, 0.980)
    );
}

vec3 applySequential(float t) {
    if (pc.seqColormap == 1u) {
        return colormapInferno(t);
    } else if (pc.seqColormap == 2u) {
        return colormapBatlow(t);
    }
    return colormapViridis(t);
}

// Diverging RdBu centered at zero (-1: deep cool blue, 0: neutral off-white, +1: deep warm red)
vec3 colormapRdBu(float t) {
    float s = clamp(t, -1.0, 1.0);
    if (s < 0.0) {
        return evalStopLUT6(-s,
            vec3(0.969, 0.969, 0.969),
            vec3(0.820, 0.898, 0.941),
            vec3(0.573, 0.773, 0.871),
            vec3(0.263, 0.576, 0.765),
            vec3(0.129, 0.400, 0.675),
            vec3(0.020, 0.188, 0.380)
        );
    }
    return evalStopLUT6(s,
        vec3(0.969, 0.969, 0.969),
        vec3(0.992, 0.859, 0.780),
        vec3(0.957, 0.647, 0.510),
        vec3(0.839, 0.376, 0.302),
        vec3(0.698, 0.094, 0.169),
        vec3(0.404, 0.000, 0.122)
    );
}

// Crameri Vik centered at zero
vec3 colormapVik(float t) {
    float s = clamp(t, -1.0, 1.0);
    if (s < 0.0) {
        return evalStopLUT6(-s,
            vec3(0.922, 0.922, 0.922),
            vec3(0.663, 0.808, 0.890),
            vec3(0.322, 0.620, 0.780),
            vec3(0.075, 0.412, 0.631),
            vec3(0.012, 0.220, 0.490),
            vec3(0.000, 0.071, 0.376)
        );
    }
    return evalStopLUT6(s,
        vec3(0.922, 0.922, 0.922),
        vec3(0.929, 0.780, 0.675),
        vec3(0.867, 0.533, 0.329),
        vec3(0.757, 0.322, 0.153),
        vec3(0.569, 0.125, 0.043),
        vec3(0.349, 0.000, 0.027)
    );
}

vec3 applyDiverging(float t) {
    if (pc.divColormap == 1u) {
        return colormapVik(t);
    }
    return colormapRdBu(t);
}

void main() {
    // Map screen UV to tunnel viewport rect
    vec2 rel = (inUV - pc.viewportRect.xy) / pc.viewportRect.zw;
    if (rel.x < 0.0 || rel.x > 1.0 || rel.y < 0.0 || rel.y > 1.0) {
        outColor = vec4(0.05, 0.06, 0.08, 1.0);
        return;
    }

    // Flip Y so physics y=0 is at the bottom of the screen and y=Ny-1 is at the top
    vec2 simUV = vec2(rel.x, 1.0 - rel.y);

    vec4 macro = texture(macroTex, simUV);
    float smoke = texture(smokeTex, simUV).r;
    float sdf = texture(sdfTex, simUV).r;
    float licRaw = texture(licTex, simUV).r;
    float licContrast = max(pc.licContrast, 0.2);
    float licVal = clamp(0.5 + (licRaw - 0.5) * licContrast, 0.0, 1.0);

    vec3 col = vec3(0.0);
    if (pc.visMode == 0u) {
        float speed = length(macro.xy) / max(pc.inletUx * pc.colorScale, 1e-4);
        col = applySequential(speed);
    } else if (pc.visMode == 1u) {
        float vort = macro.w / max(pc.inletUx * 0.12 * pc.colorScale, 1e-5);
        col = applyDiverging(vort);
    } else if (pc.visMode == 2u) {
        // Subtract smooth 1D far-field channel baseline (upstream -> downstream) when tunnel
        // top/bottom walls are unobstructed fluid, preserving full 2D pressure domes around the airfoil
        // and falling back to 0.0 for sealed nozzle/Venturi geometry.
        float yBot = min(24.0, 0.25 * max(pc.gridSize.y, 1.0)) / max(pc.gridSize.y, 1.0);
        float yTop = 1.0 - yBot;
        float wallMinSdf = 100.0;
        for (int k = 0; k < 4; ++k) {
            float sx = 0.25 + 0.15 * float(k);
            wallMinSdf = min(wallMinSdf, texture(sdfTex, vec2(sx, yBot)).r);
            wallMinSdf = min(wallMinSdf, texture(sdfTex, vec2(sx, yTop)).r);
        }

        float deltaRhoRef = 0.0;
        if (wallMinSdf > 1.0) {
            float upSum = 0.0;
            float upW = 0.0;
            float dnSum = 0.0;
            float dnW = 0.0;
            for (int k = -1; k <= 1; ++k) {
                float sxUp = 0.06 + 0.015 * float(k);
                float wbUp = step(0.5, texture(sdfTex, vec2(sxUp, yBot)).r);
                float wtUp = step(0.5, texture(sdfTex, vec2(sxUp, yTop)).r);
                upSum += texture(macroTex, vec2(sxUp, yBot)).z * wbUp +
                         texture(macroTex, vec2(sxUp, yTop)).z * wtUp;
                upW += wbUp + wtUp;

                float sxDn = 0.94 + 0.015 * float(k);
                float wbDn = step(0.5, texture(sdfTex, vec2(sxDn, yBot)).r);
                float wtDn = step(0.5, texture(sdfTex, vec2(sxDn, yTop)).r);
                dnSum += texture(macroTex, vec2(sxDn, yBot)).z * wbDn +
                         texture(macroTex, vec2(sxDn, yTop)).z * wtDn;
                dnW += wbDn + wtDn;
            }
            float pUp = (upW > 0.5) ? (upSum / upW) : 0.0;
            float pDn = (dnW > 0.5) ? (dnSum / dnW) : 0.0;
            deltaRhoRef = mix(pUp, pDn, smoothstep(0.20, 0.72, simUV.x));
        }

        float cp = (2.0 * (macro.z - deltaRhoRef)) / max(3.0 * pc.inletUx * pc.inletUx, 1e-5);
        float s = clamp(cp / max(0.55 * pc.colorScale, 0.1), -1.0, 1.0);
        float mask = smoothstep(0.012, 0.045, abs(s));
        float shaped = sign(s) * pow(max(abs(s), 1e-6), 0.78) * mask;
        col = applyDiverging(shaped);
    } else if (pc.visMode == 3u) {
        float speed = length(macro.xy) / max(pc.inletUx * 1.6, 1e-4);
        vec3 bg = applySequential(clamp(speed, 0.0, 1.0) * 0.25);
        vec3 smokeCol = applySequential(clamp(0.4 + 0.6 * smoke, 0.0, 1.0));
        col = mix(bg, smokeCol, clamp(smoke * pc.colorScale, 0.0, 1.0));
    } else {
        // Standalone LIC streamlines colored by perceptual velocity palette
        float speed = length(macro.xy) / max(pc.inletUx * pc.colorScale, 1e-4);
        vec3 base = applySequential(speed);
        col = mix(base * 0.28, clamp(base * 1.18 + vec3(0.14), 0.0, 1.0), licVal);
    }

    // Optional crisp LIC streamline overlay on Velocity, Vorticity, Pressure, or Smoke fields
    if (pc.licOverlay != 0u && pc.visMode != 4u) {
        float licCentered = licVal - 0.5;
        bool lightBg = (pc.visMode == 1u || pc.visMode == 2u);
        if (lightBg) {
            col = clamp(col * (1.0 + 0.42 * licCentered) + vec3(0.05 * licCentered), 0.0, 1.0);
        } else {
            col = clamp(col * (0.90 + 0.55 * licCentered) + vec3(0.10 * max(licCentered, 0.0)), 0.0, 1.0);
        }
    }

    // Crisp anti-aliased solid obstacle overlay + rim highlight from SDF
    float solidFill = 1.0 - smoothstep(-0.75, 0.35, sdf);
    float rim = (1.0 - smoothstep(0.0, 1.6, abs(sdf))) * 0.85;
    vec3 obstacleCol = vec3(0.16, 0.18, 0.22);
    bool lightBg = (pc.visMode == 1u || pc.visMode == 2u);
    vec3 rimCol = lightBg ? vec3(0.28, 0.32, 0.38) : vec3(0.84, 0.89, 0.95);
    col = mix(col, obstacleCol, solidFill);
    col = mix(col, rimCol, rim * (1.0 - solidFill * 0.4));

    // Interactive brush / eraser / probe cursor preview
    if (pc.showBrush == 1u || pc.showBrush == 2u) {
        vec2 gridPos = simUV * pc.gridSize;
        float dist = length(gridPos - pc.brushGridPos);
        float ring = 1.0 - smoothstep(0.0, 1.5, abs(dist - pc.brushRadius));
        vec3 ringCol = (pc.showBrush == 1u) ? vec3(0.2, 0.95, 0.45) : vec3(0.98, 0.35, 0.25);
        col = mix(col, ringCol, ring * 0.9);
    } else if (pc.showBrush == 3u) {
        vec2 gridPos = simUV * pc.gridSize;
        vec2 d = abs(gridPos - pc.brushGridPos);
        float crossX = (d.x < 0.8 && d.y < 10.0 && d.y > 2.0) ? 1.0 : 0.0;
        float crossY = (d.y < 0.8 && d.x < 10.0 && d.x > 2.0) ? 1.0 : 0.0;
        float dotC = 1.0 - smoothstep(1.2, 2.2, length(d));
        float reticle = clamp(max(max(crossX, crossY), dotC), 0.0, 1.0);
        col = mix(col, vec3(0.20, 0.95, 1.0), reticle * 0.95);
    }

    outColor = vec4(col, 1.0);
}
