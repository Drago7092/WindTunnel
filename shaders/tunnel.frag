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
    uint visMode;        // 0: |u|, 1: vorticity, 2: delta_rho, 3: smoke
    uint showBrush;      // 0: none, 1: brush, 2: eraser
} pc;

layout(binding = 0) uniform sampler2D macroTex;
layout(binding = 1) uniform sampler2D smokeTex;
layout(binding = 2) uniform sampler2D sdfTex;

// Google Turbo colormap approximation
vec3 colormapTurbo(float t) {
    t = clamp(t, 0.0, 1.0);
    const vec4 kRedVec4   = vec4( 0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const vec4 kGreenVec4 = vec4( 0.09140261, 2.19418839,   4.84296658, -14.18503333);
    const vec4 kBlueVec4  = vec4( 0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const vec2 kRedVec2   = vec2(-152.94239396, 59.28637943);
    const vec2 kGreenVec2 = vec2(   4.27729857,  2.82956604);
    const vec2 kBlueVec2  = vec2(-89.90310912, 27.34824973);

    vec4 v4 = vec4(1.0, t, t * t, t * t * t);
    vec2 v2 = v4.zw * v4.z;
    return clamp(vec3(
        dot(v4, kRedVec4)   + dot(v2, kRedVec2),
        dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
        dot(v4, kBlueVec4)  + dot(v2, kBlueVec2)
    ), 0.0, 1.0);
}

// Diverging Cool-Dark-Warm colormap for vorticity
vec3 colormapDiverging(float t) {
    float s = clamp(t, -1.0, 1.0);
    vec3 negColor = vec3(0.10, 0.48, 0.95);
    vec3 midColor = vec3(0.08, 0.09, 0.12);
    vec3 posColor = vec3(0.96, 0.30, 0.14);
    if (s < 0.0) {
        return mix(midColor, negColor, -s);
    }
    return mix(midColor, posColor, s);
}

// High-contrast Cool-Slate-Warm colormap for Cp pressure field
vec3 colormapPressure(float t) {
    float s = clamp(t, -1.0, 1.0);
    vec3 negColor = vec3(0.12, 0.55, 1.00);
    vec3 midColor = vec3(0.11, 0.12, 0.15);
    vec3 posColor = vec3(1.00, 0.34, 0.16);
    if (s < 0.0) {
        return mix(midColor, negColor, -s);
    }
    return mix(midColor, posColor, s);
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

    vec3 col = vec3(0.0);
    if (pc.visMode == 0u) {
        float speed = length(macro.xy) / max(pc.inletUx * pc.colorScale, 1e-4);
        col = colormapTurbo(speed);
    } else if (pc.visMode == 1u) {
        float vort = macro.w / max(pc.inletUx * 0.12 * pc.colorScale, 1e-5);
        col = colormapDiverging(vort);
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
        float shaped = sign(s) * pow(abs(s), 0.78) * mask;
        col = colormapPressure(shaped);
    } else {
        float speed = length(macro.xy) / max(pc.inletUx * 1.6, 1e-4);
        vec3 bg = mix(vec3(0.05, 0.07, 0.11), vec3(0.09, 0.14, 0.22), clamp(speed, 0.0, 1.0));
        vec3 smokeTint = mix(vec3(0.25, 0.72, 0.96), vec3(0.95, 0.98, 1.0), clamp(smoke, 0.0, 1.0));
        col = mix(bg, smokeTint, clamp(smoke * pc.colorScale, 0.0, 1.0));
    }

    // Crisp anti-aliased solid obstacle overlay + rim highlight from SDF
    float solidFill = 1.0 - smoothstep(-0.75, 0.35, sdf);
    float rim = (1.0 - smoothstep(0.0, 1.6, abs(sdf))) * 0.85;
    vec3 obstacleCol = vec3(0.18, 0.20, 0.24);
    vec3 rimCol = vec3(0.80, 0.86, 0.94);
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
