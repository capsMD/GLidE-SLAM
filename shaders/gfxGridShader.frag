/*
 * GLidE-SLAM - GL-accelerated Indirect-Direct Embedded SLAM
 * Copyright (c) 2025 Carlos Pinheiro / University of Konstanz
 *
 * This file is part of GLidE-SLAM, released under the GNU General Public
 * License version 3. See LICENSE for the full license text.
 *
 * Please cite: Carlos A. Pinheiro de Sousa, Heiko Hamann, and Oliver Deussen,
 * GLidE-SLAM: GL-Accelerated Indirect-Direct Embedded SLAM, IROS 2026.
 * Paper: https://arxiv.org/abs/2607.16897
 */

#version 310 es
precision highp float;

uniform mat4 uInvProj;
uniform mat4 uInvView;
uniform vec2 uViewportSize;

uniform float uGridMainSize;
uniform vec3 uGridMainColor;
uniform float uGridSecSize;
uniform vec3 uGridSecColor;

uniform float uGridHeight;

out vec4 fragColor;

float gridLine(vec2 pos, float cellSize, float lineWidth)
{
    vec2 g  = pos / cellSize;
    vec2 d  = abs(fract(g - 0.5) - 0.5);
    vec2 aa = d / (fwidth(g) * lineWidth);
    return 1.0 - min(min(aa.x, aa.y), 1.0);
}

void main()
{
    //get the raster pixel coordinate and transform to NDC
    vec2 ndc = (gl_FragCoord.xy / uViewportSize) * 2.0 - 1.0;

    //to clip space
    vec4 clip = vec4(ndc, -1.0, 1.0);
    //unproject to camera space
    vec4 view = uInvProj * clip;
    view /= view.w;

    vec3 rayDirView = normalize(view.xyz);
    //transform ray into world coordinates
    vec3 rayDirWorld = normalize((uInvView * vec4(rayDirView, 0.0)).xyz);
    vec3 cameraPos = (uInvView * vec4(0.0, 0.0, 0.0, 1.0)).xyz;

    //height component of ray
    float rayY = rayDirWorld.y;

    //if height component of ray is almos zero (parallel to floor)
    if(abs(rayY) < 1e-5)
        discard;

    //get ray length to floor (grid height in world coord.)
    float rayLength = (uGridHeight - cameraPos.y) / rayY;

    if(( rayLength > 1000.0) || (rayLength <= 0.0))
        discard;

    //hit position on floor
    vec3 rayHitPos = cameraPos + rayDirWorld * rayLength;

    //how "much" the pixel lies on either line, secondary or main
    float secLine = gridLine(rayHitPos.xz, uGridSecSize, 1.0);
    float mainLine = gridLine(rayHitPos.xz, uGridMainSize, 2.0);


    float alpha = max(secLine, mainLine);
    if(alpha <= 0.001)
    discard;

    //initial color takes on value of secondary grid color
    //vec3 lineColor = secLine * uGridSecColor;
    //switch to main color depending on how much pixel is on main line
    vec3 lineColor = mix(uGridSecColor, uGridMainColor, mainLine);

    fragColor = vec4(lineColor,alpha);


}