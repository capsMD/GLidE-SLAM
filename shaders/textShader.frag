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

precision mediump float;

in vec2 TexCoord;

uniform sampler2D TexSampler;
uniform vec3 TextColor;

out vec4 fragColor;

void main()
{
    vec4 atlas = texture(TexSampler, TexCoord);
    fragColor = vec4(TextColor, atlas.a);
}
