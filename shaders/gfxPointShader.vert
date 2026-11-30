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
precision lowp float;

layout (location = 0) in vec3 vertexPosition;

uniform mat4 mvpMatrix;
uniform vec3 vRGB;
uniform float pointSize;
out vec3 vColor;

void main()
{
	gl_PointSize = pointSize;
	gl_Position = mvpMatrix*vec4(vertexPosition,1.0);
    vColor = vRGB;
}