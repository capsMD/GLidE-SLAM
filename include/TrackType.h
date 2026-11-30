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

//
// Created by caps on 2/27/26.
//

#ifndef GLIDE_SLAM_TRACKTYPE_H
#define GLIDE_SLAM_TRACKTYPE_H
#pragma once
#include <atomic>
#include <cstdint>

struct RunTimeStats
{
    std::atomic<int>   trackingState{0};
    std::atomic<float> trackingFPS{0.0f};
    std::atomic<float> renderFPS{0.0f};
    std::atomic<int>   totalPoints{0};
    std::atomic<int>   totalFrames{0};
};

enum class TrackType : uint8_t { Direct = 0, Indirect = 1 };

struct TrackSample
{
    uint32_t frameID{0};
    TrackType kind{TrackType::Indirect};
    float chi2{0.0f};
    double ms;
};

#endif //GLIDE_SLAM_TRACKTYPE_H
