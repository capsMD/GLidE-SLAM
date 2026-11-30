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
// Created by caps on 1/9/26.
//

#ifndef ORB_SLAM2_IMAGEHANDLER_H
#define ORB_SLAM2_IMAGEHANDLER_H

#include <opencv2/core.hpp>

namespace ORB_SLAM2
{
    class ImageHandler
    {
    public:
        static float bilinearInterpolation(const cv::Mat& image, float u, float v);
        static void bilinearInterpolationGrad(const cv::Mat& Ix,const cv::Mat& Iy, float u, float v, float& gx, float& gy);
        static cv::Matx44f se3exp(const cv::Matx<float,6,1>& xi);
    };
}
#endif //ORB_SLAM2_IMAGEHANDLER_H