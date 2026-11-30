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
// Created by caps on 4/28/26.
//

#ifndef GLIDE_SLAM_GLIDE_I_O_H
#define GLIDE_SLAM_GLIDE_I_O_H

#include <vector>
#include <string>
#include <stdint.h>
#include <cstdio>
#include <memory>
#include <atomic>

// OpenCV
#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>

#ifdef GLIDE_WITH_DEPTHAI
namespace dai
{
    class Device;
    class DataOutputQueue;
    class DataInputQueue;
}
#endif



class IGLideIO
{
public:
    virtual ~IGLideIO();

    virtual void getNextFrame(cv::Mat& frame, double& timeStamp) = 0;
    virtual void getNextFrame(int index, cv::Mat& frame, double& timeStamp) = 0;

    virtual bool isOpen() = 0;
    virtual void close() = 0;
};

class InputFromFile : public IGLideIO
{
public:
    InputFromFile(const std::string& path,
                  const std::vector<std::string>& fileNames);

    InputFromFile(const std::string& path,
                  const std::vector<std::string>& fileNames,
                  const std::vector<double>& timeStamps);

    void getNextFrame(cv::Mat& frame, double& timeStamp) override;
    void getNextFrame(int index, cv::Mat& frame, double& timeStamp) override;

    bool isOpen() override;
    int getNImages();
    void close() override;

private:
    bool m_isOpen;
    std::string m_path;
    std::vector<std::string> m_imageFiles;
    int m_NImages;
    std::vector<double> m_timeStamps;
    uint32_t m_imageIndex;
};

class ICameraCapture
{
public:
    virtual ~ICameraCapture();

    virtual bool open(int width, int height, int fps) = 0;
    virtual void close() = 0;

    virtual bool readGray(cv::Mat& gray) = 0;
    virtual bool readBGR(cv::Mat& bgr) = 0;

    virtual void setManualFocus(int value);
    virtual void setExposure(int value);
    virtual void setIso(int value);
};

class WebcamCapture : public ICameraCapture
{
public:
    explicit WebcamCapture(int cameraIndex = 0);
    ~WebcamCapture();

    bool open(int width, int height, int fps) override;
    void close() override;

    bool readGray(cv::Mat& gray) override;
    bool readBGR(cv::Mat& bgr) override;

    void setManualFocus(int value) override;
    void setExposure(int value) override;
    void setIso(int value) override;

private:
    cv::VideoCapture m_cap;

    int m_width;
    int m_height;
    int m_fps;
    int m_cameraIndex;
};

class LibcameraCapture : public ICameraCapture
{
public:
    LibcameraCapture();
    ~LibcameraCapture();

    bool open(int width, int height, int fps) override;
    void close() override;

    bool readGray(cv::Mat& gray) override;
    bool readBGR(cv::Mat& bgr) override;

    void setManualFocus(int value) override;
    void setExposure(int value) override;
    void setIso(int value) override;

private:
    bool readRawFrame();

private:
    FILE* m_pipe;

    int m_width;
    int m_height;
    int m_fps;

    size_t m_frameBytes;

    int m_exposure;
    double m_gain;

    std::vector<unsigned char> m_buffer;
    std::string m_cmd;
};

class OakDCapture : public ICameraCapture
{
public:
    OakDCapture();
    ~OakDCapture();

    bool open(int width, int height, int fps) override;
    void close() override;

    bool readGray(cv::Mat& gray) override;
    bool readBGR(cv::Mat& bgr) override;

    void setManualFocus(int value) override;
    void setExposure(int value) override;
    void setIso(int value) override;

private:
    void applyControls();

private:
    int m_width;
    int m_height;
    int m_fps;

    int m_focus;
    int m_exposureUs;
    int m_iso;
    int m_whiteBalance;

#ifdef GLIDE_WITH_DEPTHAI
    dai::Device* m_device;
    std::shared_ptr<dai::DataOutputQueue> m_videoQueue;
    std::shared_ptr<dai::DataInputQueue> m_controlQueue;
#endif
};

class InputFromStream : public IGLideIO
{
public:
    enum CameraType
    {
        WEB,
        OAK_D,
        PI_1_3,
        PI_2
    };

    InputFromStream(CameraType camType, int width, int height, int fps, int cameraIndex = 0);
    ~InputFromStream();

    void getNextFrame(cv::Mat& frame, double& timeStamp) override;
    void getNextFrame(int index, cv::Mat& frame, double& timeStamp) override;

    void close() override;
    bool isOpen() override;

    void setManualFocus(int value);
    void setExposure(int value);
    void setIso(int value);

private:
    InputFromStream(const InputFromStream&);
    InputFromStream& operator=(const InputFromStream&);

private:
    bool m_isOpen;
    std::string m_streamID;
    bool m_isGray;

    CameraType m_CamType;

    int m_width;
    int m_height;
    int m_fps;
    int m_cameraIndex;

    int m_focus;
    int m_exposure;
    int m_iso;

    ICameraCapture* m_camCapture;
};

#endif // GLIDE_SLAM_GLIDE_I_O_H
