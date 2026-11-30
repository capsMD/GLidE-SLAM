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

#include "GLideIO.h"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <exception>

#ifdef GLIDE_WITH_DEPTHAI
#include <depthai/depthai.hpp>
#endif

#ifndef GLIDE_PLATFORM_RADXA
#define GLIDE_PLATFORM_RADXA 0
#endif

#ifndef GLIDE_PLATFORM_JETSON
#define GLIDE_PLATFORM_JETSON 0
#endif


static double getCurrentTimeSeconds()
{
    return static_cast<double>(cv::getTickCount()) / cv::getTickFrequency();
}

static std::string fourccToString(int fourcc)
{
    char code[5] = {
        static_cast<char>(fourcc & 0xFF),
        static_cast<char>((fourcc >> 8) & 0xFF),
        static_cast<char>((fourcc >> 16) & 0xFF),
        static_cast<char>((fourcc >> 24) & 0xFF),
        '\0'
    };
    return std::string(code);
}

static void configureV4L2Webcam(cv::VideoCapture& cap, int width, int height, int fps)
{
    cap.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
    cap.set(cv::CAP_PROP_FRAME_WIDTH, width);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, height);
    cap.set(cv::CAP_PROP_FPS, fps);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
}

static void logV4L2WebcamMode(const cv::VideoCapture& cap, int requestedWidth, int requestedHeight, int requestedFps)
{
    const int actualWidth = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int actualHeight = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double actualFps = cap.get(cv::CAP_PROP_FPS);
    const int actualFourcc = static_cast<int>(cap.get(cv::CAP_PROP_FOURCC));

    std::cerr << "Webcam requested: " << requestedWidth << "x" << requestedHeight
              << "@" << requestedFps << " MJPG" << std::endl;
    std::cerr << "Webcam actual: " << actualWidth << "x" << actualHeight
              << "@" << actualFps << " " << fourccToString(actualFourcc) << std::endl;

    if (actualWidth != requestedWidth || actualHeight != requestedHeight ||
        (actualFps > 0.0 && actualFps + 1.0 < requestedFps) ||
        fourccToString(actualFourcc) != "MJPG")
    {
        std::cerr << "Warning: webcam backend did not accept the full requested mode." << std::endl;
    }
}

static void killStaleLibcamera()
{
    std::system("pkill -x libcamera-vid >/dev/null 2>&1");
}

// ============================================================
// IGLideIO
// ============================================================

IGLideIO::~IGLideIO()
{
}

// ============================================================
// InputFromFile
// ============================================================

InputFromFile::InputFromFile(const std::string& path,
                             const std::vector<std::string>& fileNames)
    : m_isOpen(false),
      m_path(path),
      m_imageFiles(fileNames),
      m_NImages(static_cast<int>(fileNames.size())),
      m_imageIndex(0)
{
    m_isOpen = (m_NImages > 0);
}

InputFromFile::InputFromFile(const std::string& path,
                             const std::vector<std::string>& fileNames,
                             const std::vector<double>& timeStamps)
    : m_isOpen(false),
      m_path(path),
      m_imageFiles(fileNames),
      m_NImages(static_cast<int>(fileNames.size())),
      m_timeStamps(timeStamps),
      m_imageIndex(0)
{
    m_isOpen = (m_NImages > 0);
}

void InputFromFile::getNextFrame(cv::Mat& frame, double& timeStamp)
{
    frame.release();
    timeStamp = 0.0;

    if (!m_isOpen)
        return;

    if (m_imageIndex >= m_imageFiles.size())
    {
        m_isOpen = false;
        return;
    }

    const uint32_t index = m_imageIndex;

    std::string fullPath = m_path + "/" + m_imageFiles[index];
    frame = cv::imread(fullPath, cv::IMREAD_UNCHANGED);

    if (!m_timeStamps.empty() && index < m_timeStamps.size())
        timeStamp = m_timeStamps[index];
    else
        timeStamp = static_cast<double>(index);

    m_imageIndex++;

    if (frame.empty())
    {
        std::cerr << "Failed to read image: " << fullPath << std::endl;
        return;
    }

    if (m_imageIndex >= m_imageFiles.size())
        m_isOpen = false;
}

void InputFromFile::getNextFrame(int index, cv::Mat& frame, double& timeStamp)
{
    frame.release();
    timeStamp = 0.0;

    if (index < 0 || index >= m_NImages)
        return;

    std::string fullPath = m_path + "/" + m_imageFiles[index];
    frame = cv::imread(fullPath, cv::IMREAD_UNCHANGED);

    if (!m_timeStamps.empty() && index < static_cast<int>(m_timeStamps.size()))
        timeStamp = m_timeStamps[index];
    else
        timeStamp = static_cast<double>(index);

    if (frame.empty())
    {
        std::cerr << "Failed to read image: " << fullPath << std::endl;
        return;
    }
}

bool InputFromFile::isOpen()
{
    return m_isOpen;
}

int InputFromFile::getNImages()
{
    return m_NImages;
}

void InputFromFile::close()
{
    m_isOpen = false;
}

// ============================================================
// ICameraCapture
// ============================================================

ICameraCapture::~ICameraCapture()
{
}

void ICameraCapture::setManualFocus(int value)
{
    (void)value;
}

void ICameraCapture::setExposure(int value)
{
    (void)value;
}

void ICameraCapture::setIso(int value)
{
    (void)value;
}

// ============================================================
// WebcamCapture
// ============================================================

WebcamCapture::WebcamCapture(int cameraIndex)
    : m_width(0),
      m_height(0),
      m_fps(0),
      m_cameraIndex(cameraIndex)
{
}

WebcamCapture::~WebcamCapture()
{
    close();
}

bool WebcamCapture::open(int width, int height, int fps)
{
    close();

    m_width = width;
    m_height = height;
    m_fps = fps;

#if GLIDE_PLATFORM_RADXA

    std::ostringstream ss;

    ss << "v4l2src device=/dev/video" << m_cameraIndex << " ! "
       << "image/jpeg,width=" << width
       << ",height=" << height
       << ",framerate=" << fps << "/1 ! "
       << "mppjpegdec ! "
       << "video/x-raw,format=NV12 ! "
       << "appsink drop=true max-buffers=1 sync=false";

    std::cerr << "Opening Radxa GStreamer camera pipeline:" << std::endl;
    std::cerr << ss.str() << std::endl;

    if (!m_cap.open(ss.str(), cv::CAP_GSTREAMER))
    {
        std::cerr << "Failed to open Radxa GStreamer camera pipeline." << std::endl;
        return false;
    }

    return true;

#elif GLIDE_PLATFORM_JETSON

    std::ostringstream ss;

    ss << "v4l2src device=/dev/video" << m_cameraIndex << " ! "
       << "image/jpeg,width=" << width
       << ",height=" << height
       << ",framerate=" << fps << "/1 ! "
       << "jpegparse ! "
       << "nvv4l2decoder mjpeg=1 ! "
       << "nvvidconv ! "
       << "video/x-raw,format=BGRx ! "
       << "videoconvert ! "
       << "video/x-raw,format=BGR ! "
       << "appsink drop=true max-buffers=1 sync=false";

    if (!m_cap.open(ss.str(), cv::CAP_GSTREAMER))
    {
        std::cerr << "Failed to open GStreamer camera pipeline:" << std::endl;
        std::cerr << ss.str() << std::endl;
        std::cerr << "Falling back to OpenCV V4L2 camera index " << m_cameraIndex << std::endl;

        m_cap.open(m_cameraIndex, cv::CAP_V4L2);

        if (!m_cap.isOpened())
            return false;

        configureV4L2Webcam(m_cap, width, height, fps);
        logV4L2WebcamMode(m_cap, width, height, fps);
    }

    return true;

#else

    m_cap.open(m_cameraIndex, cv::CAP_V4L2);

    if (!m_cap.isOpened())
        return false;

    configureV4L2Webcam(m_cap, width, height, fps);
    logV4L2WebcamMode(m_cap, width, height, fps);

    return true;

#endif
}

void WebcamCapture::close()
{
    if (m_cap.isOpened())
        m_cap.release();
}

bool WebcamCapture::readGray(cv::Mat& gray)
{
    cv::Mat frame;

    if (!m_cap.read(frame) || frame.empty())
        return false;

#if GLIDE_PLATFORM_RADXA
    if (frame.channels() == 1 && frame.rows >= m_height && frame.cols == m_width)
    {
        gray = frame.rowRange(0, m_height).clone();
        return true;
    }
#endif

    if (frame.channels() == 1)
        gray = frame.clone();
    else
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

    return true;
}

bool WebcamCapture::readBGR(cv::Mat& bgr)
{
    if (!m_cap.read(bgr) || bgr.empty())
        return false;

    return true;
}

void WebcamCapture::setManualFocus(int value)
{
    m_cap.set(cv::CAP_PROP_AUTOFOCUS, 0);
    m_cap.set(cv::CAP_PROP_FOCUS, value);
}

void WebcamCapture::setExposure(int value)
{
    m_cap.set(cv::CAP_PROP_AUTO_EXPOSURE, 0.25);
    m_cap.set(cv::CAP_PROP_EXPOSURE, value);
}

void WebcamCapture::setIso(int value)
{
    (void)value;
}

// ============================================================
// LibcameraCapture
// ============================================================

LibcameraCapture::LibcameraCapture()
    : m_pipe(NULL),
      m_width(0),
      m_height(0),
      m_fps(0),
      m_frameBytes(0),
      m_exposure(15000),
      m_gain(2.0)
{
}

LibcameraCapture::~LibcameraCapture()
{
    close();
}

bool LibcameraCapture::open(int width, int height, int fps)
{
    close();

    m_width = width;
    m_height = height;
    m_fps = fps;

    if (m_fps > 43)
        m_fps = 43;

    m_frameBytes = static_cast<size_t>(m_width * m_height * 3 / 2);
    m_buffer.resize(m_frameBytes);

    std::ostringstream cmd;

    cmd << "/usr/bin/libcamera-vid -t 0 -n "
        << "--mode 1296:972 "
        << "--width " << m_width << " "
        << "--height " << m_height << " "
        << "--framerate " << m_fps << " "
        << "--shutter " << m_exposure << " "
        << "--gain " << m_gain << " "
        << "--awbgains 1.4,1.8 "
        << "--denoise off "
        << "--sharpness 0.0 "
        << "--contrast 1.0 "
        << "--brightness 0.0 "
        << "--saturation 1.0 "
        << "--codec yuv420 "
        << "-o - 2>/dev/null";

    m_cmd = cmd.str();

    std::cout << "Opening libcamera command:" << std::endl;
    std::cout << m_cmd << std::endl;

    killStaleLibcamera();

    m_pipe = popen(m_cmd.c_str(), "r");

    if (!m_pipe)
    {
        std::cerr << "Failed to start libcamera-vid" << std::endl;
        return false;
    }

    return true;
}

void LibcameraCapture::close()
{
    if (m_pipe)
    {
        pclose(m_pipe);
        m_pipe = NULL;
    }
}

bool LibcameraCapture::readGray(cv::Mat& gray)
{
    if (!readRawFrame())
        return false;

    cv::Mat yuv(m_height + m_height / 2, m_width, CV_8UC1, &m_buffer[0]);
    gray = yuv.rowRange(0, m_height).clone();

    return true;
}

bool LibcameraCapture::readBGR(cv::Mat& bgr)
{
    if (!readRawFrame())
        return false;

    cv::Mat yuv(m_height + m_height / 2, m_width, CV_8UC1, &m_buffer[0]);
    cv::cvtColor(yuv, bgr, cv::COLOR_YUV2BGR_I420);

    return true;
}

void LibcameraCapture::setManualFocus(int value)
{
    // Pi Camera Module v1/v2 usually has fixed focus.
    (void)value;
}

void LibcameraCapture::setExposure(int value)
{
    m_exposure = value;
}

void LibcameraCapture::setIso(int value)
{
    /*
     * libcamera uses analog gain, not ISO directly.
     * Rough mapping only.
     */
    if (value > 0)
        m_gain = static_cast<double>(value) / 400.0;
}

bool LibcameraCapture::readRawFrame()
{
    if (!m_pipe)
        return false;

    size_t totalRead = 0;

    while (totalRead < m_frameBytes)
    {
        size_t n = fread(&m_buffer[0] + totalRead,
                         1,
                         m_frameBytes - totalRead,
                         m_pipe);

        if (n == 0)
            return false;

        totalRead += n;
    }

    return true;
}

// ============================================================
// OakDCapture
// ============================================================

OakDCapture::OakDCapture()
    : m_width(0),
      m_height(0),
      m_fps(0),
      m_focus(130),
      m_exposureUs(10000),
      m_iso(800),
      m_whiteBalance(4000)
#ifdef GLIDE_WITH_DEPTHAI
      ,
      m_device(NULL)
#endif
{
}

OakDCapture::~OakDCapture()
{
    close();
}

bool OakDCapture::open(int width, int height, int fps)
{
#ifndef GLIDE_WITH_DEPTHAI
    (void)width;
    (void)height;
    (void)fps;

    std::cerr << "OakDCapture requested, but GLIDE_WITH_DEPTHAI is not enabled." << std::endl;
    std::cerr << "Build with DepthAI support to use OAK-D directly." << std::endl;

    return false;
#else
    close();

    m_width = width;
    m_height = height;
    m_fps = fps;

    dai::Pipeline pipeline;

    auto camRgb = pipeline.create<dai::node::ColorCamera>();
    auto xoutVideo = pipeline.create<dai::node::XLinkOut>();
    auto xinControl = pipeline.create<dai::node::XLinkIn>();

    xoutVideo->setStreamName("video");
    xinControl->setStreamName("control");

    camRgb->setBoardSocket(dai::CameraBoardSocket::CAM_A);
    camRgb->setResolution(dai::ColorCameraProperties::SensorResolution::THE_1080_P);
    camRgb->setVideoSize(m_width, m_height);
    camRgb->setFps(m_fps);
    camRgb->setInterleaved(false);
    camRgb->setColorOrder(dai::ColorCameraProperties::ColorOrder::BGR);

    camRgb->video.link(xoutVideo->input);
    xinControl->out.link(camRgb->inputControl);

    try
    {
        m_device = new dai::Device(pipeline);

        m_videoQueue = m_device->getOutputQueue("video", 4, false);
        m_controlQueue = m_device->getInputQueue("control");

        applyControls();
    }
    catch (const std::exception& e)
    {
        std::cerr << "Failed to open OAK-D: " << e.what() << std::endl;
        close();
        return false;
    }

    return true;
#endif
}

void OakDCapture::close()
{
#ifdef GLIDE_WITH_DEPTHAI
    m_videoQueue.reset();
    m_controlQueue.reset();

    if (m_device)
    {
        delete m_device;
        m_device = NULL;
    }
#endif
}

bool OakDCapture::readGray(cv::Mat& gray)
{
    cv::Mat bgr;

    if (!readBGR(bgr))
        return false;

    if (bgr.channels() == 1)
        gray = bgr.clone();
    else
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);

    return true;
}

bool OakDCapture::readBGR(cv::Mat& bgr)
{
#ifndef GLIDE_WITH_DEPTHAI
    bgr.release();
    return false;
#else
    if (!m_videoQueue)
        return false;

    std::shared_ptr<dai::ImgFrame> imgFrame;

    try
    {
        imgFrame = m_videoQueue->get<dai::ImgFrame>();
    }
    catch (const std::exception& e)
    {
        std::cerr << "Failed to read OAK-D frame: " << e.what() << std::endl;
        return false;
    }

    if (!imgFrame)
        return false;

    bgr = imgFrame->getCvFrame().clone();

    return !bgr.empty();
#endif
}

void OakDCapture::setManualFocus(int value)
{
    m_focus = value;
    applyControls();
}

void OakDCapture::setExposure(int value)
{
    m_exposureUs = value;
    applyControls();
}

void OakDCapture::setIso(int value)
{
    m_iso = value;
    applyControls();
}

void OakDCapture::applyControls()
{
#ifdef GLIDE_WITH_DEPTHAI
    if (!m_controlQueue)
        return;

    dai::CameraControl ctrl;

    ctrl.setManualFocus(m_focus);
    ctrl.setManualExposure(m_exposureUs, m_iso);
    ctrl.setManualWhiteBalance(m_whiteBalance);

    m_controlQueue->send(ctrl);
#endif
}

// ============================================================
// InputFromStream
// ============================================================

InputFromStream::InputFromStream(CameraType camType, int width, int height, int fps, int cameraIndex)
    : m_isOpen(false),
      m_streamID(""),
      m_isGray(true),
      m_CamType(camType),
      m_width(width),
      m_height(height),
      m_fps(fps),
      m_cameraIndex(cameraIndex),
      m_focus(0),
      m_exposure(0),
      m_iso(0),
      m_camCapture(NULL)
{
    if (m_CamType == WEB)
    {
        m_camCapture = new WebcamCapture(m_cameraIndex);
    }
    else if (m_CamType == PI_1_3 || m_CamType == PI_2)
    {
        m_camCapture = new LibcameraCapture();
    }
    else if (m_CamType == OAK_D)
    {
        m_camCapture = new OakDCapture();
    }

    if (!m_camCapture)
    {
        std::cerr << "No camera backend created" << std::endl;
        m_isOpen = false;
        return;
    }

    m_isOpen = m_camCapture->open(m_width, m_height, m_fps);
}

InputFromStream::~InputFromStream()
{
    close();

    if (m_camCapture)
    {
        delete m_camCapture;
        m_camCapture = NULL;
    }
}

void InputFromStream::getNextFrame(cv::Mat& frame, double& timeStamp)
{
    frame.release();
    timeStamp = 0.0;

    if (!m_isOpen || !m_camCapture)
        return;

    bool ok = false;

    if (m_isGray)
        ok = m_camCapture->readGray(frame);
    else
        ok = m_camCapture->readBGR(frame);

    if (!ok || frame.empty())
    {
        frame.release();
        return;
    }

    timeStamp = getCurrentTimeSeconds();
}

void InputFromStream::getNextFrame(int index, cv::Mat& frame, double& timeStamp)
{
    (void)index;
    getNextFrame(frame, timeStamp);
}

void InputFromStream::close()
{
    if (m_camCapture)
        m_camCapture->close();

    m_isOpen = false;
}

bool InputFromStream::isOpen()
{
    return m_isOpen;
}

void InputFromStream::setManualFocus(int value)
{
    m_focus = value;

    if (m_camCapture)
        m_camCapture->setManualFocus(value);
}

void InputFromStream::setExposure(int value)
{
    m_exposure = value;

    if (m_camCapture)
        m_camCapture->setExposure(value);
}

void InputFromStream::setIso(int value)
{
    m_iso = value;

    if (m_camCapture)
        m_camCapture->setIso(value);
}
