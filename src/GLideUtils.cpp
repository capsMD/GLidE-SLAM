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
// Created by caps on 2/16/26.
//
#include "GLideUtils.h"

std::mutex Logger::logMutex;


glm::vec3 GLideUtils::readInVector(cv::FileStorage& fs, const std::string& parameter)
{
    std::vector<float> v;
    cv::FileNode fn = fs[parameter];

    if (fn.empty() || !fn.isSeq())
        std::cout << "Failed to read" + parameter + " from file." << std::endl;

    fn >> v;
    return glm::vec3(v[0], v[1], v[2]);
}
glm::vec4 GLideUtils::readInVector(cv::FileStorage& fs, const std::string& parameter, float defaultW)
{
    std::vector<float> v;
    cv::FileNode fn = fs[parameter];

    if (fn.empty() || !fn.isSeq())
        std::cout << "Failed to read" + parameter + " from file." << std::endl;

    fn >> v;

    float w = (v.size() >= 4) ? v[3] : defaultW;
    return glm::vec4(v[0], v[1], v[2], w);
}

std::vector<float> GLideUtils::readInVectorN(cv::FileStorage& fs, const std::string& parameter)
{
    std::vector<float> v;
    cv::FileNode fn = fs[parameter];

    if (fn.empty() || !fn.isSeq())
        std::cout << "Failed to read" + parameter + " from file." << std::endl;

    fn >> v;

    return v;
}
bool GLideUtils::ReadConfigFile(const std::string &path, GLideSettings *GLideSettings)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
    {
        Logger::LogError("Failed to open configuration file.");
        return false;
    }

    //Direct tracking params
    GLideSettings->directTrackParams.gradEnergyMin      =fs["DirTrackParams.gradEnergyMin"];
    GLideSettings->directTrackParams.patchSize      = fs["DirTrackParams.patchSize"];
    GLideSettings->directTrackParams.nLevels        = fs["DirTrackParams.nLevels"];
    GLideSettings->directTrackParams.scaleFactor    = fs["DirTrackParams.scaleFactor"];

    GLideSettings->directTrackParams.maxBadChi2         =fs["DirTrackParams.maxBadChi2"];
    GLideSettings->directTrackParams.maxDegradedChi2       =fs["DirTrackParams.maxDegradedChi2"];

    GLideSettings->directTrackParams.maxWarmup          = fs["DirTrackParams.maxWarmup"];
    GLideSettings->directTrackParams.useUndistort    = fs["DirTrackParams.useUndistort"];

    GLideSettings->directTrackParams.maxFramesDirect= fs["DirTrackParams.maxFramesDirect"];
    GLideSettings->directTrackParams.maxRecoveryFrames = fs["DirTrackParams.maxRecoveryFrames"];

    GLideSettings->directTrackParams.maxPoints      = fs["DirTrackParams.maxPoints"];
    GLideSettings->directTrackParams.enableAlign    = fs["DirTrackParams.enableAlign"];
    GLideSettings->directTrackParams.searchRadius   = fs["DirTrackParams.searchRadius"];
    GLideSettings->directTrackParams.huberK        = fs["DirTrackParams.huberK"];
    GLideSettings->directTrackParams.epsNorm        = fs["DirTrackParams.epsNorm"];
    GLideSettings->directTrackParams.minPoints        = fs["DirTrackParams.minPoints"];
    GLideSettings->directTrackParams.maxIterations  = fs["DirTrackParams.maxIterations"];
    GLideSettings->directTrackParams.mMaxDivCount       = fs["DirTrackParams.maxDivCount"];

    // vec4 (per-level thresholds)
    GLideSettings->directTrackParams.searchThreshold = readInVectorN(fs, "DirTrackParams.searchThreshold");
    GLideSettings->directTrackParams.rejectThreshold = readInVectorN(fs, "DirTrackParams.rejectThreshold");
    GLideSettings->directTrackParams.maxShift        = readInVectorN(fs, "DirTrackParams.maxShift");


    //read in viewer slamSettings
    GLideSettings->GlideEngineParams.render = fs["GLideEngineParams.render"];
    GLideSettings->GlideEngineParams.render2D = fs["GLideEngineParams.render2D"];
    GLideSettings->GlideEngineParams.maxCamFramesRender = fs["GLideEngineParams.maxCamFramesRender"];
    GLideSettings->GlideEngineParams.renderFireFrames = fs["GLideEngineParams.renderFireFrames"];

    GLideSettings->GlideEngineParams.logGPUTiming = fs["GLideEngineParams.logTiming"];
    GLideSettings->GlideEngineParams.mainWindowWidth = fs["GLideEngineParams.mainWindowWidth"];
    GLideSettings->GlideEngineParams.mainWindowHeight = fs["GLideEngineParams.mainWindowHeight"];
    GLideSettings->GlideEngineParams.sideWindowWidth = fs["GLideEngineParams.sideWindowWidth"];
    GLideSettings->GlideEngineParams.sideWindowHeight = fs["GLideEngineParams.sideWindowHeight"];
    GLideSettings->GlideEngineParams.windowFramesTitle = static_cast<std::string>(fs["GLideEngineParams.windowFramesTitle"]);
    GLideSettings->GlideEngineParams.windowMapTitle = static_cast<std::string>(fs["GLideEngineParams.windowMapTitle"]);
    GLideSettings->GlideEngineParams.scaleFactor = fs["GLideEngineParams.scaleFactor"];
    GLideSettings->GlideEngineParams.camMoveFactor = fs["GLideEngineParams.mouseMoveFactor"];
    GLideSettings->GlideEngineParams.cameraFollow = fs["GLideEngineParams.cameraFollow"];
    GLideSettings->GlideEngineParams.followDistance = fs["GLideEngineParams.followDistance"];
    GLideSettings->GlideEngineParams.followHeight = fs["GLideEngineParams.followHeight"];

    GLideSettings->GlideEngineParams.bgColor                = readInVector(fs, "GLideEngineParams.bgColor");
    GLideSettings->GlideEngineParams.currentKeyFrameColor = readInVector(fs, "GLideEngineParams.currentKeyFrameColor");
    GLideSettings->GlideEngineParams.allKeyFrameColor = readInVector(fs, "GLideEngineParams.allKeyFrameColor");
    GLideSettings->GlideEngineParams.tweenFrameDirectColor = readInVector(fs, "GLideEngineParams.tweenFrameDirectColor");
    GLideSettings->GlideEngineParams.tweenFrameColor = readInVector(fs, "GLideEngineParams.tweenFrameColor");
    GLideSettings->GlideEngineParams.mapPointsColor = readInVector(fs, "GLideEngineParams.mapPointsColor");
    GLideSettings->GlideEngineParams.mapPointsRefColor = readInVector(fs, "GLideEngineParams.mapPointsRefColor");
    GLideSettings->GlideEngineParams.featureLinesColor = readInVector(fs, "GLideEngineParams.featureLinesColor");

    //grid
    GLideSettings->GlideEngineParams.gridMainColor = readInVector(fs, "GLideEngineParams.gridMainColor");
    GLideSettings->GlideEngineParams.gridSecColor = readInVector(fs, "GLideEngineParams.gridSecColor");
    GLideSettings->GlideEngineParams.gridMainSize = fs["GLideEngineParams.gridMainSize"];
    GLideSettings->GlideEngineParams.gridSecSize = fs["GLideEngineParams.gridSecSize"];
    GLideSettings->GlideEngineParams.gridHeight = fs["GLideEngineParams.gridHeight"];
    GLideSettings->GlideEngineParams.renderGrid = fs["GLideEngineParams.renderGrid"];

    GLideSettings->GlideEngineParams.fov = fs["GLideEngineParams.fov"];
    GLideSettings->GlideEngineParams.far = fs["GLideEngineParams.far"];
    GLideSettings->GlideEngineParams.near = fs["GLideEngineParams.near"];
    GLideSettings->GlideEngineParams.featuresMaxDepth = fs["GLideEngineParams.featuresMaxDepth"];

    return true;
}
