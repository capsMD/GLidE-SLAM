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

#include "GLideEngine.h"
#include "GLideUtils.h"

// Manual definitions for GL_EXT_disjoint_timer_query (OpenGL ES)
#ifndef GL_TIME_ELAPSED_EXT
#define GL_TIME_ELAPSED_EXT 0x88BF
#endif

#ifndef GL_QUERY_RESULT_EXT
#define GL_QUERY_RESULT_EXT 0x8866
#endif

#ifndef GL_QUERY_RESULT_AVAILABLE_EXT
#define GL_QUERY_RESULT_AVAILABLE_EXT 0x8867
#endif
// put this near the top of GLideEngine.cpp (after the GLES includes)

static void (*p_glGetQueryObjectui64vEXT)(GLuint, GLenum, GLuint64*) = nullptr;

#if GLIDE_DEBUG_DIRECT_TRACKING
static std::string matDebugInfo(const cv::Mat& mat)
{
    if (mat.empty())
        return "empty";

    return std::to_string(mat.cols) + "x" + std::to_string(mat.rows) +
           " type=" + std::to_string(mat.type()) +
           " channels=" + std::to_string(mat.channels()) +
           " continuous=" + std::to_string(mat.isContinuous());
}
#endif

void GLideEngine::initTimerQueryExtension()
{
    p_glGetQueryObjectui64vEXT =
        (decltype(p_glGetQueryObjectui64vEXT))eglGetProcAddress("glGetQueryObjectui64vEXT");

    if (!p_glGetQueryObjectui64vEXT)
        m_logTiming = false;
}

bool GLideCompute::initialize()
{
    //TODO: Take all from gpuEngineSettings

    m_render = m_GLideSettings->GlideEngineParams.render;
    m_render2D = m_GLideSettings->GlideEngineParams.render2D && m_render;

    m_frameWidth = m_GLideSettings->directTrackParams.width;
    m_frameHeight = m_GLideSettings->directTrackParams.height;
    m_nLevels = m_GLideSettings->directTrackParams.nLevels;
    m_patchSize = m_GLideSettings->directTrackParams.patchSize;
    m_patchCenter = static_cast<float>((m_patchSize - 1)) * 0.5f;
    m_patchArea = m_patchSize * m_patchSize;
    m_scaleFactor = m_GLideSettings->directTrackParams.scaleFactor;
    m_gradEnergyMin = m_GLideSettings->directTrackParams.gradEnergyMin;
    m_maxDivergenceCount = m_GLideSettings->directTrackParams.mMaxDivCount;

    m_fx = m_GLideSettings->directTrackParams.fx;
    m_fy = m_GLideSettings->directTrackParams.fy;
    m_cx = m_GLideSettings->directTrackParams.cx;
    m_cy = m_GLideSettings->directTrackParams.cy;

    m_k1 = m_GLideSettings->directTrackParams.k1;
    m_k2 = m_GLideSettings->directTrackParams.k2;
    m_k3 = m_GLideSettings->directTrackParams.k3;
    m_p1 = m_GLideSettings->directTrackParams.p1;
    m_p2 = m_GLideSettings->directTrackParams.p2;

    cv::Mat K = (cv::Mat_<float>(3,3) <<
    m_fx, 0.0f, m_cx,
    0.0f, m_fy, m_cy,
    0.0f, 0.0f, 1.0f);

    cv::Mat dist = (cv::Mat_<float>(1,5) <<
        m_k1, m_k2, m_p1, m_p2, m_k3    );

    m_useUndistort = m_GLideSettings->directTrackParams.useUndistort;

    m_enableAlign = m_GLideSettings->directTrackParams.enableAlign;
    m_searchRadius = m_GLideSettings->directTrackParams.searchRadius;
    m_huberK = m_GLideSettings->directTrackParams.huberK;

    // Per-level thresholds
    m_searchThreshold = m_GLideSettings->directTrackParams.searchThreshold;
    m_rejectThreshold = m_GLideSettings->directTrackParams.rejectThreshold;
    m_maxShift = m_GLideSettings->directTrackParams.maxShift;

    for (auto& th : m_maxShift)
        th*=1.25f;

    for (auto& th : m_rejectThreshold)
        th*=1.0f;

    for (auto& th : m_searchThreshold)
        th*=0.710f;



    m_maxDisplayMSE = m_rejectThreshold[0];

    m_invScaleFactors.resize(m_nLevels);
    m_invScaleFactors[0] = 1.0f;

    m_maxPoints = m_GLideSettings->directTrackParams.maxPoints;
    m_maxIterations = m_GLideSettings->directTrackParams.maxIterations;
    m_epsNorm = m_GLideSettings->directTrackParams.epsNorm;
    m_minPoints = m_GLideSettings->directTrackParams.minPoints;

    m_maxIterationsPerLevel = {4,4,4,4,4,4,2,2};



    for (int i = 1; i < m_nLevels; i++)
    {
        m_invScaleFactors[i] = (m_invScaleFactors[i - 1]/m_scaleFactor);
    }

    bool iniitalizeOk = true;


    if (m_useUndistort)
    {
        if (!initializeUndistort(K, dist))
        {
            Logger::LogError("GPUCompute: Error at initializeUndistort.");
            return false; // abort init
        }
    }
    if (!initializeImagePyramids())
    {
        Logger::LogError("GPUCompute: Error at initialize ImagePyramids.");
        iniitalizeOk = false;
    }
    if (!initializePreCompute())
    {
        Logger::LogError("GPUCompute: Error at initialize PreCompute.");
        iniitalizeOk = false;
    }
    if (!initializeTrack())
    {
        Logger::LogError("GPUCompute: Error at initialize Track.");
        iniitalizeOk = false;
    }

    if (m_render2D)
    {
        if (!initializeDisplayTextures())
        {
            Logger::LogError("GPUCompute: Error at initialize display textures.");
            iniitalizeOk = false;
        }
    }
    return iniitalizeOk;
}

bool GLideCompute::initializeDisplayTextures()
{
    //allocate for textures
    glGenTextures(1, &m_displayTextureFront);
    glBindTexture(GL_TEXTURE_2D, m_displayTextureFront);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, m_frameWidth, m_frameHeight);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glGenTextures(1, &m_displayTextureBack);
    glBindTexture(GL_TEXTURE_2D, m_displayTextureBack);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, m_frameWidth, m_frameHeight);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    glBindTexture(GL_TEXTURE_2D, 0);
    return glGetError() == GL_NO_ERROR;
}

bool GLideCompute::setShaders(const std::map<std::string, std::shared_ptr<Shader> >& shaders)
{
    auto it = shaders.find("convert8UCTo32FShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: convert8UCTo32FShader"); return false; }
    GLuint convert8To32FShader = it->second->getHandle();

    it = shaders.find("pyrGauss32FShader");
    if (it == shaders.end() || !it->second)
    { Logger::LogError("Failed to load: pyrGauss32FShader"); return false; }
    GLuint gaussShader32FShader = it->second->getHandle();

    it = shaders.find("pyrResizeShader");
    if (it == shaders.end() || !it->second)
    { Logger::LogError("Failed to load: pyrResizeShader"); return false; }
    GLuint pyrResizeShader = it->second->getHandle();


    it = shaders.find("preComputeShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: preComputeShader"); return false; }
    GLuint preComputeShader = it->second->getHandle();

    it = shaders.find("preComputeRedH1Shader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: preComputeRedH1Shader"); return false; }
    GLuint preComputeRedH1Shader = it->second->getHandle();

    it = shaders.find("preComputeRedH2Shader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: preComputeRedH2Shader"); return false; }
    GLuint preComputeRedH2Shader = it->second->getHandle();


    it = shaders.find("trackIter0Shader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: trackIter0Shader"); return false; }
    GLuint trackIter0Shader = it->second->getHandle();

    it = shaders.find("trackIterAllShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: trackIterAllShader"); return false; }
    GLuint trackIterAllShader = it->second->getHandle();


    it = shaders.find("trackRedShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: trackRedShader"); return false; }
    GLuint trackRedShader = it->second->getHandle();

    it = shaders.find("trackSolveShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: trackSolveShader"); return false; }
    GLuint trackSolveShader = it->second->getHandle();

    it = shaders.find("trackStatusShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: trackStatusShader"); return false; }
    GLuint trackStatusShader = it->second->getHandle();



    it = shaders.find("displayCopyTexShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: displayCopyTexShader"); return false; }
    GLuint displayCopyTexShader = it->second->getHandle();

    it = shaders.find("displayPatchesShader");
    if (it == shaders.end() || !it->second)
        { Logger::LogError("Failed to load: displayPatchesShader"); return false; }
    GLuint displayPatchesShader = it->second->getHandle();




    // make sure shader handles loaded
    if (convert8To32FShader == 0 ||
        gaussShader32FShader == 0 ||
        pyrResizeShader == 0 ||
        preComputeShader == 0 ||
        preComputeRedH1Shader == 0 ||
        preComputeRedH2Shader == 0 ||
        trackIter0Shader == 0 ||
        trackIterAllShader == 0 ||
        trackRedShader == 0 ||
        trackSolveShader == 0 ||
        trackStatusShader == 0 ||
        displayCopyTexShader ==0 ||
        displayPatchesShader == 0)
    {
        return false;
    }

    // set shader handles
    m_convert8UCTo32FShader     = convert8To32FShader;
    m_pyrGauss32FShader         = gaussShader32FShader;
    m_pyrResizeShader           = pyrResizeShader;
    m_preComputeShader          = preComputeShader;
    m_preComputeRedH1Shader     = preComputeRedH1Shader;
    m_preComputeRedH2Shader     = preComputeRedH2Shader;
    m_trackIter0Shader          = trackIter0Shader;
    m_trackIterAllShader        = trackIterAllShader;
    m_trackStatusShader         = trackStatusShader;
    m_trackRedShader            = trackRedShader;
    m_trackSolveShader          = trackSolveShader;
    m_displayCopyTexShader  = displayCopyTexShader;
    m_displayPatchesShader      = displayPatchesShader;

    //copy display texture
    m_uInputTexDisplay = glGetUniformLocation(m_displayCopyTexShader, "uInputTexDisplay");
    m_uPatchSizeDisplay = glGetUniformLocation(m_displayPatchesShader, "uPatchSize");
    m_uNpointsDisplay = glGetUniformLocation(m_displayPatchesShader, "uNPoints");
    m_uDisplayMode = glGetUniformLocation(m_displayPatchesShader, "uDisplayMode");
    m_uMaxMSEDisplay = glGetUniformLocation(m_displayPatchesShader, "uMaxMSE");

    //set shader uniforms (pyramid shader)
    m_uBlurDirPyramid = glGetUniformLocation(m_pyrGauss32FShader, "uDirection");
    m_uScaleFactorPyramid = glGetUniformLocation(m_pyrResizeShader, "uScaleFactor");
    m_uInputTexPyramid = glGetUniformLocation(m_convert8UCTo32FShader, "uInputTexture");
    m_uUndistMapSampler = glGetUniformLocation(m_convert8UCTo32FShader, "uUndistMap");
    m_uUseUndistort     = glGetUniformLocation(m_convert8UCTo32FShader, "uUseUndistort");

    //set shader uniforms (precompute shader)
    m_uEnableGradFilter = glGetUniformLocation(m_preComputeShader, "uEnableGradFilter");
    m_uGradEnergyMin    = glGetUniformLocation(m_preComputeShader, "uGradEnergyMin");
    m_uPosePreCompute = glGetUniformLocation(m_preComputeShader, "uPose");
    m_uKPreCompute = glGetUniformLocation(m_preComputeShader, "uK");
    m_uPatchSizePreCompute = glGetUniformLocation(m_preComputeShader, "uPatchSize");
    m_uLevelPreCompute = glGetUniformLocation(m_preComputeShader, "uLevel");
    m_uNPointsPreCompute    = glGetUniformLocation(m_preComputeShader, "uNPoints");
    m_uRefTexPreCompute = glGetUniformLocation(m_preComputeShader, "uRefTexture");
    m_uInvTexSizePrecompute = glGetUniformLocation(m_preComputeShader, "uInvTexSize");

    m_uNGroupsReduce1PreCompute = glGetUniformLocation(m_preComputeRedH1Shader, "uNPoints");
    m_uReduce2PreCompute = glGetUniformLocation(m_preComputeRedH2Shader, "uNGroups");

    // track split, iteration 0
    m_uKTrackIter0                 = glGetUniformLocation(m_trackIter0Shader, "uK");
    m_uPatchSizeTrackIter0         = glGetUniformLocation(m_trackIter0Shader, "uPatchSize");
    m_uNLevelsTrackIter0           = glGetUniformLocation(m_trackIter0Shader, "uNLevels");
    m_uLevelTrackIter0             = glGetUniformLocation(m_trackIter0Shader, "uLevel");
    m_uNpointsTrackIter0           = glGetUniformLocation(m_trackIter0Shader, "uNPoints");
    m_uSearchRadiusTrackIter0      = glGetUniformLocation(m_trackIter0Shader, "uSearchRadius");
    m_uSearchThresholdTrackIter0   = glGetUniformLocation(m_trackIter0Shader, "uSearchThreshold");
    m_uRejectThresholdTrackIter0   = glGetUniformLocation(m_trackIter0Shader, "uRejectThreshold");
    m_uMaxShiftTrackIter0          = glGetUniformLocation(m_trackIter0Shader, "uMaxShift");
    m_uHumberKTrackIter0           = glGetUniformLocation(m_trackIter0Shader, "uHuberK");
    m_uNewTexTrackIter0            = glGetUniformLocation(m_trackIter0Shader, "uNewTexture");
    //m_uWritePointStatusTrackIter0  = glGetUniformLocation(m_trackIter0Shader, "uWritePointStatus");
    m_uInvTexSizeTrackIter0        = glGetUniformLocation(m_trackIter0Shader, "uInvTexSize");

    // track split, all iterations
    m_uKTrackIterAll                = glGetUniformLocation(m_trackIterAllShader, "uK");
    m_uPatchSizeTrackIterAll        = glGetUniformLocation(m_trackIterAllShader, "uPatchSize");
    m_uNpointsTrackIterAll          = glGetUniformLocation(m_trackIterAllShader, "uNPoints");
    m_uHuberKTrackIterAll          = glGetUniformLocation(m_trackIterAllShader, "uHuberK");
    m_uNewTexTrackIterAll           = glGetUniformLocation(m_trackIterAllShader, "uNewTexture");
    //m_uWritePointStatusTrackIterAll = glGetUniformLocation(m_trackIterAllShader, "uWritePointStatus");
    m_uInvTexSizeTrackIterAll       = glGetUniformLocation(m_trackIterAllShader, "uInvTexSize");


    //set shader uniforms (reduce track shader)
    m_uNGroupsReduce1Track = glGetUniformLocation(m_trackRedShader, "uNPoints");

    //set shader uniforms (solve track shader)
    m_uPatchSizeSolveTrack = glGetUniformLocation(m_trackSolveShader, "uPatchSize");
    m_uIterationSolveTrack = glGetUniformLocation(m_trackSolveShader, "uIteration");
    m_uMinMeasurementsSolveTrack = glGetUniformLocation(m_trackSolveShader, "uMinMeasurements");
    m_uEpsNormSolveTrack = glGetUniformLocation(m_trackSolveShader, "uEpsNorm");
    m_uIsLastIterationSolveTrack = glGetUniformLocation(m_trackSolveShader, "uIsLastIteration");
    m_uMaxDivCountSolveTrack = glGetUniformLocation(m_trackSolveShader, "uMaxDivergenceCount");

    m_uKStatusTrack = glGetUniformLocation(m_trackStatusShader, "uK");
    m_uPatchSizeStatusTrack = glGetUniformLocation(m_trackStatusShader, "uPatchSize");
    m_uNpointsStatusTrack = glGetUniformLocation(m_trackStatusShader, "uNPoints");
    m_uHuberKTStatusTrack = glGetUniformLocation(m_trackStatusShader, "uHuberK");
    m_uNewTexStatusTrack = glGetUniformLocation(m_trackStatusShader, "uNewTexture");
    m_uInvTexSizeStatusTrack = glGetUniformLocation(m_trackStatusShader, "uInvTexSize");
    m_uRejectThresholdStatusTrack = glGetUniformLocation(m_trackStatusShader, "uRejectThreshold");

    //used for debugging (compare image pyramids)
    // Create readback SSBO (size for largest level)
    glGenBuffers(1, &m_readbackSSBO);

    return (glGetError() == GL_NO_ERROR);
}

bool GLideCompute::initializeUndistort(const cv::Mat& K, const cv::Mat& dist)
{
    if (K.empty() || K.rows != 3 || K.cols != 3 || K.type() != CV_32F) return false;
    if (dist.empty() || dist.type() != CV_32F) return false;
    if (m_frameWidth <= 0 || m_frameHeight <= 0) return false;

    cv::Mat map1, map2;
    cv::Mat newK = K.clone();
    cv::Size sz(m_frameWidth, m_frameHeight);

    cv::initUndistortRectifyMap(K, dist, cv::Mat::eye(3,3,CV_32F), newK, sz, CV_32FC1, map1, map2);

    if (map1.empty() || map2.empty()) return false;
    if (map1.type() != CV_32FC1 || map2.type() != CV_32FC1) return false;
    if (map1.rows != m_frameHeight || map1.cols != m_frameWidth) return false;

    m_fx = newK.at<float>(0,0);
    m_fy = newK.at<float>(1,1);
    m_cx = newK.at<float>(0,2);
    m_cy = newK.at<float>(1,2);

    // Pack into RG32F (src_x, src_y)
    cv::Mat mapRG(m_frameHeight, m_frameWidth, CV_32FC2);
    for (int y = 0; y < m_frameHeight; ++y)
    {
        cv::Vec2f* row = mapRG.ptr<cv::Vec2f>(y);
        const float* m1 = map1.ptr<float>(y);
        const float* m2 = map2.ptr<float>(y);
        for (int x = 0; x < m_frameWidth; ++x)
            row[x] = cv::Vec2f(m1[x], m2[x]);
    }

    // Upload to GL as RG32F texture
    glGenTextures(1, &m_undistortMapTexture);
    glBindTexture(GL_TEXTURE_2D, m_undistortMapTexture);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RG32F, m_frameWidth, m_frameHeight);

    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);

    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, m_frameWidth, m_frameHeight, GL_RG, GL_FLOAT, mapRG.ptr<float>());

    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    return (glGetError() == GL_NO_ERROR);
}

bool GLideCompute::initializeImagePyramids()
{
    //initialize level texture dimensions:
    m_levelWidth.resize(m_nLevels);
    m_levelHeight.resize(m_nLevels);
    m_levelWidth[0] = m_frameWidth;
    m_levelHeight[0] = m_frameHeight;
    for (int i = 1; i < m_nLevels; i++)
    {
        m_levelWidth[i] = floor(((float)m_levelWidth[i - 1] / m_scaleFactor) + 0.5);
        m_levelHeight[i] = floor(((float)m_levelHeight[i - 1] / m_scaleFactor) + 0.5);
    }


    //First texture storage comes in as 8UC (red channel)
    glGenTextures(1, &m_sourceTextureR8);
    glBindTexture(GL_TEXTURE_2D, m_sourceTextureR8);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8, m_levelWidth[0], m_levelHeight[0]);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    //initialize and allocate all image pyramid textures storage
    m_pyrTexHandles.resize(m_nLevels);
    glGenTextures(m_nLevels, m_pyrTexHandles.data());


    //because preCompute/track shaders need to perform bilinear-interpolation:
    //sampling/filtering must be set to GL_LINEAR
    for (int L = 0; L < m_nLevels; ++L)
    {
        glBindTexture(GL_TEXTURE_2D, m_pyrTexHandles[L]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, m_levelWidth[L], m_levelHeight[L]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }


    //initialize and allocate temporary and blur textures storage
    m_tempTexHandles.resize(m_nLevels - 1);
    m_blurTexHandles.resize(m_nLevels - 1);
    glGenTextures(m_nLevels - 1, m_tempTexHandles.data());
    glGenTextures(m_nLevels - 1, m_blurTexHandles.data());

    for (int L = 0; L < m_nLevels - 1; ++L)
    {
        glBindTexture(GL_TEXTURE_2D, m_tempTexHandles[L]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, m_levelWidth[L], m_levelHeight[L]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        glBindTexture(GL_TEXTURE_2D, m_blurTexHandles[L]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, m_levelWidth[L], m_levelHeight[L]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }


    glBindTexture(GL_TEXTURE_2D, 0);

    return (glGetError() == GL_NO_ERROR);
}

bool GLideCompute::buildPyramid( cv::Mat& image)
{
    //we want explicitly to have 8bit char
    if (image.type() != CV_8UC1)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU buildPyramid rejected image: expected CV_8UC1, got " + matDebugInfo(image));
#endif
        return false;
    }
    if (!image.isContinuous()) image = image.clone();

    if (image.cols != m_levelWidth[0] || image.rows != m_levelHeight[0])
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU buildPyramid rejected image: expected " +
            std::to_string(m_levelWidth[0]) + "x" + std::to_string(m_levelHeight[0]) +
            ", got " + matDebugInfo(image));
#endif
        return false;
    }

    if (m_sourceTextureR8 == 0)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU buildPyramid rejected image: source R8 texture is not initialized.");
#endif
        return false;
    }
    if ((int)m_pyrTexHandles.size() != m_nLevels)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU buildPyramid rejected image: pyramid texture count mismatch.");
#endif
        return false;
    }
    if ((int)m_tempTexHandles.size() != m_nLevels - 1)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU buildPyramid rejected image: temp texture count mismatch.");
#endif
        return false;
    }
    if ((int)m_blurTexHandles.size() != m_nLevels - 1)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU buildPyramid rejected image: blur texture count mismatch.");
#endif
        return false;
    }
    if (m_useUndistort && m_undistortMapTexture == 0)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU buildPyramid rejected image: undistort enabled but map texture is missing.");
#endif
        return false;
    }

    //Upload first 8 bit uchar texture
    glBindTexture(GL_TEXTURE_2D, m_sourceTextureR8);

    // For first image is 8bit (uchar).
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    glTexSubImage2D(GL_TEXTURE_2D,
                    0,
                    0, 0,
                    m_levelWidth[0], m_levelHeight[0],
                    GL_RED,
                    GL_UNSIGNED_BYTE,
                    image.ptr<uchar>());

    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

#if GLIDE_DEBUG_GL_ERRORS
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) std::cout << "texSubImage err: 0x" << std::hex << err << std::dec << std::endl;
#endif

    glBindTexture(GL_TEXTURE_2D, 0);

    auto ceilDiv = [](int a, int b) -> GLuint { return (GLuint)((a + (b - 1)) / b); };

    // use shader to convert R8 -> R32F into pyramid level 0
    glUseProgram(m_convert8UCTo32FShader);
    glActiveTexture(GL_TEXTURE0); //select texture unit 0
    glBindTexture(GL_TEXTURE_2D, m_sourceTextureR8); //bind the texture to unit 0
    //stores the integer 0 into the sampler uniform, the shader reads from texture unit index 0.
    glUniform1i(m_uInputTexPyramid, 0); //input texture sample from unit 0


    //do undistortion while converting
    glUniform1i(m_uUseUndistort, m_useUndistort);
    if (m_useUndistort)
    {
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, m_undistortMapTexture);
        glUniform1i(m_uUndistMapSampler, 1);
    }


    //binds image pyramid [0] as image to image unit 1 (in shader: binding = 1)
    glBindImageTexture(1, m_pyrTexHandles[0], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);

    //dispatch compute shader (16, 16, 1 workgroups), threads: (16*16, total threads)
    glDispatchCompute(ceilDiv(m_levelWidth[0], 16), ceilDiv(m_levelHeight[0], 16), 1);

#if GLIDE_DEBUG_GL_ERRORS
    err = glGetError();
    if (err != GL_NO_ERROR) std::cout << "convert err: 0x" << std::hex << err << std::dec << std::endl;
#endif

    //Finish and commit all image writes done by previous compute work: wait until image is fully written pyramid [0]
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

    // Build remaining pyramid levels (ALL 32F) from L -1 -> to -> L (level 0 to 1, blur downscale... )
    for (int L = 1; L < m_nLevels; ++L)
    {
        const int srcW = m_levelWidth[L - 1];
        const int srcH = m_levelHeight[L - 1];
        const int dstW = m_levelWidth[L];
        const int dstH = m_levelHeight[L];

        // Gauss blur shader
        // Read from pyramidTexture Handle [L - 1] -> apply blur and write to tempTexture Handle [L-1]
        glUseProgram(m_pyrGauss32FShader);
        glUniform2i(m_uBlurDirPyramid, 0, 1); //set direction to vertical
        glBindImageTexture(0, m_pyrTexHandles[L - 1], 0, GL_FALSE, 0, GL_READ_ONLY,  GL_R32F);
        glBindImageTexture(1, m_tempTexHandles[L - 1], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute(ceilDiv(srcW, 16), ceilDiv(srcH, 16), 1);

#if GLIDE_DEBUG_GL_ERRORS
        err = glGetError();
        if (err != GL_NO_ERROR) std::cout << "L" << L << " gaussV err: 0x" << std::hex << err << std::dec << std::endl;
#endif

        //wait until previouc compute work is done
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

        // Gauss Horizontal blur
        // Read from tempTexture Handle [L - 1] -> apply blur and write to blurTexture Handle [L-1]
        glUseProgram(m_pyrGauss32FShader);
        glUniform2i(m_uBlurDirPyramid, 1, 0); //set direction to horizontal
        glBindImageTexture(0, m_tempTexHandles[L - 1], 0, GL_FALSE, 0, GL_READ_ONLY,  GL_R32F);
        glBindImageTexture(1, m_blurTexHandles[L - 1], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute(ceilDiv(srcW, 16), ceilDiv(srcH, 16), 1);

#if GLIDE_DEBUG_GL_ERRORS
        err = glGetError();
        if (err != GL_NO_ERROR) std::cout << "L" << L << " gaussH err: 0x" << std::hex << err << std::dec << std::endl;
#endif

        //wait until previouc compute work is done
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

        //Resize
        // Read from blurTexture Handle [L - 1] -> apply resize and write to pyramid Texture Handle [L]
        glUseProgram(m_pyrResizeShader);
        glUniform1f(m_uScaleFactorPyramid, m_scaleFactor);
        glBindImageTexture(0, m_blurTexHandles[L - 1], 0, GL_FALSE, 0, GL_READ_ONLY,  GL_R32F);
        glBindImageTexture(1, m_pyrTexHandles[L],      0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
        glDispatchCompute(ceilDiv(dstW, 16), ceilDiv(dstH, 16), 1);

#if GLIDE_DEBUG_GL_ERRORS
        err = glGetError();
        if (err != GL_NO_ERROR) std::cout << "L" << L << " resize err: 0x" << std::hex << err << std::dec << std::endl;
#endif

        //wait until previouc compute work is done
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }

    //keeps pyramid-building safe internally, makes the final pyramid textures safe to sample in your preCompute/track shader
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);

    return true;
}

bool GLideCompute::initializePreCompute()
{
    // This function generates pre-allocates buffers.
    // certain parameters are set based a capped max. n. of points
    // this avoids allocating new buffers every frame.

    //Input buffer: map points allocate space for max. n of points
    glGenBuffers(1, &m_ssboMapPoints);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_ssboMapPoints);
    glBufferData(GL_SHADER_STORAGE_BUFFER,  (GLsizeiptr)(m_maxPoints * sizeof(glm::vec4)), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,0);
    if (glGetError() != GL_NO_ERROR) return false;

    // Patch visualization buffer (kept from AFTER)
    glGenBuffers(1, &m_ssbo_PatchVizBack);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_ssbo_PatchVizBack);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * sizeof(glm::vec4)), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    if (glGetError() != GL_NO_ERROR) return false;

    //Output: One per level for every output of cache (SSBOs).
    m_preComputeCache.resize(m_nLevels);

    for (int L = 0; L < m_nLevels; ++L)
    {
        auto& cacheLevel = m_preComputeCache[L];

        //generate buffers: 1 buffer object, store it in named cache at level L
        glGenBuffers(1, &cacheLevel.ssbo_isValid);
        glGenBuffers(1, &cacheLevel.ssbo_I);
        glGenBuffers(1, &cacheLevel.ssbo_J0);
        glGenBuffers(1, &cacheLevel.ssbo_J1);
        glGenBuffers(1, &cacheLevel.ssbo_H);

        glGenBuffers(1,&cacheLevel.ssbo_HLevel);

        //check if any issues
        if (cacheLevel.ssbo_isValid == 0
            || cacheLevel.ssbo_I == 0
            || cacheLevel.ssbo_J0 == 0
            || cacheLevel.ssbo_J1 == 0
            || cacheLevel.ssbo_H == 0
            || cacheLevel.ssbo_HLevel == 0)
        {
            Logger::LogError("Error at SSBOs generation; initializePreCompute.");
            return false;
        }

        //Buffers allocation used in shader preComputeShader
        //Point valid or not (size of map points)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_isValid);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * sizeof(uint32_t)), nullptr, GL_DYNAMIC_DRAW);

        //Patch intensities (size of map points *  patch area, i.e. number of pixels in patch)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_I);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * (uint32_t)m_patchArea * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);

        //Jacobians each pixel contributes 6 values, wx,wy,wz,tx,ty,tz (camera pose) per patch for every point
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_J0);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * (uint32_t)m_patchArea * sizeof(glm::vec4)), nullptr, GL_DYNAMIC_DRAW);

        //Jacobians each pixel contributes 6 values, wx,wy,wz,tx,ty,tz (camera pose) per patch for every point
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_J1);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * (uint32_t)m_patchArea * sizeof(glm::vec2)), nullptr, GL_DYNAMIC_DRAW);

        //Hessians 6 x 6 (J^T*J), upper triangle from matrix, 21 values) per point
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_H);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * 21u * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);

        //reduction shader buffers
        //final level are 21 values (half-Hessian)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_HLevel);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(21u * sizeof(float)), nullptr, GL_DYNAMIC_DRAW);

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    return (glGetError() == GL_NO_ERROR);
}

bool GLideCompute::preCompute(const std::vector<glm::vec4> &mapPoints, const cv::Mat &pose)
{
#if GLIDE_DEBUG_DIRECT_TRACKING
    Logger::LogWarning("GPU preCompute ENTER mapPoints=" +
        std::to_string(mapPoints.size()) +
        " pose=" + matDebugInfo(pose));
#endif

    if (m_ssboMapPoints == 0)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU preCompute rejected: map point SSBO is not initialized.");
#endif
        return false;
    }
    if (mapPoints.empty() || mapPoints.size() > m_maxPoints)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU preCompute rejected: mapPoints=" +
            std::to_string(mapPoints.size()) + " maxPoints=" + std::to_string(m_maxPoints));
#endif
        return false;
    }
    if (m_nLevels == 0)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU preCompute rejected: no pyramid levels configured.");
#endif
        return false;
    }

    m_nPoints = mapPoints.size();

#if GLIDE_DEBUG_DIRECT_TRACKING
    Logger::LogWarning("GPU preCompute accepted nPoints=" +
        std::to_string(m_nPoints));
#endif

    //load preCompute shader
    glUseProgram(m_preComputeShader);

    //only update map points data (glBufferSubData)
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_ssboMapPoints);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER,
        0,
        m_nPoints * sizeof(glm::vec4),
        mapPoints.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    //connects buffer object to SSBO indexed binding slot
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, m_ssboMapPoints);

    //visualization
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, m_ssbo_PatchVizBack);




    //convert pose from opencv -> glm (glsl)
    glm::mat4 glmPose(1.0f);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            glmPose[j][i] = pose.at<float>(i, j);

    //write to shader uniforms
    //uLevel and intrinsics uniforms are level-dependent, so they are set in loop
    glUniformMatrix4fv(m_uPosePreCompute, 1, GL_FALSE, &glmPose[0][0]);
    glUniform1i(m_uPatchSizePreCompute, m_patchSize);
    glUniform1i(m_uNPointsPreCompute, (GLint)(m_nPoints));
    glUniform1i(m_uRefTexPreCompute,0); //input texture sample from unit 0
    glUniform1i(m_uEnableGradFilter, m_useGradFilter);
    glUniform1f(m_uGradEnergyMin, m_gradEnergyMin);

    //main loop for precompute inverse-compositional
    //course-to-fine here is actually irrelevant
    for (int L = m_nLevels - 1; L >= 0; --L)
    {
        //Inputs:
        //update level uniform
        glUniform1i(m_uLevelPreCompute, L);
        glUniform2f(m_uInvTexSizePrecompute, 1.0f/static_cast<float>(m_levelWidth[L]),1.0f/static_cast<float>(m_levelHeight[L]));

        // update intrinsics (pre-scaled) uniforms
        float fx = m_fx * m_invScaleFactors[L];
        float fy = m_fy * m_invScaleFactors[L];
        float cx = m_cx * m_invScaleFactors[L];
        float cy = m_cy * m_invScaleFactors[L];
        glUniform4f(m_uKPreCompute, fx , fy, cx, cy);

        //bind image pyramid level
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_pyrTexHandles[L]);

        auto& cacheLevel = m_preComputeCache[L];

        //connect buffer object to SSBO indexed binding slot(type of storage, slot number, buffer to access)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, cacheLevel.ssbo_isValid);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, cacheLevel.ssbo_I);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, cacheLevel.ssbo_J0);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, cacheLevel.ssbo_J1);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, cacheLevel.ssbo_H);

        //launch precompute shader
        glDispatchCompute((m_nPoints + m_precomputeWGSize - 1) / m_precomputeWGSize, 1, 1);

        //wait for completion
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

        //clearPreComputeReduction(L);

        //Second-phase: Reduce H:
        //Sum per-point partial
        glUseProgram(m_preComputeRedH1Shader);

        glUniform1ui(m_uNGroupsReduce1PreCompute, (GLuint)m_nPoints);

        //connect buffer object to SSBO indexed binding slot(type of storage, slot number, buffer to access)
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, cacheLevel.ssbo_isValid);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, cacheLevel.ssbo_H);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, cacheLevel.ssbo_HLevel);

        //launch 1st pass reduction shader
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        glUseProgram(0);

        // switch back for next level's precompute
        glUseProgram(m_preComputeShader);

    }


    glUseProgram(0);
    glBindTexture(GL_TEXTURE_2D, 0);


    if (!writeDisplayTextureAndPatches(0))
        return false;

#if GLIDE_DEBUG_GL_ERRORS
    if (glGetError() != GL_NO_ERROR) return false;
    glFinish();
#endif

    return true;
}

bool GLideCompute::initializeTrack()
{

    m_trackCache_ssbo.resize(m_nLevels);

    glGenBuffers(1, &m_ssbo_PoseTrack);
    if (m_ssbo_PoseTrack == 0)
    {
        Logger::LogError("Error at SSBOs generation; initializeTrack.");
        return false;
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_ssbo_PoseTrack);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(sizeof(TrackPoseStateBlock)), nullptr, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

    //Output: One per level for every output of cache (SSBOs).
    const GLuint maxGroups = (m_maxPoints + m_trackWGSize - 1) / m_trackWGSize;

    //Allocate buffers, 1 per level
    for (size_t i = 0; i < m_nLevels; ++i)
    {
        auto& cacheLevel = m_trackCache_ssbo[i];

        //generate buffers: 1 buffer object, store it in named cache at level L
        glGenBuffers(1, &cacheLevel.ssbo_Partial);
        glGenBuffers(1,&cacheLevel.ssbo_PointStatus);
        glGenBuffers(1,&cacheLevel.ssbo_Align);
        glGenBuffers(1,&cacheLevel.ssbo_State);

        glGenBuffers(1,&cacheLevel.ssbo_PartialLevel);
        //glGenBuffers(1,&cacheLevel.ssbo_PointStatusLevel);

        //check if any issues
        if (cacheLevel.ssbo_Partial == 0
            || cacheLevel.ssbo_PointStatus == 0
            || cacheLevel.ssbo_Align == 0
            || cacheLevel.ssbo_State == 0

            || cacheLevel.ssbo_PartialLevel == 0)
        {
            Logger::LogError("Error at SSBOs generation; initializeTrack.");
            return false;
        }

        //Buffers allocation used in shader trackShader
        //b output, 2 * vec4 elements partial[0] b0,b1,b2,b3, partial[1]b4,b5, chi2, valid)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_Partial);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * 2 * sizeof(glm::vec4)), nullptr, GL_DYNAMIC_DRAW);
        //(u,v, valid Chi2 per point)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_PointStatus);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * (sizeof(glm::vec4))), nullptr, GL_DYNAMIC_DRAW);

        //Align, vec4 (keeps du,dv, valid, mseFull) for each point
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_Align);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(m_maxPoints * sizeof(glm::vec4)), nullptr, GL_DYNAMIC_DRAW);

        //State block several state variables used during iterations/levels
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_State);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(sizeof(TrackStateBlock)), nullptr, GL_DYNAMIC_DRAW);


        //buffer allocation used in reduction shader
        //b output, 2 * vec4 4 elements: 1) (b0,b1,b2,b3), 2) (b4,b5,valid,chi2)
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_PartialLevel);
        glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(2*sizeof(glm::vec4)), nullptr, GL_DYNAMIC_DRAW);

    }

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    return (glGetError() == GL_NO_ERROR);
}

bool GLideCompute::track(uint32_t frameID, cv::Mat& pose, float &outChi2, int &outN)
{
    if (pose.empty() || pose.type() != CV_32FC1 || m_nLevels <= 0 || m_nPoints == 0 || m_nPoints > m_maxPoints)
    {
// #if GLIDE_DEBUG_DIRECT_TRACKING
//         Logger::LogWarning("GPU track rejected frame=" + std::to_string(frameID) +
//             " pose=" + matDebugInfo(pose) +
//             " nLevels=" + std::to_string(m_nLevels) +
//             " nPoints=" + std::to_string(m_nPoints) +
//             " maxPoints=" + std::to_string(m_maxPoints));
// #endif
        {
            std::lock_guard<std::mutex> lock(m_gpuTrackResult.mutex);
            m_gpuTrackResult.frameID = frameID;
            m_gpuTrackResult.pose = cv::Mat();
            m_gpuTrackResult.chi2 = 0.0f;
            m_gpuTrackResult.N = 0;
            m_gpuTrackResult.success = false;
            m_gpuTrackResult.ready = true;
        }
        m_gpuTrackResult.resultReady.notify_one();

        return false;
    }

    auto publishFail = [&]()
    {
        {
            std::lock_guard<std::mutex> lock(m_gpuTrackResult.mutex);
            m_gpuTrackResult.frameID = frameID;
            m_gpuTrackResult.pose = cv::Mat();
            m_gpuTrackResult.chi2 = 0.0f;
            m_gpuTrackResult.N = 0;
            m_gpuTrackResult.success = false;
            m_gpuTrackResult.ready = true;
        }

        m_gpuTrackResult.resultReady.notify_one();
    };


    //initialize Pose state
    cv::Mat Tcw = pose.clone();

    //copy pose to buffer
    float m[16];
    for (size_t r = 0; r < 4;++r)
        for (size_t c = 0; c < 4; ++c)
            m[c*4 + r] = Tcw.at<float>(r, c);

    m_trackPoseStateData.pose = glm::make_mat4(m);
    m_trackPoseStateData.state = 1u;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_ssbo_PoseTrack);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(m_trackPoseStateData), &m_trackPoseStateData);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, TRACK_INOUT_POSE, m_ssbo_PoseTrack);


    //Track state cache needs to be cleared at each call of track (all levels)
    for (int L = m_nLevels-1; L >= 0; --L)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_trackCache_ssbo[L].ssbo_State);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(TrackStateBlock), &m_trackStateData);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    }

    //using split shaders
    glUseProgram(m_trackIter0Shader);
    //uniforms independent of iteration/Level
    glUniform1i(m_uPatchSizeTrackIter0, m_patchSize);
    glUniform1i(m_uNLevelsTrackIter0, m_nLevels);
    glUniform1i(m_uNpointsTrackIter0, (GLint)m_nPoints);
    glUniform1i(m_uSearchRadiusTrackIter0, m_searchRadius);

    glUniform1fv(m_uSearchThresholdTrackIter0, m_nLevels, &m_searchThreshold[0]);
    glUniform1fv(m_uRejectThresholdTrackIter0, m_nLevels, &m_rejectThreshold[0]);
    glUniform1fv(m_uMaxShiftTrackIter0, m_nLevels, &m_maxShift[0]);

    glUniform1f(m_uHumberKTrackIter0, m_huberK);
    //glUniform1ui(m_uWritePointStatusTrackIter0, 0);
    glUseProgram(0);

    //using split shaders
    glUseProgram(m_trackIterAllShader);
    glUniform1i(m_uPatchSizeTrackIterAll, m_patchSize);
    glUniform1i(m_uNpointsTrackIterAll, (GLint)m_nPoints);
    glUniform1f(m_uHuberKTrackIterAll, m_huberK);
    //glUniform1ui(m_uWritePointStatusTrackIterAll, 0);
    glUseProgram(0);


    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_IN_MAPPOINTS,m_ssboMapPoints);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_INOUT_POSE,m_ssbo_PoseTrack);


    //Main loop, course to fine levels
    //
    uint32_t maxIterations;
    for (int L = m_nLevels-1; L >= 0; --L)
    {
        maxIterations = m_maxIterationsPerLevel[L];
        if (maxIterations == 0)
            continue;
        const uint32_t lastIteration = maxIterations - 1;

        //per level settings:
        float fx = m_fx * m_invScaleFactors[L];
        float fy = m_fy * m_invScaleFactors[L];
        float cx = m_cx * m_invScaleFactors[L];
        float cy = m_cy * m_invScaleFactors[L];

        //************************************ TRACK SHADER ************************************
        //bind current image pyramid as sampler
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,m_pyrTexHandles[L]);

        //bind uniforms track Iteration0 and IterationALL
        glUseProgram(m_trackIter0Shader);
        glUniform1i(m_uLevelTrackIter0, L);
        //glUniform1ui(m_uWritePointStatusTrackIter0,(L == 0 && iteration == lastIteration) ? 1u : 0u);
        glUniform2f(m_uInvTexSizeTrackIter0, 1.0f/static_cast<float>(m_levelWidth[L]),1.0f/static_cast<float>(m_levelHeight[L]));
        glUniform4f(m_uKTrackIter0, fx , fy, cx, cy);
        glUniform1i(m_uNewTexTrackIter0,0);

        glUseProgram(m_trackIterAllShader);
        glUniform2f(m_uInvTexSizeTrackIterAll, 1.0f/static_cast<float>(m_levelWidth[L]),1.0f/static_cast<float>(m_levelHeight[L]));
        glUniform4f(m_uKTrackIterAll, fx , fy, cx, cy);
        glUniform1i(m_uNewTexTrackIterAll,0);

        //************************************ REDUCE SHADER ************************************
        glUseProgram(m_trackRedShader);
        glUniform1ui(m_uNGroupsReduce1Track, (GLuint)m_nPoints);

        //************************************ SOLVE SHADER ************************************
        glUseProgram(m_trackSolveShader);
        glUniform1i(m_uPatchSizeSolveTrack, (GLint)m_patchSize);
        glUniform1i(m_uMinMeasurementsSolveTrack, (GLint)m_minMeasurements);
        glUniform1f(m_uEpsNormSolveTrack, m_epsNorm);
        glUniform1ui(m_uMaxDivCountSolveTrack, m_maxDivergenceCount);

        for (uint32_t iteration = 0; iteration < maxIterations; ++iteration)
        {
            //************************************ TRACK SHADER ************************************

            if (iteration == 0)
            {
                glUseProgram(m_trackIter0Shader);
            }
            else
            {
                glUseProgram(m_trackIterAllShader);
            }

            // update intrinsics (pre-scaled) uniforms
            //BIND SSBOs for trackShader:
            //READ-ONLY
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_IN_VALID,m_preComputeCache[L].ssbo_isValid);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_IN_I,m_preComputeCache[L].ssbo_I);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_IN_J0,m_preComputeCache[L].ssbo_J0);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_IN_J1,m_preComputeCache[L].ssbo_J1);

            //WRITE
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_OUT_PARTIAL,m_trackCache_ssbo[L].ssbo_Partial);
            //glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_OUT_POINT_STATUS,m_trackCache_ssbo[L].ssbo_PointStatus);

            //READ/WRITE
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,TRACK_INOUT_ALIGN,m_trackCache_ssbo[L].ssbo_Align);

            //Dispatch
            glDispatchCompute((GLuint)((m_nPoints + 63u) / 64u), 1, 1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            //************************************ REDUCTION SHADER ************************************
            glUseProgram(m_trackRedShader);

            //BIND SSBOs for reduce1TrackShader:
            //READ-ONLY
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, REDUCE_IN_PARTIAL,      m_trackCache_ssbo[L].ssbo_Partial);

            //READ-WRITE
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, REDUCE_OUT_PARTIAL,      m_trackCache_ssbo[L].ssbo_PartialLevel);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,REDUCE_IN_POSE,m_ssbo_PoseTrack);

            glDispatchCompute(1,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

            //************************************ SOLVE SHADER ************************************
            glUseProgram(m_trackSolveShader);
            glUniform1i(m_uIterationSolveTrack, iteration);
            glUniform1i(m_uIsLastIterationSolveTrack, (iteration == lastIteration) ? 1 : 0);

            //READ
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,SOLVE_IN_BLEVEL,m_trackCache_ssbo[L].ssbo_PartialLevel);
            //glBindBufferBase(GL_SHADER_STORAGE_BUFFER,SOLVE_IN_POINT_STATUS_LEVEL,m_trackCache[L].ssbo_PointStatusLevel);

            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,SOLVE_IN_HLEVEL,m_preComputeCache[L].ssbo_HLevel);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,SOLVE_INOUT_STATE,m_trackCache_ssbo[L].ssbo_State);

            //exception, always write to level 0
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,SOLVE_INOUT_ACCEPTED,m_trackCache_ssbo[0].ssbo_State);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER,SOLVE_INOUT_POSE,m_ssbo_PoseTrack);

            glDispatchCompute(1,1,1);
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);

        }
    }

    //Update Point status to latest pose, must happen after all loops
    if (m_render)
    {
        const int L = 0;

        float fx = m_fx * m_invScaleFactors[L];
        float fy = m_fy * m_invScaleFactors[L];
        float cx = m_cx * m_invScaleFactors[L];
        float cy = m_cy * m_invScaleFactors[L];

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_pyrTexHandles[L]);

        glUseProgram(m_trackStatusShader);
        glUniform1i(m_uPatchSizeStatusTrack, m_patchSize);
        glUniform1i(m_uNpointsStatusTrack, (GLint)m_nPoints);
        glUniform1f(m_uHuberKTStatusTrack, m_huberK);
        glUniform1f(m_uRejectThresholdStatusTrack, m_rejectThreshold[0]);
        glUniform2f(m_uInvTexSizeStatusTrack,1.0f / static_cast<float>(m_levelWidth[L]),1.0f / static_cast<float>(m_levelHeight[L]));
        glUniform4f(m_uKStatusTrack, fx, fy, cx, cy);
        glUniform1i(m_uNewTexStatusTrack, 0);

        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, STATUS_IN_MAPPOINTS,    m_ssboMapPoints);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, STATUS_IN_VALID,        m_preComputeCache[L].ssbo_isValid);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, STATUS_IN_I,            m_preComputeCache[L].ssbo_I);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, STATUS_OUT_POINT_STATUS, m_trackCache_ssbo[L].ssbo_PointStatus);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, STATUS_IN_POSE,         m_ssbo_PoseTrack);

        glDispatchCompute((GLuint)((m_nPoints + 63u) / 64u), 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }



    glUseProgram(0);

    float poseResult[16];
    if (!readSSBO(m_ssbo_PoseTrack, &poseResult, sizeof(poseResult)))
    {
        Logger::LogError("Could not read pose. Aborting.");
        publishFail();
        return false;
    }

    TrackStateBlock trackStateResult;
    if (!readSSBO(m_trackCache_ssbo[0].ssbo_State, &trackStateResult, sizeof(trackStateResult)))
    {
        Logger::LogError("Could not read track results. Aborting.");
        publishFail();
        return false;
    }

    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            Tcw.at<float>(r,c) = poseResult[c*4 + r];



    outChi2 = 0.0f;
    outN = 0;

    bool anyLevelOk = false;
    bool anyAccepted = false;


    pose = Tcw.clone();
    outChi2 = trackStateResult.bestChi;
    outN = int(trackStateResult.bestValidPts) * m_patchArea;
    anyLevelOk = (trackStateResult.failed == 0u) && (trackStateResult.hadValid != 0u);
    anyAccepted = (trackStateResult.anyAccepted != 0u);
    bool ok = (trackStateResult.failed == 0u) && anyAccepted && (trackStateResult.bestChi <= 0.0045f);


    if (!ok)
    {
        const bool goodChi = (trackStateResult.bestChi <= 0.0045f);
        const bool okButNoAccept = (trackStateResult.failed == 0u) &&
                                   (trackStateResult.hadValid != 0u) &&
                                   goodChi &&
                                   (trackStateResult.anyAccepted == 0u);

#if GLIDE_DEBUG_DIRECT_TRACKING
        static int gpuGateLogCount = 0;
        const bool logThisGate = (gpuGateLogCount < 30 || gpuGateLogCount % 100 == 0);
        if (okButNoAccept)
        {
            if (logThisGate)
            {
                Logger::LogWarning(
                    "GPU track gate frame=" + std::to_string(frameID) +
                    " reason=NO_ACCEPT_BUT_GOOD_CHI" +
                    " bestChi=" + std::to_string(trackStateResult.bestChi) +
                    " thr=0.0045" +
                    " epsNorm=" + std::to_string(m_epsNorm) +
                    " maxIters=" + std::to_string(m_maxIterations) +
                    " bestValidPts=" + std::to_string((int)trackStateResult.bestValidPts) +
                    " hadValid=" + std::to_string((int)trackStateResult.hadValid) +
                    " anyAccepted=" + std::to_string((int)trackStateResult.anyAccepted));
            }
        }
        else
        {
            if (logThisGate)
            {
                Logger::LogWarning(
                    "GPU track gate frame=" + std::to_string(frameID) +
                    " reason=GATE" +
                    " failed=" + std::to_string((int)trackStateResult.failed) +
                    " hadValid=" + std::to_string((int)trackStateResult.hadValid) +
                    " anyAccepted=" + std::to_string((int)trackStateResult.anyAccepted) +
                    " bestChi=" + std::to_string(trackStateResult.bestChi) +
                    " bestValidPts=" + std::to_string((int)trackStateResult.bestValidPts));
            }
        }
        gpuGateLogCount++;
#endif
    }


    {
        std::lock_guard<std::mutex> lock(m_gpuTrackResult.mutex);
        m_gpuTrackResult.frameID = frameID;
        m_gpuTrackResult.pose = Tcw.clone();
        m_gpuTrackResult.chi2 = outChi2;
        m_gpuTrackResult.N = outN;
        m_gpuTrackResult.success = anyLevelOk;
        m_gpuTrackResult.ready = true;
    }
    m_gpuTrackResult.resultReady.notify_one();



     if (!writeDisplayTextureAndPatches(1))
         return false;


    return ok;

}

bool GLideCompute::writeDisplayTexture()
{
    if (m_render2D)
    {
        if (!copyDisplayTexture())
            return false;
        if (!signalDisplayBackReady())
            return false;
    }
    return true;
}

bool GLideCompute::writeDisplayTextureAndPatches(uint32_t mode)
{
    if (m_render2D)
    {
        if (!copyDisplayTexture())
            return false;
        //dispatch compute shader
        if (!dispatchDisplayTexture(mode))
            return false;
        if (!signalDisplayBackReady())
            return false;
    }
    return true;
}

bool GLideCompute::signalDisplayBackReady()
{
    //Display buffers
    //Add fence, signal SSBO ready for rendering
    if (m_displayFence)
    {
        glDeleteSync(m_displayFence);
        m_displayFence = 0;
    }

    //create new fence object at this point in GL command stream:
    //it is signaled when all GPU commands submitted before are finished
    //basically check if precompute is done
    m_displayFence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    m_backReady = false;

    // false if fence creation fails
    if (m_displayFence == 0)
        return false;

    return true;
}

bool GLideCompute::dispatchDisplayTexture(uint32_t mode)
{
    auto ceilDiv = [](int a, int b) -> GLuint
    {
        return (GLuint)((a + (b - 1)) / b);
    };

    glUseProgram(m_displayPatchesShader);

    glUniform1i(m_uPatchSizeDisplay, m_patchSize);
    glUniform1i(m_uNpointsDisplay, (GLint)m_nPoints);
    glUniform1ui(m_uDisplayMode, mode);
    glUniform1f(m_uMaxMSEDisplay,m_maxDisplayMSE);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, m_ssbo_PatchVizBack);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, m_trackCache_ssbo[0].ssbo_PointStatus);

    glBindImageTexture(1, m_displayTextureBack, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);

    glDispatchCompute(ceilDiv((int)m_nPoints, 64), 1, 1);

    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    glUseProgram(0);

    return (glGetError() == GL_NO_ERROR);
}

bool GLideCompute::copyDisplayTexture()
{
    if (m_displayCopyTexShader == 0) return false;
    if (m_uInputTexDisplay < 0) return false;
    if (m_pyrTexHandles.empty()) return false;
    if (m_displayTextureBack == 0) return false;

    auto ceilDiv = [](int a, int b) -> GLuint
    {
        return (GLuint)((a + (b - 1)) / b);
    };

    glUseProgram(m_displayCopyTexShader);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_pyrTexHandles[0]);
    glUniform1i(m_uInputTexDisplay, 0);

    glBindImageTexture(1, m_displayTextureBack, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);

    glDispatchCompute(ceilDiv(m_levelWidth[0], 16), ceilDiv(m_levelHeight[0], 16), 1);

    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);

    glBindTexture(GL_TEXTURE_2D, 0);
    glUseProgram(0);

    return (glGetError() == GL_NO_ERROR);
}



bool GLideCompute::isDisplayBackReady()
{
    if (!m_displayFence) return false;

    //is m_displayFence signaled? timemout=0->dont wait, check and leave
    GLenum result = glClientWaitSync(m_displayFence, 0, 0);

    //finished before this call, finished by the time of this check
    //back buffer is ready for use
    if (result == GL_ALREADY_SIGNALED || result == GL_CONDITION_SATISFIED)
    {
        glDeleteSync(m_displayFence);
        m_displayFence = 0;
        m_backReady = true;
        return true;
    }

    return false;
}

void GLideCompute::swapDisplayBuffers()
{
    std::swap(m_displayTextureFront, m_displayTextureBack);
    //std::swap(m_ssbo_PatchVizFront, m_ssbo_PatchVizBack);
    m_backReady = false;
    if (!m_renderReady) m_renderReady = true;
}

bool GLideCompute::readSSBO(GLuint ssbo, void* destination,size_t numBytes)
{
    //read ssbo
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    void* ptr = glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,(GLsizeiptr)numBytes,GL_MAP_READ_BIT);
    if (!ptr)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        return false;
    }
    std::memcpy(destination, ptr, numBytes);

    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);

#if GLIDE_DEBUG_GL_ERRORS
    if (glGetError() != GL_NO_ERROR) return false;
#endif
    return true;
}

bool GLideCompute::rebuildH(Eigen::Matrix<float, 6, 6> &H, const float* hTemp)
{
    if (!hTemp) return false;
    auto matrixTriangleIndex = [] (int a, int b)->int{int base = (a*6)-((a*(a-1))/2); return base + (b-a);};

    H = Eigen::Matrix<float,6,6>::Zero();
    for (size_t a = 0; a < 6; ++a)
    {
        for (size_t b = a; b < 6; ++b)
        {
            float value = hTemp[matrixTriangleIndex(a,b)];
            H(a,b) = value;
            H(b,a) = value;
        }
    }

    return (!H.isZero());
}

cv::Matx44f GLideCompute::se3exp(const cv::Matx<float, 6, 1> &xi)
{
    cv::Vec3f w(xi(0), xi(1), xi(2));   // omega
    cv::Vec3f v(xi(3), xi(4), xi(5));   // v (translation twist)

    float th = cv::norm(w);
    cv::Matx33f I = cv::Matx33f::eye();
    cv::Matx33f W(   0,   -w[2],  w[1],
                   w[2],     0,  -w[0],
                  -w[1],  w[0],     0 );
    cv::Matx33f W2 = W * W;

    cv::Matx33f R = I, V = I;

    if (th > 1e-8f)
    {
        float s_over_th   = std::sin(th) / th;
        float one_mc_over = (1.f - std::cos(th)) / (th*th);
        float th_ms_over  = (th - std::sin(th)) / (th*th*th);

        R = I + s_over_th * W + one_mc_over * W2;
        V = I + one_mc_over * W + th_ms_over * W2;
    }
    else
    {
        // series: R ≈ I + W,  V ≈ I + 0.5 W + (1/6) W^2
        R = I + W;
        V = I + 0.5f * W + (1.f/6.f) * W2;
    }

    cv::Vec3f t = V * v;

    cv::Matx44f T = cv::Matx44f::eye();
    for (int i=0;i<3;i++)
        for (int j=0;j<3;j++)
            T(i,j) = R(i,j);
    T(0,3) = t[0]; T(1,3) = t[1]; T(2,3) = t[2];
    return T;
}

bool GLideCompute::shutDown()
{
   Logger::LogInfoI("GPUCompute: Shutting down.");

    glFinish();

    //cleanup map points buffer
    if (m_ssboMapPoints)
    {
        glDeleteBuffers(1, &m_ssboMapPoints);
        m_ssboMapPoints = 0;
    }

    //cleanup preCompute cache buffers
    for (size_t L = 0; L < m_preComputeCache.size(); ++L)
    {
        PreComputeCache& c = m_preComputeCache[L];

        if (c.ssbo_isValid) { glDeleteBuffers(1, &c.ssbo_isValid); c.ssbo_isValid = 0; }
        if (c.ssbo_I)       { glDeleteBuffers(1, &c.ssbo_I);       c.ssbo_I       = 0; }
        if (c.ssbo_J0)       { glDeleteBuffers(1, &c.ssbo_J0);       c.ssbo_J0       = 0; }
        if (c.ssbo_J1)       { glDeleteBuffers(1, &c.ssbo_J1);       c.ssbo_J1       = 0; }
        if (c.ssbo_H)       { glDeleteBuffers(1, &c.ssbo_H);       c.ssbo_H       = 0; }
        if (c.ssbo_HLevel)  { glDeleteBuffers(1, &c.ssbo_HLevel);  c.ssbo_HLevel  = 0; }
    }
    m_preComputeCache.clear();

    //cleanup track cache buffers
    for (size_t L = 0; L < m_trackCache_ssbo.size(); ++L)
    {
        TrackCache& c = m_trackCache_ssbo[L];

        if (c.ssbo_Partial)          { glDeleteBuffers(1, &c.ssbo_Partial);                 c.ssbo_Partial = 0; }
        if (c.ssbo_PointStatus)        { glDeleteBuffers(1, &c.ssbo_PointStatus);   c.ssbo_PointStatus = 0; }
        if (c.ssbo_Align)       { glDeleteBuffers(1, &c.ssbo_Align);            c.ssbo_Align = 0; }
        if (c.ssbo_State)       { glDeleteBuffers(1, &c.ssbo_State);            c.ssbo_State = 0; }

        if (c.ssbo_PartialLevel)     { glDeleteBuffers(1, &c.ssbo_PartialLevel);     c.ssbo_PartialLevel = 0; }
        //if (c.ssbo_PointStatusLevel){ glDeleteBuffers(1, &c.ssbo_PointStatusLevel);c.ssbo_PointStatusLevel = 0; }
    }
    m_trackCache_ssbo.clear();


    //cleanup textures
    if (!m_pyrTexHandles.empty())
    {
        glDeleteTextures((GLsizei)m_pyrTexHandles.size(), m_pyrTexHandles.data());
        m_pyrTexHandles.clear();
    }
    if (!m_tempTexHandles.empty())
    {
        glDeleteTextures((GLsizei)m_tempTexHandles.size(), m_tempTexHandles.data());
        m_tempTexHandles.clear();
    }
    // if (!m_blurTexHandles.empty())
    // {
    //     glDeleteTextures((GLsizei)m_blurTexHandles.size(), m_blurTexHandles.data());
    //     m_blurTexHandles.clear();
    // }

    if (m_sourceTextureR8)
    {
        glDeleteTextures(1, &m_sourceTextureR8);
        m_sourceTextureR8 = 0;
    }

    if (m_readbackSSBO)
    {
        glDeleteBuffers(1, &m_readbackSSBO);
        m_readbackSSBO = 0;
    }

    return (glGetError() == GL_NO_ERROR);
}

void GLideCompute::performReset()
{
    // CPU-side state
    m_nPoints = 0;
    m_gpuBusy = false;

    // reset stored result
    {
        std::lock_guard<std::mutex> lock(m_gpuTrackResult.mutex);
        m_gpuTrackResult.frameID  = 0;
        m_gpuTrackResult.pose.release();
        m_gpuTrackResult.chi2     = 0.0f;
        m_gpuTrackResult.N        = 0;
        m_gpuTrackResult.success  = false;
        m_gpuTrackResult.ready    = false;
    }

    // reset default track state (so next track starts clean)
    m_trackStateData = TrackStateBlock{};
    m_trackStateData.bestPose = glm::mat4(1.0f);
    m_trackStateData.bestChi  = std::numeric_limits<float>::max();

    // OPTIONAL : clear GPU state buffers here.
    // Only safe if called on GL thread (it is, via performSoftReset()).
    for (int L = 0; L < (int)m_trackCache_ssbo.size(); ++L)
    {
        if (m_trackCache_ssbo[L].ssbo_State)
        {
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_trackCache_ssbo[L].ssbo_State);
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(TrackStateBlock), &m_trackStateData);
        }
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

void GLideCompute::clearTrackReduction(const int Level)
{
    glm::vec4 z4(0,0,0,0);
    float zf = 0.0f;
    uint32_t zu = 0u;

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_trackCache_ssbo[Level].ssbo_PartialLevel);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(glm::vec4), &z4);

    //glBindBuffer(GL_SHADER_STORAGE_BUFFER, m_trackCache[Level].ssbo_PointStatusLevel);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(float), &zf);

    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

void GLideCompute::clearPreComputeReduction(const int Level)
{
    auto& cacheLevel = m_preComputeCache[Level];
    float zero21[21] = {0};
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, cacheLevel.ssbo_HLevel);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(zero21), zero21);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
}

bool GLideCompute::getTrackResult(uint32_t frameID, cv::Mat& pose, float& chi2, int& N)
{
    std::unique_lock<std::mutex> lock(m_gpuTrackResult.mutex);

    bool ready = m_gpuTrackResult.resultReady.wait_for(lock,
            std::chrono::milliseconds(10), [&]()
            { return m_gpuTrackResult.ready && (m_gpuTrackResult.frameID == frameID); });

    if(!ready)
    {
#if GLIDE_DEBUG_DIRECT_TRACKING
        static int timeoutLogCount = 0;
        if (timeoutLogCount < 20 || timeoutLogCount % 100 == 0)
        {
            Logger::LogWarning("GPU getTrackResult timeout: requested frame=" + std::to_string(frameID) +
                " ready=" + std::to_string(m_gpuTrackResult.ready) +
                " storedFrame=" + std::to_string(m_gpuTrackResult.frameID));
        }
        timeoutLogCount++;
#endif
        pose.release();
        chi2 = 0.0f;
        N = 0;
        return false;
    }

    pose = m_gpuTrackResult.pose.clone();
    chi2 = m_gpuTrackResult.chi2;
    N = m_gpuTrackResult.N;
    bool success = m_gpuTrackResult.success;
    m_gpuTrackResult.ready = false;

    return success;
}

//SYNCHRONOUS
// bool GLideCompute::getTrackResult(uint32_t frameID, cv::Mat& pose, float& chi2, int& N)
// {
//     std::unique_lock<std::mutex> lock(m_gpuTrackResult.mutex);
//
//     m_gpuTrackResult.resultReady.wait(lock, [&]()
//     {
//         return m_gpuTrackResult.ready && (m_gpuTrackResult.frameID == frameID);
//     });
//
//     pose = m_gpuTrackResult.pose.clone();
//     chi2 = m_gpuTrackResult.chi2;
//     N = m_gpuTrackResult.N;
//     bool success = m_gpuTrackResult.success;
//     m_gpuTrackResult.ready = false;
//
//     return success;
// }

bool GLideEngine::getTrackResult(uint32_t frameID, cv::Mat& pose, float& chi2, int& N)
{
    if (!m_gpuCompute) return false;
    return m_gpuCompute->getTrackResult(frameID, pose, chi2, N);
}

void GLideEngine::requestReset()
{
    m_resetRequested.store(true);
    m_newFrameReady.notify_all();
}

void GLideEngine::performReset()
{
    {
    // must run on the GL thread (same thread that calls updateDirectTracking)
    std::lock_guard<std::mutex> lock(m_directTrackingMutex);

        // 1) Cancel pending work in the submission queue
        m_directTrackDataAvailable = false;
        m_runPrecompute = false;
        m_slamMapPoints.clear();
        m_sourceImage.release();
        m_initialPose.release();
        m_sourceFrameID = 0;

        // 2) Make GPU state consistent (finish/clear fence if one exists)
        if (m_trackFence)
        {
            // wait until it’s safe to delete
            glClientWaitSync(m_trackFence, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000ULL); // 1s
            glDeleteSync(m_trackFence);
            m_trackFence = 0;
        }

        // 3) Reset compute-side “busy” + stored result + require new precompute
        if (m_gpuCompute)
            m_gpuCompute->performReset();   // implemented below
    }
    m_newFrameReady.notify_all();

}

bool GLideEngine::initialize()
{

    m_render = m_GPUEngineSettings->GlideEngineParams.render;
    m_render2D = m_GPUEngineSettings->GlideEngineParams.render2D && m_render;
    m_maxTweenFrames = m_GPUEngineSettings->GlideEngineParams.maxCamFramesRender;

    m_mainWindowWidth = m_GPUEngineSettings->GlideEngineParams.mainWindowWidth;
    m_mainWindowHeight = m_GPUEngineSettings->GlideEngineParams.mainWindowHeight;
    m_sideWindowWidth = m_GPUEngineSettings->GlideEngineParams.sideWindowWidth;
    m_sideWindowheight = m_GPUEngineSettings->GlideEngineParams.sideWindowHeight;

    //we noticed that the size of created window(s), despite not rendering, affects performance, tune down completely
    if (!m_render)
    {
        m_mainWindowWidth = 16;
        m_mainWindowHeight = 12;
        m_sideWindowWidth = 8;
        m_sideWindowheight = 6;
    }

    m_windowFramesTitle = m_GPUEngineSettings->GlideEngineParams.windowFramesTitle;
    m_windowMapTitle = m_GPUEngineSettings->GlideEngineParams.windowMapTitle;

    //fire frames
    m_renderFireFrames = m_GPUEngineSettings->GlideEngineParams.renderFireFrames;

    //color
    m_bgColor = m_GPUEngineSettings->GlideEngineParams.bgColor;
    m_currentKeyFrameColor = m_GPUEngineSettings->GlideEngineParams.currentKeyFrameColor;
    m_AllKeyFrameColor = m_GPUEngineSettings->GlideEngineParams.allKeyFrameColor;
    m_tweenFrameDirectColor = m_GPUEngineSettings->GlideEngineParams.tweenFrameDirectColor;
    m_tweenFrameColor = m_GPUEngineSettings->GlideEngineParams.tweenFrameColor;
    m_mapPointsColor = m_GPUEngineSettings->GlideEngineParams.mapPointsColor;
    m_mapPointsRefColor = m_GPUEngineSettings->GlideEngineParams.mapPointsRefColor;
    m_featureLinesColor = m_GPUEngineSettings->GlideEngineParams.featureLinesColor;

    //grid
    m_gridMainColor = m_GPUEngineSettings->GlideEngineParams.gridMainColor;
    m_gridSecColor = m_GPUEngineSettings->GlideEngineParams.gridSecColor;
    m_gridHeight = m_GPUEngineSettings->GlideEngineParams.gridHeight;
    m_gridMainSize = m_GPUEngineSettings->GlideEngineParams.gridMainSize;
    m_gridSecSize = m_GPUEngineSettings->GlideEngineParams.gridSecSize;
    m_renderGrid = m_GPUEngineSettings->GlideEngineParams.renderGrid && m_render;

    m_scaleFactor = m_GPUEngineSettings->GlideEngineParams.scaleFactor;
    m_featuresMaxDepth = m_GPUEngineSettings->GlideEngineParams.featuresMaxDepth;

    m_featuresMaxDepth *= m_scaleFactor;
    m_logTiming = m_GPUEngineSettings->GlideEngineParams.logGPUTiming;

    m_isInitialized = true;

    if (!initializeWindows())
        m_isInitialized = false;

    if (m_isInitialized)
    {
        Logger::LogInfoI("GPUEngine: initialized.");
    }

    initTimerQueryExtension();
    //for timing, pre-allocate
    m_gpuJobSamples.reserve(50000);

    std::string text = " Track state: Cam FPS: Track FPS Render FPS: ";
    m_textRenderer = new TextRenderer(m_mainWindowWidth,m_mainWindowHeight, text);
    m_textRenderer->initialize();

    return m_isInitialized;
}

void GLideEngine::run()
{
    if (!m_isInitialized)
    {
        if (!initialize())
        {
            //abort
            Logger::LogInfoI("GPUEngine: failed to initialize, aborting.");
            m_stop.store(true);
        }
    }

    while(!m_stop.load())
    {
        m_newTime = static_cast<float>(SDL_GetTicks())/1000.0f;
        float dt = [this](float newT, float& oldT)->float{float deltaT = newT - oldT; if(oldT == 0.0f) deltaT = 0.0f; oldT = newT; return deltaT; }(m_newTime, m_oldTime);

        if (m_resetRequested.load())
        {
            performReset();
            m_resetRequested.store(false);
        }

        if (!m_preTrackDisplayOnly.load())
            //direct tracking computing
            updateDirectTracking();
        else
            updatePreScreen();


        if (m_render)
        {
            //rendering related
            m_activeCamera->update(dt);
            //avoid CPU-GPU transfer every frame
              uint32_t mapPointsUpdateNumber = m_map->GetMapPointsUpdateNumber();
              if (ma_LastMapPointUpdateNumber != mapPointsUpdateNumber)
              {
                  ma_LastMapPointUpdateNumber = mapPointsUpdateNumber;
                  updateMapPoints();
              }

              uint32_t framesUpdateNumber = m_map->GetFramesUpdateNumber();
              if (ma_LastFramesUpdateNumber != framesUpdateNumber)
              {
                  ma_LastFramesUpdateNumber = framesUpdateNumber;
                  updateFrames3D();
              }

              // if(checkUpdateFramesFlag())
              // {
              //     //updateDirectMapping();
              // }


            render();

            //get framerate (this is from viewer only!)
            float avgFPS = ViewerUtil::getFPS(m_frameTimes,dt,m_N);

            m_elapsedTime += dt;

            if (m_elapsedTime > 2.0)
            {
                m_elapsedTime = 0.0;

                if (m_runTimeStats)
                    m_runTimeStats->renderFPS.store(avgFPS);

                if (m_textRenderer && m_runTimeStats)
                {
                    std::ostringstream ss;
                    ss << "Track state: " << m_runTimeStats->trackingState.load()
                       << " Track FPS: " << m_runTimeStats->trackingFPS.load()
                       << " Render FPS: " << m_runTimeStats->renderFPS.load();

                       // << " Points: " << m_runTimeStats->totalPoints.load()
                       // << " Frames: " << m_runTimeStats->totalFrames.load();

                    m_textRenderer->updateText(ss.str());
                }

            }
            //TODO: TEST WITH SDL_DELAY OR NOT, CURRENTLY REMOVED!
            //SDL_Delay(33);
        }
    }

    if (m_logTiming)
    {
        const std::string path = "gpuTimings.csv";
        if (!dumpGPUTimings(path))
        {
            Logger::LogError("Dump Timings failed.");
        }
        m_logTiming = false;
    }


    //breaking from loop, it's considered a shutdown.
    shutdown();
}

void GLideEngine::updateDirectTracking()
{
    // ============================================
    // STEP 1: Async mode only: check previous GPU work finished
    // ============================================
    if (!m_logTiming && m_trackFence)
    {
        GLenum result = glClientWaitSync(m_trackFence, 0, 0);
        if (result == GL_TIMEOUT_EXPIRED)
            return;

        glDeleteSync(m_trackFence);
        m_trackFence = 0;

        {
            std::lock_guard<std::mutex> lock(m_directTrackingMutex);
            m_gpuCompute->m_gpuBusy = false;
        }
        m_newFrameReady.notify_all();
    }

    // ============================================
    // STEP 2: Try to grab new work (if GPU is free)
    // ============================================
    uint32_t frameID = 0;
    cv::Mat img, pose;
    std::vector<glm::vec4> pts;
    bool doPrecompute = false;
    bool doTrack = false;
    float outChi2 = 0.0f;
    int outN = 0;

    {
        std::lock_guard<std::mutex> lock(m_directTrackingMutex);
        if (m_directTrackDataAvailable && m_gpuCompute != nullptr)
        {
            img = m_sourceImage;
            pose = m_initialPose;
            frameID = m_sourceFrameID;

            if (m_runPrecompute)
            {
                pts.swap(m_slamMapPoints);
                m_runPrecompute = false;
                doPrecompute = true;
                doTrack = false;
            }
            else
            {
                doPrecompute = false;
                doTrack = true;
            }

#if GLIDE_DEBUG_DIRECT_TRACKING
            if (doPrecompute)
            {
                Logger::LogWarning("GPU updateDirectTracking consuming PRECOMPUTE frame=" +
                    std::to_string(frameID) +
                    " pts=" + std::to_string(pts.size()));
            }
            else if (doTrack)
            {
                Logger::LogWarning("GPU updateDirectTracking consuming TRACK frame=" +
                    std::to_string(frameID));
            }
#endif

            m_directTrackDataAvailable = false;
            m_gpuCompute->m_gpuBusy = true;
        }
    }

    // ============================================
    // STEP 3: Submit GPU work
    // ============================================
    if (!img.empty())
    {
        // ---------- PYRAMID (separate measurement) ----------
        if (m_logTiming)
        {
            const auto t0 = std::chrono::steady_clock::now();

            const bool pyramidOk = m_gpuCompute->buildPyramid(img);
#if GLIDE_DEBUG_DIRECT_TRACKING
            if (!pyramidOk)
                Logger::LogWarning("GPU updateDirectTracking: buildPyramid failed for frame=" + std::to_string(frameID));
#endif

            GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            glFlush();
            glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED);
            glDeleteSync(fence);

            const auto t1 = std::chrono::steady_clock::now();
            const float ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

            GpuJobSample s;
            s.frameID = frameID;
            s.kind = GpuJobKind::Pyramid;
            s.ms = ms;
            m_gpuJobSamples.push_back(s);
        }
        else
        {
            const bool pyramidOk = m_gpuCompute->buildPyramid(img);
#if GLIDE_DEBUG_DIRECT_TRACKING
            if (!pyramidOk)
                Logger::LogWarning("GPU updateDirectTracking: buildPyramid failed for frame=" + std::to_string(frameID));
#endif
        }

        // ---------- PRECOMPUTE / TRACK (separate measurement) ----------
        if (doPrecompute || doTrack)
        {
            const auto t0 = std::chrono::steady_clock::now();

            if (doPrecompute)
            {
                const bool precomputeOk = m_gpuCompute->preCompute(pts, pose);
#if GLIDE_DEBUG_DIRECT_TRACKING
                if (!precomputeOk)
                    Logger::LogWarning("GPU updateDirectTracking: preCompute failed for frame=" + std::to_string(frameID));
#endif
            }
            else
            {
                const bool trackOk = m_gpuCompute->track(frameID, pose, outChi2, outN);
#if GLIDE_DEBUG_DIRECT_TRACKING
                if (!trackOk)
                    Logger::LogWarning("GPU updateDirectTracking: track returned false for frame=" +
                        std::to_string(frameID) + " chi2=" + std::to_string(outChi2) +
                        " measurements=" + std::to_string(outN));
#endif
            }

            const auto tSubmitDone = std::chrono::steady_clock::now();

            // CPU timing: time spent inside preCompute()/track() call
            if (m_logTiming)
            {
                const float cpuMs = std::chrono::duration<float, std::milli>(tSubmitDone - t0).count();
                GpuJobSample s;
                s.frameID = frameID;
                s.kind = doPrecompute ? GpuJobKind::PrecomputeCPU : GpuJobKind::TrackCPU;
                s.ms = cpuMs;
                m_gpuJobSamples.push_back(s);
            }

            if (m_logTiming)
            {
                // GPU timing: wait immediately for completion (profiling mode)
                GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
                glFlush();
                glClientWaitSync(fence, GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED);
                glDeleteSync(fence);

                const auto t1 = std::chrono::steady_clock::now();
                const float gpuMs = std::chrono::duration<float, std::milli>(t1 - t0).count();

                GpuJobSample s;
                s.frameID = frameID;
                s.kind = doPrecompute ? GpuJobKind::Precompute : GpuJobKind::Track; // *_gpu
                s.ms = gpuMs;
                m_gpuJobSamples.push_back(s);

                // profiling mode is synchronous => GPU is free now
                {
                    std::lock_guard<std::mutex> lock(m_directTrackingMutex);
                    m_gpuCompute->m_gpuBusy = false;
                }
                m_newFrameReady.notify_all();
            }
        }
    }

    // ============================================
    // STEP 4: Async mode only: insert fence for next poll
    // ============================================
    if (!m_logTiming && (doPrecompute || doTrack))
    {
        m_trackFence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
    }
}

void GLideEngine::updatePreScreen()
{
    // ============================================
    cv::Mat img;
    bool consumed = false;

    {
        std::lock_guard<std::mutex> lock(m_directTrackingMutex);
        if (m_directTrackDataAvailable && m_gpuCompute != nullptr)
        {
            img = m_sourceImage;
            m_directTrackDataAvailable = false;
            consumed = true;
        }
    }

    if (!img.empty())
    {
        const bool pyramidOk = m_gpuCompute->buildPyramid(img);

        if (pyramidOk)
            m_gpuCompute->writeDisplayTexture();

    }
    if (consumed)
        m_newFrameReady.notify_all();


}

void GLideEngine::updateOnlyImageFrame(uint32_t frameID, const cv::Mat &image)
{
    if (!m_isInitialized || m_gpuCompute== nullptr)
        return;

    {
        std::unique_lock<std::mutex> lock(m_directTrackingMutex);

        m_newFrameReady.wait(lock, [&]()
        {
            return (!m_directTrackDataAvailable && ! m_gpuCompute->m_gpuBusy) || m_stop.load();
        });

        // //avoid interrupt precompute (this should not happen anyway)
        // if (m_runPrecompute)
        //     return;

        m_sourceFrameID = frameID;
        m_sourceImage = image.clone();
        m_directTrackDataAvailable = true;
    }
}

void GLideEngine::updateNewFrame(uint32_t frameID, const cv::Mat &image, const cv::Mat &pose)
{
    if (!m_isInitialized || m_gpuCompute== nullptr)
        return;

    {
        std::unique_lock<std::mutex> lock(m_directTrackingMutex);

        m_newFrameReady.wait(lock, [&]()
        {
            return (!m_directTrackDataAvailable && ! m_gpuCompute->m_gpuBusy) || m_stop.load();
        });

        // //avoid interrupt precompute (this should not happen anyway)
        // if (m_runPrecompute)
        //     return;

        m_sourceFrameID = frameID;
        m_sourceImage = image.clone();
        m_initialPose = pose.clone();
        m_directTrackDataAvailable = true;
    }
}

void GLideEngine::updateRefFrame(uint32_t frameID, const cv::Mat& image, std::vector<glm::vec4> mapPoints,const cv::Mat& pose)
{
    if (!m_isInitialized || m_gpuCompute== nullptr)
        return;
    {
        std::unique_lock<std::mutex> lock(m_directTrackingMutex);

        // wait until slot is free
        m_newFrameReady.wait(lock, [&]()
            {return (!m_directTrackDataAvailable && !m_gpuCompute->m_gpuBusy) || m_stop.load();});

#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("GPU updateRefFrame queued frame=" +
            std::to_string(frameID) +
            " mapPoints=" + std::to_string(mapPoints.size()) +
            " imageEmpty=" + std::to_string(image.empty()) +
            " poseEmpty=" + std::to_string(pose.empty()));
#endif

        m_sourceFrameID = frameID;
        m_sourceImage = image.clone();
        m_slamMapPoints = std::move(mapPoints);
        m_initialPose = pose.clone();
        m_runPrecompute = true;
        m_directTrackDataAvailable = true;
    }
}

bool GLideEngine::initializeWindows()
{
    const int widthOffset = m_mainWindowWidth + 80;
    const int heightOffset = m_mainWindowHeight + 80;

    // m_windowFrames2D Tracking Window (Main OpenGL Context)
    m_windowMain = GuiWindow::createWindow(50, heightOffset, m_mainWindowWidth, m_mainWindowHeight, m_windowFramesTitle, !m_render);

    if (!m_windowMain)
    {
       Logger::LogError("Viewer: Failed to initialize m_windowFrames2D tracking window.");
        return false;
    }

    // shared OpenGL resources, valid for all
    //initializeBuffers();
    if (!initializeShaders())
    {
        Logger::LogError("Viewer: Failed to initialize shaders.");
        return false;
    }

    if (!initializeCompute())
    {
        Logger::LogError("Viewer: Failed to initialize GlideCompute.");
        return false;
    }

    if (m_render)
    {
        //m_trackLinesGfx = new Lines2D();
        //m_trackLinesGfx->initializeEmptyBuffer();

        glm::mat4 pose(1.0f);
         m_currentKeyFrameGfx = new FrameGizmo(0, pose, 0);
         m_currentKeyFrameGfx->initialize();

        m_canvasSideWindow = new Canvas(m_sideWindowWidth,m_sideWindowheight,false);

        if (m_renderGrid)
            m_canvasGrid = new Canvas(m_mainWindowWidth,m_mainWindowHeight,false);


        glClearColor(m_bgColor.x, m_bgColor.y, m_bgColor.z, 1.0f);
        m_windowMain->setEventCallback([this](const UIEvent& e){ this->onEvent(e); });

        initializeCamera();
        initializeMapPoints();

        m_uiEventManager.subscribe(EventTypes::MouseMoved,[this](const UIEvent& e){ this->onMouse(e); });
        m_uiEventManager.subscribe(EventTypes::MousePressed,[this](const UIEvent& e){ this->onMouse(e); });
        m_uiEventManager.subscribe(EventTypes::MouseReleased,[this](const UIEvent& e){ this->onMouse(e); });
        m_uiEventManager.subscribe(EventTypes::MouseScrolled,[this](const UIEvent& e){ this->onMouse(e); });
        m_uiEventManager.subscribe(EventTypes::KeyPressed,[this](const UIEvent& e){ this->onKeyboard(e); });
        m_uiEventManager.subscribe(EventTypes::KeyReleased,[this](const UIEvent& e){ this->onKeyboard(e); });
        m_uiEventManager.subscribe(EventTypes::WindowClose,[this](const UIEvent& e){ this->onWindow(e); });
        m_uiEventManager.subscribe(EventTypes::WindowResize,[this](const UIEvent& e){ this->onWindow(e); });
        Logger::LogInfoIII("Viewer: All windows initialized.");
    }

    printVersions();
    return true;
}

bool GLideEngine::initializeCompute()
{

    //initialize GPUCompute
    m_gpuCompute = new GLideCompute(m_GPUEngineSettings);

    bool gpuComputeOk = true;
    if (!m_gpuCompute->initialize())
    {
        Logger::LogError("GPUEngine: Failed to initialize GPUCompute.");
        gpuComputeOk = false;
    }

    if (!m_gpuCompute->setShaders(m_shaders))
    {
        Logger::LogError("GPUEngine: Failed to set shaders.");
        gpuComputeOk = false;
    }
    if (!gpuComputeOk)
    {
        m_gpuCompute->shutDown();
        gpuComputeOk = false;
    }

    return gpuComputeOk;
}

void GLideEngine::render()
{
    //set context and do normal rendering
    glViewport(0, 0, m_mainWindowWidth,m_mainWindowHeight);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    renderGrid();
    renderMap3D();
    renderFrames2D();

    renderText();
    m_windowMain->onUpdateWindow();
    PollEvents();
}

void GLideEngine::renderGrid()
{
    if (!m_renderGrid)
        return;


    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    m_mMatrix = glm::mat4(1.0f);
    setMatrices();

    glm::mat4 invProj = glm::inverse(m_pMatrix);
    glm::mat4 invView = glm::inverse(m_vMatrix);
    glm::vec2 viewPortSize = glm::vec2(m_mainWindowWidth,m_mainWindowHeight);


    auto &gridShader = m_shaders.find("gfxGridShader")->second;
    gridShader->use();

    gridShader->setUniform("uInvProj", invProj);
    gridShader->setUniform("uInvView", invView);
    gridShader->setUniform("uViewportSize", viewPortSize);
    gridShader->setUniform("uGridMainSize", m_gridMainSize);
    gridShader->setUniform("uGridMainColor", m_gridMainColor);
    gridShader->setUniform("uGridSecSize", m_gridSecSize);
    gridShader->setUniform("uGridSecColor", m_gridSecColor);
    gridShader->setUniform("uGridHeight", m_gridHeight);

    m_canvasGrid->render();
    glUseProgram(0);
}

void GLideEngine::renderFrames2D()
{
    if (!m_render2D)
        return;

    if (m_gpuCompute->isDisplayBackReady())
        m_gpuCompute->swapDisplayBuffers();

    if (!m_gpuCompute->isRenderReady())
        return;

    const int verticalMargin = 20;
    const int horizontalMargin = 20;

    glViewport(horizontalMargin, verticalMargin, m_sideWindowWidth, m_sideWindowheight);
    glDisable(GL_DEPTH_TEST);


    auto &canvasShader = m_shaders.find("canvasShader")->second;
    canvasShader->use();
    canvasShader->setUniform("TexSampler", 0);
    GLuint canvasTexture = m_gpuCompute->getDisplayTexture();
    m_canvasSideWindow->renderTexture(canvasTexture);

    auto&patchShader = m_shaders.find("canvasShader")->second;
    patchShader->use();
    m_canvasSideWindow->renderTexture(canvasTexture);

    glUseProgram(0);

}

void GLideEngine::renderMap3D()
{
    glViewport(0, 0, m_mainWindowWidth,m_mainWindowHeight);
    m_mMatrix = glm::mat4(1.0f);
    setMatrices();

    //################################### Render Camera Frames ###################################
    //Keyframes
    auto &gfxBasic1ColorShader = m_shaders.find("gfxBasic1ColorShader")->second;
    gfxBasic1ColorShader->use();
    // for (std::map<uint32_t, FrameGizmo* >::iterator it = m_keyFramesGfx.begin(); it != m_keyFramesGfx.end()
    //      ; it++)
    // {
    //     m_mMatrix = it->second->getPose();
    //     float s = 0.50f;
    //     m_mMatrix = m_mMatrix * glm::scale(glm::mat4(1.0f), glm::vec3(s));
    //     setMatrices();
    //     gfxBasic1ColorShader->setUniform("vRGB", m_AllKeyFrameColor);
    //     gfxBasic1ColorShader->setUniform("mvpMatrix", m_mvpMatrix);
    //     it->second->render();
    // }

    //Direct Tween frames
    for (std::map<uint32_t, FrameGizmo* >::iterator it = m_tweenFramesDirectGfx.begin(); it != m_tweenFramesDirectGfx.end()
     ; it++)
    {
        m_mMatrix = it->second->getPose();
        float s = 0.750f;
        m_mMatrix = m_mMatrix * glm::scale(glm::mat4(1.0f), glm::vec3(s));
        setMatrices();

        //get firey color
        if (m_renderFireFrames)
        {
            float t = static_cast<float>(it->second->m_age) / static_cast<float>(m_colorfireyPallete.maxAge);
            getDeltaColor(it->second->m_color,m_colorfireyPallete,t);
        }
        gfxBasic1ColorShader->setUniform("vRGB", it->second->m_color);
        gfxBasic1ColorShader->setUniform("mvpMatrix", m_mvpMatrix);
        it->second->render();

        it->second->m_age ++;
    }

    //Indirect Tween frames
    // for (std::map<uint32_t, FrameGizmo* >::iterator it = m_tweenFramesGfx.begin(); it != m_tweenFramesGfx.end()
    //  ; it++)
    // {
    //     m_mMatrix = it->second->getPose();
    //     float s = 0.50f;
    //     m_mMatrix = m_mMatrix * glm::scale(glm::mat4(1.0f), glm::vec3(s));
    //     setMatrices();
    //     gfxBasic1ColorShader->setUniform("vRGB", m_tweenFrameColor);
    //     gfxBasic1ColorShader->setUniform("mvpMatrix", m_mvpMatrix);
    //     it->second->render();
    // }

    //render current KF (live frame that shows up in 3D and active camera follows)
    m_mMatrix = m_currentKeyFrameGfx->getPose();
    float s = 2.0f;
    m_mMatrix = m_mMatrix * glm::scale(glm::mat4(1.0f), glm::vec3(s));
    setMatrices();
    gfxBasic1ColorShader->setUniform("vRGB", m_currentKeyFrameColor);
    gfxBasic1ColorShader->setUniform("mvpMatrix", m_mvpMatrix);
    m_currentKeyFrameGfx->render();
    glUseProgram(0);

    auto &gfxBasicNColorShader = m_shaders.find("gfxBasicNColorShader")->second;
    gfxBasicNColorShader->use();
    gfxBasicNColorShader->setUniform("mvpMatrix", m_mvpMatrix);
    m_currentKeyFrameGfx->renderAxisGizmos();
    glUseProgram(0);


    //################################### Render Map Points ###################################
    auto &gfxPointShader = m_shaders.find("gfxPointShader")->second;
    gfxPointShader->use();

    //all map points
    if(m_mapPointsGfx->getN()>0)
    {
        m_mMatrix = glm::mat4(1.0f);
        m_mMatrix[3].w = 1.0f;
        setMatrices();
        gfxPointShader->setUniform("vRGB", m_mapPointsColor);
        gfxPointShader->setUniform("pointSize", 2.0f);
        gfxPointShader->setUniform("mvpMatrix", m_mvpMatrix);
        m_mapPointsGfx->render();
    }


    //ref map points
    if(m_mapPointsRefGfx->getN()>0)
    {
        m_mMatrix = glm::mat4(1.0f);
        m_mMatrix[3].w = 1.0f;
        setMatrices();
        gfxPointShader->setUniform("vRGB", m_mapPointsRefColor);
        gfxPointShader->setUniform("pointSize", 3.0f);
        gfxPointShader->setUniform("mvpMatrix", m_mvpMatrix);
        m_mapPointsRefGfx->render();
    }



    glUseProgram(0);

    glEnable(GL_DEPTH_TEST);
    //m_windowMap3D->onUpdateWindow();
}

void GLideEngine::renderText()
{
    glViewport(0, 0, m_mainWindowWidth, m_mainWindowHeight);

    const auto it = m_shaders.find("textShader");
    if (it == m_shaders.end()) return;

    auto &textShader = it->second;
    textShader->use();
    textShader->setUniform("TexSampler", 0);
    textShader->setUniform("TextColor", glm::vec3(1.0f, 1.0f, 1.0f));

    if (m_textRenderer)
        m_textRenderer->render();
}

void GLideEngine::updateMapPoints()
{
    //make a local copy and load to buffer fetch pts addresses from map
    if (!m_stop)
    {

        std::vector<ORB_SLAM2::MapPoint *> mapPoints = m_map->GetAllMapPoints();
        std::vector<ORB_SLAM2::MapPoint *> mapRefPoints = m_map->GetReferenceMapPoints();

        std::vector<glm::vec3> mpVec3;
        uint32_t N = mapPoints.size();
        mpVec3.reserve(N);

        std::vector<glm::vec3> mpRefVec3;
        uint32_t NRef = mapRefPoints.size();
        mpRefVec3.reserve(NRef);

        for (auto &mp: mapPoints)
        {
            if (mp == nullptr)
                continue;

            const auto& pos = mp->GetWorldPos();

            //TODO: Convert directly to vec<GLFloat> here
            mpVec3.emplace_back(pos.at<float>(0)*m_scaleFactor,
                                -pos.at<float>(1)*m_scaleFactor,
                                pos.at<float>(2)*m_scaleFactor);
        }
        for (auto &mp: mapRefPoints)
        {
            if (mp == nullptr)
                continue;

            const auto& pos = mp->GetWorldPos();

            //TODO: Convert directly to vec<GLFloat> here
            mpRefVec3.emplace_back(pos.at<float>(0)*m_scaleFactor,
                                -pos.at<float>(1)*m_scaleFactor,
                                pos.at<float>(2)*m_scaleFactor);
        }

        //TODO: have function take vec<GLFLoat> directly
        m_mapPointsGfx->updatePoints(mpVec3);
        m_mapPointsRefGfx->updatePoints(mpRefVec3);

    }

}

void GLideEngine::updateFrames3D()
{
    if (!m_stop)
    {
        updatePredictionFrames();
        //updateTweenIndirectFrames();
        updateTweenDirectFrames();
        updateKFrames();
    }
}

void GLideEngine::updatePredictionFrames()
{
    // const ORB_SLAM2::FrameDirect* predictionFrame = m_map->GetFramePrediction();
    // glm::mat4 pose;
    // convertCVPose2CG(predictionFrame->GetPoseInverse(), pose);
    // m_predictionFrameGfx->setPose(pose);
}

void GLideEngine::updateSmoothCamera(glm::mat4& currentPose, const uint32_t lastFrameNumber)
{

    if (lastFrameNumber < m_lastFrameNumber)
        return;

    m_lastFrameNumber = lastFrameNumber;
    float smooth = 0.7f;
    float alpha = 1.0f - smooth;

    glm::vec3 t1 = glm::vec3(m_previousPose[3]);
    glm::vec3 t2 = glm::vec3(currentPose[3]);
    glm::vec3 tSmooth = (1.0f-alpha) * t1 + alpha * t2;

    glm::mat3 R1 = glm::mat3(m_previousPose);
    glm::mat3 R2 = glm::mat3(currentPose);

    glm::quat q1 = glm::normalize(glm::quat_cast(R1));
    glm::quat q2 = glm::normalize(glm::quat_cast(R2));
    glm::quat qSmooth = glm::normalize(glm::slerp(q1, q2, alpha));

    glm::mat3 RSmooth = glm::mat3_cast(qSmooth);

    glm::mat4 smoothPose(1.0);
    smoothPose[0] = glm::vec4(RSmooth[0],0.0);
    smoothPose[1] = glm::vec4(RSmooth[1],0.0);
    smoothPose[2] = glm::vec4(RSmooth[2],0.0);
    smoothPose[3] = glm::vec4(tSmooth, 1.0);

    m_previousPose = smoothPose;

    currentPose = smoothPose;
}

void GLideEngine::updateKFrames()
{
    //TODO: fix connection between frames (probably uses parent?)
    std::vector<ORB_SLAM2::KeyFrame*> keyFrames = m_map->GetAllKeyFrames();
    std::sort(keyFrames.begin(), keyFrames.end(),
        [](const ORB_SLAM2::KeyFrame* lhs, const ORB_SLAM2::KeyFrame* rhs)
        {
            return lhs->mnId < rhs->mnId;
        });

    glm::mat4 pose;

    std::set<uint32_t> activeKeyFrames;
    FrameGizmo* previousKeyFrameGfx = nullptr;
    for (ORB_SLAM2::KeyFrame* pKF : keyFrames)
    {
        if (pKF == nullptr || pKF->isBad())
            continue;

        convertCVPose2CG(pKF->GetPoseInverse(), pose);

        uint32_t id = pKF->mnId;
        activeKeyFrames.insert(id);

        FrameGizmo* keyFrameGfx = nullptr;
        auto itFrameGfx = m_keyFramesGfx.find(id);
        if (itFrameGfx != m_keyFramesGfx.end())
        {
            keyFrameGfx = itFrameGfx->second;
            keyFrameGfx->setPose(pose);
        }
        else
        {
            keyFrameGfx = new FrameGizmo(0, pose, id);
            keyFrameGfx->initialize();
            m_keyFramesGfx[id] = keyFrameGfx;
        }

        if (previousKeyFrameGfx != nullptr)
            keyFrameGfx->setParentNode(previousKeyFrameGfx);
        else
            keyFrameGfx->removeParentNode();

        previousKeyFrameGfx = keyFrameGfx;
    }

    //remove from frame gizmos frames that have been culled/removed
    for (std::map<uint32_t, FrameGizmo* >::iterator it = m_keyFramesGfx.begin(); it!=m_keyFramesGfx.end(); )
    {
        if (!activeKeyFrames.count(it->first))
        {
            delete it->second;
            it = m_keyFramesGfx.erase(it);
        }
        else it++;
    }

}

void GLideEngine::updateTweenIndirectFrames()
{
    const std::deque<ORB_SLAM2::FramePose>& frames = m_map->GetTweenFrames();
    glm::mat4 pose;
    uint32_t lastKeyframeID = std::numeric_limits<uint32_t>::min();
    glm::mat4 lastKeyframePose = glm::mat4(1.0f);

    std::set<uint32_t> activeTweenFrames;

    size_t start = 0;
    if (frames.size() > static_cast<size_t>(m_maxTweenFrames))
        start = frames.size() - static_cast<size_t>(m_maxTweenFrames);

    for (size_t n = start; n < frames.size(); n++)
    {
        convertCVPose2CG(frames[n].mPose, pose);

        uint32_t id = frames[n].mFrameId;
        activeTweenFrames.insert(id);

        //if frame exists already, update pose
        if (id > lastKeyframeID)
        {
            lastKeyframeID = id;
            lastKeyframePose = pose;

        }
        if (m_tweenFramesGfx.count(id))
        {
            m_tweenFramesGfx[id]->setPose(pose);
        }
        //otherwise create new
        else
        {
            FrameGizmo* tempFrame = new FrameGizmo(0, pose, id);
            tempFrame->initialize();
            m_tweenFramesGfx[frames[n].mFrameId] = tempFrame;
            updateSmoothCamera(lastKeyframePose, lastKeyframeID);
            m_activeCamera->setTarget(lastKeyframePose);
            m_currentKeyFrameGfx->setPose(lastKeyframePose);
        }
    }

    //remove from frame gizmos frames that are no longer inside the active tail window
    for (std::map<uint32_t, FrameGizmo* >::iterator it = m_tweenFramesGfx.begin(); it != m_tweenFramesGfx.end(); )
    {
        if (!activeTweenFrames.count(it->first))
        {
            it->second->clear();
            delete it->second;
            it = m_tweenFramesGfx.erase(it);
        }
        else
            it++;
    }
}

void GLideEngine::updateTweenDirectFrames()
{
    const std::deque<ORB_SLAM2::FramePose>& framesGPU = m_map->GetDirectTweenFrames();
    glm::mat4 pose;
    uint32_t lastKeyframeID = std::numeric_limits<uint32_t>::min();
    glm::mat4 lastKeyframePose = glm::mat4(1.0f);

    std::set<uint32_t> activeTweenFramesDirect;

    size_t start = 0;
    if (framesGPU.size() > static_cast<size_t>(m_maxTweenFrames))
        start = framesGPU.size() - static_cast<size_t>(m_maxTweenFrames);

    for (size_t n = start; n < framesGPU.size(); n++)
    {
        convertCVPose2CG(framesGPU[n].mPose, pose);

        uint32_t id = framesGPU[n].mFrameId;
        activeTweenFramesDirect.insert(id);

        //if frame exists already, update pose
         if (id > lastKeyframeID)
         {
             lastKeyframeID = id;
             lastKeyframePose = pose;

         }
        if (m_tweenFramesDirectGfx.count(id))
        {
            m_tweenFramesDirectGfx[id]->setPose(pose);
        }
        //otherwise create new
        else
        {
            FrameGizmo* tempFrame = new FrameGizmo(0, pose, id);
            tempFrame->m_color = m_tweenFrameDirectColor;
            tempFrame->initialize();
            m_tweenFramesDirectGfx[framesGPU[n].mFrameId] = tempFrame;
            updateSmoothCamera(lastKeyframePose, lastKeyframeID);
            m_activeCamera->setTarget(lastKeyframePose);
            m_currentKeyFrameGfx->setPose(pose);
        }
    }

    //remove from frame gizmos frames that are no longer inside the active tail window
    for (std::map<uint32_t, FrameGizmo* >::iterator it = m_tweenFramesDirectGfx.begin(); it != m_tweenFramesDirectGfx.end(); )
    {
        if (!activeTweenFramesDirect.count(it->first))
        {
            it->second->clear();
            delete it->second;
            it = m_tweenFramesDirectGfx.erase(it);
        }
        else
            it++;
    }
}

using namespace UIEvents;
void GLideEngine::PollEvents()
{
    SDL_Event event;
    while (SDL_PollEvent(&event))
    {
        switch (event.type)
        {
            case SDL_WINDOWEVENT:
            {
                if (event.window.event == SDL_WINDOWEVENT_SIZE_CHANGED)
                {
                    int width = event.window.data1;
                    int height = event.window.data2;
                    WindowResizeUIEvent resizeEvent(width, height);
                    onEvent(resizeEvent);
                }
                else if (event.window.event == SDL_WINDOWEVENT_CLOSE)
                {
                    WindowCloseUIEvent closeEvent;
                    onEvent(closeEvent);
                }
                break;
            }

            case SDL_MOUSEBUTTONDOWN:
            {
                MouseButtonPressedUIEvent mouseEvent(event.button.button, true);
                onEvent(mouseEvent);
                break;
            }

            case SDL_MOUSEBUTTONUP:
            {
                MouseButtonReleasedUIEvent mouseEvent(event.button.button, false);
                onEvent(mouseEvent);
                break;
            }

            case SDL_MOUSEWHEEL:
            {
                MouseWheelUIEvent mouseEvent(event.wheel.y);
                onEvent(mouseEvent);
                break;
            }

            case SDL_MOUSEMOTION:
            {
                MouseMovedUIEvent mouseMoveEvent(
                    static_cast<float>(event.motion.x),
                    static_cast<float>(event.motion.y)
                );
                onEvent(mouseMoveEvent);
                break;
            }

            case SDL_KEYDOWN:
            {
                KeyPressUIEvent keyPressEvent(event.key.keysym.sym, 0);
                onEvent(keyPressEvent);
                break;
            }

            case SDL_KEYUP:
            {
                KeyReleaseUIEvent keyReleaseEvent(event.key.keysym.sym, 2);
                onEvent(keyReleaseEvent);
                break;
            }

            case SDL_QUIT:
            {
                stop();
                break;
            }
        }
    }
}

void GLideEngine::updateIndirectFeatureMatches(const cv::Mat &image, const std::vector<cv::KeyPoint> &kpts1, const std::vector<cv::KeyPoint> &kpts2, const std::vector<float> &d)
{
    // if (!m_stop)
    // {
    //     m_matchedFeature2DLines.clear();
    //     m_matchedFeature2DLines.reserve(2 * kpts1.size());
    //
    //     // Precompute scaling factors for conversion to clip space
    //     static const float scaleX = 2.0f / (float) m_mainWindowWidth;
    //     static const float scaleY = 2.0f / (float) m_height;
    //
    //     for (uint32_t i = 0; i < kpts1.size(); i++)
    //     {
    //         m_matchedFeature2DLines.emplace_back((kpts1[i].pt.x * scaleX - 1.0f), (1.0f - kpts1[i].pt.y * scaleY), 0.0f);
    //         m_matchedFeature2DLines.emplace_back((kpts2[i].pt.x * scaleX - 1.0f), (1.0f - kpts2[i].pt.y * scaleY), 0.0f);
    //     }
    // }
}

void GLideEngine::printVersions()
{

    const GLubyte *renderer = glGetString(GL_RENDERER);
    const GLubyte *vendor = glGetString(GL_VENDOR);
    const GLubyte *version = glGetString(GL_VERSION);
    const GLubyte *glslVersion = glGetString(GL_SHADING_LANGUAGE_VERSION);

    GLint major, minor;
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);


    printf("GL Vendor              : %s\n", vendor);
    printf("GL Renderer            : %s\n", renderer);
    printf("GL Version (string)    : %s\n", version);
    printf("GL Version (integeger) : %d.%d\n", major, minor);
    printf("GLSL Version           : %s\n", glslVersion);


    //query for supported extensions of the current OpenGL implementation
    bool logExtensions = false;
    if (logExtensions)

    {
        GLint nExtensions;
        glGetIntegerv(GL_NUM_EXTENSIONS, &nExtensions);

        for (int i = 0; i < nExtensions; i++)
            printf("%s\n", glGetStringi(GL_EXTENSIONS, i));
    }
}

void GLideEngine::shutdown()
{
    //TODO: Make sure delete all allocated objects, deference pointers
    Logger::LogInfoI("Viewer: Shutting down.");

    if (m_trackFence)
    {
        glDeleteSync(m_trackFence);
        m_trackFence = 0;
    }
    m_gpuJob.pending = false;
    m_gpuJobSamples.clear();

    // Delete map contents
    for (auto& pair : m_keyFramesGfx)
        delete pair.second;
    m_keyFramesGfx.clear();

    for (auto& pair : m_tweenFramesDirectGfx)
        delete pair.second;
    m_tweenFramesDirectGfx.clear();

    for (auto& pair : m_tweenFramesGfx)
        delete pair.second;
    m_tweenFramesGfx.clear();

    if (m_currentKeyFrameGfx)
    {
        delete m_currentKeyFrameGfx;
        m_currentKeyFrameGfx = nullptr;
    }

    // //TODO: Debuggin only, remove!
    // if (m_predictionFrameGfx)
    // {
    //     delete m_predictionFrameGfx;
    //     m_predictionFrameGfx = nullptr;
    // }

    if (m_trackLinesGfx)
    {
        delete m_trackLinesGfx;
        m_trackLinesGfx = nullptr;
    }
    if (m_canvasSideWindow)
    {
        delete m_canvasSideWindow;
        m_canvasSideWindow = nullptr;
    }

    if (m_mapPointsGfx)
    {
        delete m_mapPointsGfx;
        m_mapPointsGfx = nullptr;
    }
    if (m_mapPointsRefGfx)
    {
        delete m_mapPointsRefGfx;
        m_mapPointsRefGfx = nullptr;
    }

    if (renderFBO)
    {
        glDeleteFramebuffers(1, &renderFBO);
        renderFBO = 0;
    }
    if (depthFBO)
    {
        glDeleteFramebuffers(1, &depthFBO);
        depthFBO = 0;
    }

    if (m_gpuCompute)
    {
        m_gpuCompute->shutDown();
        delete m_gpuCompute;
        m_gpuCompute = nullptr;
    }

    // Exit windows BEFORE deleting
    if (m_windowMain) {
        m_windowMain->exit();
        delete m_windowMain;
        m_windowMain = nullptr;
    }

    if (m_windowMap3D) {
        m_windowMap3D->exit();
        delete m_windowMap3D;
        m_windowMap3D = nullptr;
    }
}

void GLideEngine::onMouse(const UIEvent &e)
{
    auto& eventType = e.getType();

    switch (eventType)
    {
        case EventTypes::MouseMoved:
        {
            const MouseMovedUIEvent* event = dynamic_cast<const MouseMovedUIEvent*>(&e);
            m_activeCamera->onLook(event->getX(),event->getY());
            break;
        }
        case EventTypes::MousePressed:
        {
            const MouseButtonPressedUIEvent* event = dynamic_cast<const MouseButtonPressedUIEvent*>(&e);
            //m_activeCamera->setIsFree(true);
            break;
        }
        case EventTypes::MouseReleased:
        {
            const MouseButtonReleasedUIEvent* event = dynamic_cast<const MouseButtonReleasedUIEvent*>(&e);
            //m_activeCamera->setIsFree(false);
            break;
        }
        case EventTypes::MouseScrolled:
        {
            const MouseWheelUIEvent* event = dynamic_cast<const MouseWheelUIEvent*>(&e);
            m_activeCamera->onZoom(event->getWheel());
            break;
        }
    }
}

void GLideEngine::onKeyboard(const UIEvent &e)
{
    auto& eventType = e.getType();
    switch (eventType)
    {
        case EventTypes::KeyPressed:
        {
            const KeyPressUIEvent* event = dynamic_cast<const KeyPressUIEvent*>(&e);
            m_activeCamera->onMove(event->getKey(),0);
            break;
        }
        case EventTypes::KeyReleased:
        {
            const KeyReleaseUIEvent* event = dynamic_cast<const KeyReleaseUIEvent*>(&e);
            int keyPRessed = event->getKey();

                //spacebar
                if (keyPRessed == 32)
                {
                    if (m_pauseSimulation.load())
                    {
                        Logger::LogInfoI("Viewer: Un-Pausing simulation.");
                        m_pauseSimulation.store(false);
                        //m_slamManager->onUnPause();
                    }
                    else
                    {
                        Logger::LogInfoI("Viewer: Pausing simulation.");
                        m_pauseSimulation.store(true);
                    }
                }
                //everything else
                else
                {
                    m_activeCamera->onMove(event->getKey(),2);
                }
            break;
        }
    }
}

void GLideEngine::onWindow(const UIEvent &e)
{
    auto& eventType = e.getType();
    switch (eventType)
    {
        case EventTypes::WindowClose:
        {
            //TODO: Implement logic to shutdown application
            break;
        }
        case EventTypes::WindowResize:
        {

            //TODO: Implement resize of windows
            break;
        }
    }

}

void GLideEngine::ensureWindowContext(EGLDisplay display, EGLSurface surface, EGLContext context)
{
    if (m_eglContext != context || m_eglSurface != surface || m_eglDisplay != display)
    {
        eglMakeCurrent(display, surface, surface,context);
        m_eglContext = context;
        m_eglSurface = surface;
        m_eglDisplay = display;
    }
}

bool GLideEngine::getDeltaColor(glm::vec3 &c, const ColorPallete& pallete, float l)
{

    if (pallete.interPoints.size() != pallete.colors.size() ||
        pallete.colors.size() < 2 ||
        pallete.interPoints.size() < 2 ||
        l < pallete.interPoints.front() ||
        l > pallete.interPoints.back())
        return false;

    //get color start/end
    for (size_t i = 0; i < pallete.interPoints.size() - 1; i++)
    {
        float d1 = pallete.interPoints[i];
        float d2 = pallete.interPoints[i + 1];

        if (l > d2)
            continue;

        float t = (l - d1) / (d2-d1);


        glm::vec3 c1 = pallete.colors[i];
        glm::vec3 c2 = pallete.colors[i+1];

        c = {
            c1.r + (c2.r - c1.r) * t,
            c1.g + (c2.g - c1.g) * t,
            c1.b + (c2.b - c1.b) * t
        };
        return true;

    }
    return false;
}

bool GLideEngine::dumpGPUTimings(const std::string& path)
{
    // If async mode left a fence, wait and delete it (no timing here)
    if (m_trackFence)
    {
        glClientWaitSync(m_trackFence, GL_SYNC_FLUSH_COMMANDS_BIT, GL_TIMEOUT_IGNORED);
        glDeleteSync(m_trackFence);
        m_trackFence = 0;
    }

    if (path.empty())
        return false;

    auto getTypeString = [](GLideEngine::GpuJobKind k)->const char*
    {
        switch (k)
        {
            case GLideEngine::GpuJobKind::Pyramid:       return "pyramid";
            case GLideEngine::GpuJobKind::Track:         return "track_gpu";
            case GLideEngine::GpuJobKind::Precompute:    return "precompute_gpu";
            case GLideEngine::GpuJobKind::TrackCPU:      return "track_cpu";
            case GLideEngine::GpuJobKind::PrecomputeCPU: return "precompute_cpu";
            default:                                     return "unknown";
        }
    };

    std::ofstream f(path, std::ios::out | std::ios::trunc);
    if (!f.is_open())
        return false;

    f << "frame,job_kind,ms\n";
    for (const auto& s : m_gpuJobSamples)
        f << s.frameID << "," << getTypeString(s.kind) << "," << s.ms << "\n";

    f.close();
    return true;
}

void GLideEngine::exit()
{
    stop();
}

void GLideEngine::stop()
{
    m_stop.store(true);
}

bool GLideEngine::initializeShaders()
{
    //TODO: Remove all smart pointers -> Use raw pointers

    GLuint shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> gfxBasic1ColorShader = std::make_shared<Shader>();
    gfxBasic1ColorShader->setHandle(shaderProgram);
    gfxBasic1ColorShader->compile(GL_VERTEX_SHADER, "shaders/gfxBasic1ColorShader.vert");
    gfxBasic1ColorShader->compile(GL_FRAGMENT_SHADER, "shaders/gfxBasic1ColorShader.frag");
    gfxBasic1ColorShader->setShaderName("gfxBasic1ColorShader");
    gfxBasic1ColorShader->link();
    m_shaders["gfxBasic1ColorShader"] = gfxBasic1ColorShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> gfxBasicNColorShader = std::make_shared<Shader>();
    gfxBasicNColorShader->setHandle(shaderProgram);
    gfxBasicNColorShader->compile(GL_VERTEX_SHADER, "shaders/gfxBasicNColorShader.vert");
    gfxBasicNColorShader->compile(GL_FRAGMENT_SHADER, "shaders/gfxBasicNColorShader.frag");
    gfxBasicNColorShader->setShaderName("gfxBasicNColorShader");
    gfxBasicNColorShader->link();
    m_shaders["gfxBasicNColorShader"] = gfxBasicNColorShader;




    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> gfxPointShader = std::make_shared<Shader>();
    gfxPointShader->setHandle(shaderProgram);
    gfxPointShader->compile(GL_VERTEX_SHADER, "shaders/gfxPointShader.vert");
    gfxPointShader->compile(GL_FRAGMENT_SHADER, "shaders/gfxPointShader.frag");
    gfxPointShader->setShaderName("gfxPointShader");
    gfxPointShader->link();
    m_shaders["gfxPointShader"] = gfxPointShader;

    //canvas shader
    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> shaderCanvas = std::make_shared<Shader>();
    shaderCanvas->setHandle(shaderProgram);
    shaderCanvas->compile(GL_VERTEX_SHADER, "shaders/canvasShader.vert");
    shaderCanvas->compile(GL_FRAGMENT_SHADER, "shaders/canvasShader.frag");
    shaderCanvas->setShaderName("canvasShader");
    shaderCanvas->link();
    m_shaders["canvasShader"] = shaderCanvas;

    //text shader
    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> textShader = std::make_shared<Shader>();
    textShader->setHandle(shaderProgram);
    textShader->compile(GL_VERTEX_SHADER, "shaders/textShader.vert");
    textShader->compile(GL_FRAGMENT_SHADER, "shaders/textShader.frag");
    textShader->setShaderName("textShader");
    textShader->link();
    m_shaders["textShader"] = textShader;

    //lines shader 2D (flat on screen)
    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> gfxLines2DShader = std::make_shared<Shader>();
    gfxLines2DShader->setHandle(shaderProgram);
    gfxLines2DShader->compile(GL_VERTEX_SHADER, "shaders/gfxLines2DShader.vert");
    gfxLines2DShader->compile(GL_FRAGMENT_SHADER, "shaders/gfxLines2DShader.frag");
    gfxLines2DShader->setShaderName("gfxLines2DShader");
    gfxLines2DShader->link();
    m_shaders["gfxLines2DShader"] = gfxLines2DShader;

    //grid shader
    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> gfxGridShader = std::make_shared<Shader>();
    gfxGridShader->setHandle(shaderProgram);
    gfxGridShader->compile(GL_VERTEX_SHADER, "shaders/gfxGridShader.vert");
    gfxGridShader->compile(GL_FRAGMENT_SHADER, "shaders/gfxGridShader.frag");
    gfxGridShader->setShaderName("gfxGridShader");
    gfxGridShader->link();
    m_shaders["gfxGridShader"] = gfxGridShader;


    //compute shaders
    //image pyramid shaders, gauss resize
    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> convert8UCTo32FShader = std::make_shared<Shader>();
    convert8UCTo32FShader->setHandle(shaderProgram);
    convert8UCTo32FShader->compile(GL_COMPUTE_SHADER, "shaders/convert8UCTo32FShader.comp");
    convert8UCTo32FShader->setShaderName("convert8UCTo32FShader");
    convert8UCTo32FShader->link();
    m_shaders["convert8UCTo32FShader"] = convert8UCTo32FShader;


    //**********To be replaced**********
    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> pyrGauss32FShader = std::make_shared<Shader>();
    pyrGauss32FShader->setHandle(shaderProgram);
    pyrGauss32FShader->compile(GL_COMPUTE_SHADER, "shaders/pyrGauss32FShader.comp");
    pyrGauss32FShader->setShaderName("pyrGauss32FShader");
    pyrGauss32FShader->link();
    m_shaders["pyrGauss32FShader"] = pyrGauss32FShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> pyrResizeShader = std::make_shared<Shader>();
    pyrResizeShader->setHandle(shaderProgram);
    pyrResizeShader->compile(GL_COMPUTE_SHADER, "shaders/pyrResizeShader.comp");
    pyrResizeShader->setShaderName("pyrResizeShader");
    pyrResizeShader->link();
    m_shaders["pyrResizeShader"] = pyrResizeShader;



    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> preComputeShader = std::make_shared<Shader>();
    preComputeShader->setHandle(shaderProgram);
    preComputeShader->compile(GL_COMPUTE_SHADER, "shaders/preComputeShader.comp");
    preComputeShader->setShaderName("preComputeShader");
    preComputeShader->link();
    m_shaders["preComputeShader"] = preComputeShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> preComputeRedH1Shader = std::make_shared<Shader>();
    preComputeRedH1Shader->setHandle(shaderProgram);
    preComputeRedH1Shader->compile(GL_COMPUTE_SHADER, "shaders/preComputeRedH1Shader.comp");
    preComputeRedH1Shader->setShaderName("preComputeRedH1Shader");
    preComputeRedH1Shader->link();
    m_shaders["preComputeRedH1Shader"] = preComputeRedH1Shader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> preComputeRedH2Shader = std::make_shared<Shader>();
    preComputeRedH2Shader->setHandle(shaderProgram);
    preComputeRedH2Shader->compile(GL_COMPUTE_SHADER, "shaders/preComputeRedH2Shader.comp");
    preComputeRedH2Shader->setShaderName("preComputeRedH2Shader");
    preComputeRedH2Shader->link();
    m_shaders["preComputeRedH2Shader"] = preComputeRedH2Shader;


    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> trackIter0Shader = std::make_shared<Shader>();
    trackIter0Shader->setHandle(shaderProgram);
    trackIter0Shader->compile(GL_COMPUTE_SHADER, "shaders/trackIter0Shader.comp");
    trackIter0Shader->setShaderName("trackIter0Shader");
    trackIter0Shader->link();
    m_shaders["trackIter0Shader"] = trackIter0Shader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> trackIterAllShader = std::make_shared<Shader>();
    trackIterAllShader->setHandle(shaderProgram);
    trackIterAllShader->compile(GL_COMPUTE_SHADER, "shaders/trackIterAllShader.comp");
    trackIterAllShader->setShaderName("trackIterAllShader");
    trackIterAllShader->link();
    m_shaders["trackIterAllShader"] = trackIterAllShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> trackRedShader = std::make_shared<Shader>();
    trackRedShader->setHandle(shaderProgram);
    trackRedShader->compile(GL_COMPUTE_SHADER, "shaders/trackRedShader.comp");
    trackRedShader->setShaderName("trackRedShader");
    trackRedShader->link();
    m_shaders["trackRedShader"] = trackRedShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> trackSolveShader = std::make_shared<Shader>();
    trackSolveShader->setHandle(shaderProgram);
    trackSolveShader->compile(GL_COMPUTE_SHADER, "shaders/trackSolveShader.comp");
    trackSolveShader->setShaderName("trackSolveShader");
    trackSolveShader->link();
    m_shaders["trackSolveShader"] = trackSolveShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> trackStatusShader = std::make_shared<Shader>();
    trackStatusShader->setHandle(shaderProgram);
    trackStatusShader->compile(GL_COMPUTE_SHADER, "shaders/trackStatusShader.comp");
    trackStatusShader->setShaderName("trackStatusShader");
    trackStatusShader->link();
    m_shaders["trackStatusShader"] = trackStatusShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> displayCopyTexShader = std::make_shared<Shader>();
    displayCopyTexShader->setHandle(shaderProgram);
    displayCopyTexShader->compile(GL_COMPUTE_SHADER, "shaders/displayCopyTexShader.comp");
    displayCopyTexShader->setShaderName("displayCopyTexShader");
    displayCopyTexShader->link();
    m_shaders["displayCopyTexShader"] = displayCopyTexShader;

    shaderProgram = glCreateProgram();
    std::shared_ptr<Shader> displayPatchesShader = std::make_shared<Shader>();
    displayPatchesShader->setHandle(shaderProgram);
    displayPatchesShader->compile(GL_COMPUTE_SHADER, "shaders/displayPatchesShader.comp");
    displayPatchesShader->setShaderName("displayPatchesShader");
    displayPatchesShader->link();
    m_shaders["displayPatchesShader"] = displayPatchesShader;


    return true;


}

void GLideEngine::initializeBuffers()
{
    glGenFramebuffers(1, &renderFBO);
    glBindFramebuffer(GL_FRAMEBUFFER, renderFBO);

    glGenRenderbuffers(1, &depthFBO);
    glBindRenderbuffer(GL_RENDERBUFFER, depthFBO);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT, m_mainWindowWidth, m_mainWindowHeight);

    GLenum drawBuffers[] = {GL_NONE};
    glDrawBuffers(1, drawBuffers);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    Logger::LogInfoIII("Viewer: Frame buffers initialized.");
}

void GLideEngine::initializeMapPoints()
{
    m_mapPointsGfx = new PointCloud();
    m_mapPointsGfx->initializeEmptyBuffer();

    m_mapPointsRefGfx = new PointCloud();
    m_mapPointsRefGfx->initializeEmptyBuffer();

    Logger::LogInfoIII("Viewer: Point cloud maps initialized.");
}

void GLideEngine::initializeCamera()
{
    glm::vec3 camPos(0.0f, 40.0f, -10.0f);
    glm::vec3 camTarget(0.0f, 0.0f, 1.0f);
    glm::vec3 up(0.0f, 1.0f, 0.0f);

    m_activeCamera = std::make_shared<Camera>(m_mainWindowWidth, m_mainWindowHeight,camPos,camTarget,up);

    bool follow = m_GPUEngineSettings->GlideEngineParams.cameraFollow;
    const float followDistance = m_GPUEngineSettings->GlideEngineParams.followDistance;
    const float height = m_GPUEngineSettings->GlideEngineParams.followHeight;
    m_activeCamera->setFollow(follow, followDistance, height);
}

void GLideEngine::convertCVPose2CG(const cv::Mat &cvPose, glm::mat4 &cgPose) const
{
    //use to convert: computer vision to computer graphics!
    glm::mat4 F(1.0f);
    F[1][1] = -1.0f;

    glm::mat4 cvPose02(1.0f);
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            cvPose02[j][i] = cvPose.at<float>(i, j);

    cgPose = F * cvPose02 * F;
    //scale
    cgPose[3].x *= m_scaleFactor;
    cgPose[3].y *= m_scaleFactor;
    cgPose[3].z *= m_scaleFactor;
}

void GLideEngine::setMatrices()
{
    //because here we use OpenXR's matrices
    m_vMatrix = m_activeCamera->getViewMatrix();
    m_pMatrix = m_activeCamera->getProjectionMatrix();
    m_mvpMatrix = m_pMatrix * m_vMatrix * m_mMatrix;
}

void GLideEngine::setSquareUpdateFlag(const char &state)
{
    std::unique_lock<std::mutex> lock(m_stateMutex); {
        switch (state)
        {
            case 1: //startup
            {
                break;
            }
            case 2: //tracking
            {
                break;
            }
            case 3: //lost
            {
                break;
            }
            case 4: //recovery
            {
                break;
            }
        }
    }
}

bool GLideEngine::setActiveCamera(std::shared_ptr<Camera> camera)
{
    if (camera != nullptr)
    {
        m_activeCamera = camera;
        return true;
    }
    return false;
}

void GLideEngine::initializeProjectionMatrix()
{
    m_p = glm::perspective(glm::radians(m_fov),
                           static_cast<float>(m_mainWindowWidth / static_cast<float>(m_mainWindowHeight)),
                           m_near,
                           m_far);

    std::cout << "Printing m_p matrix: " << std::endl;

    for (uint32_t i = 0; i < 4; i++)
        for (uint32_t j = 0; j < 4; j++)
            std::cout << std::to_string(m_p[j][i]) << std::endl;

    m_k = glm::mat4(1.0f);
    m_k[0][0] = 512;
    m_k[1][1] = 512;
    m_k[0][2] = 512;
    m_k[1][2] = 512;
}

void ViewerUtil::convertToGL(const std::vector<glm::vec3> &points, std::vector<GLfloat> &glPoints)
{
    glPoints.clear();
    for (uint32_t i = 0; i < points.size(); i++)
    {
        glPoints.push_back(points[i].x);
        glPoints.push_back(points[i].y);
        glPoints.push_back(points[i].z);
    }
}

void ViewerUtil::convertToGL(const std::vector<glm::vec2> &points, std::vector<GLfloat> &glPoints)
{
    glPoints.clear();
    for (uint32_t i = 0; i < points.size(); i++)
    {
        glPoints.push_back(points[i].x);
        glPoints.push_back(points[i].y);
    }
}

//********************************************************  SHADER ********************************************************

bool Shader::link()
{
    if (m_isLinked)
    {
        Logger::LogInfoI("Shader program has already been linked!");
        return false;
    }
    if (m_shaderProgram <= 0)
    {
        Logger::LogError("Link error: Shader program has not been created!");
        return false;
    }

    //atach compiled shaders
    for (size_t iLoop = 0; iLoop < m_compiledShaders.size(); iLoop++)
        glAttachShader(m_shaderProgram, m_compiledShaders[iLoop]);


    //link
    glLinkProgram(m_shaderProgram);

    GLint status;
    glGetProgramiv(m_shaderProgram, GL_LINK_STATUS, &status);
    if (status == GL_FALSE)
    {
        GLint infoLogLength;
        glGetProgramiv(m_shaderProgram, GL_INFO_LOG_LENGTH, &infoLogLength);

        GLchar *strInfoLog = new GLchar[infoLogLength + 1];
        glGetProgramInfoLog(m_shaderProgram, infoLogLength, NULL, strInfoLog);
        fprintf(stderr, "Linker failure: %s\n", strInfoLog);
        Logger::LogError(strInfoLog);
        delete[] strInfoLog;
        if (!m_shaderName.empty())
            Logger::LogError(m_shaderName + " shader linking failed!");
        return false;
    }

    //Link successful, get uniforms and set linked
    else
    {
        findUniformLocations();
        findAttributeLocations();
        m_isLinked = true;
    }

    //in either case, detach shader objects
    detachAndDeleteShaders();

    if (!m_shaderName.empty())
        Logger::LogInfoI(m_shaderName + " shader linked and loaded successfully.");
    return true;
}

std::string Shader::readFile(const std::string &path)
{
    std::fstream f;
    f.open(path, std::ios::in);
    if (!f)
    {
        Logger::LogError("Error! File not found or could not be opened! " + path );
        return "";
    }

    Logger::LogInfoI("Shader File found: " + path);


    std::stringstream ss;
    ss << f.rdbuf();
    f.close();
    int length = 0;
    if (ss)
    {
        ss.seekg(0, ss.end);
        length = ss.tellg();
        ss.seekg(0, ss.beg);
        std::string shaderSource = ss.str();
        return shaderSource;
    } else
    {
        std::string error = "Error! File not found or could not be opened!" + path;
        return "";
    }
}

bool Shader::compile(GLenum shaderType, const std::string &shaderSrcFile)
{
    std::string shaderSource;
    GLuint shader = glCreateShader(shaderType);
    shaderSource = readFile(shaderSrcFile);
    const char *strFileData = shaderSource.c_str();

    if ((unsigned int) m_shaderProgram <= 0)
    {
        m_shaderProgram = glCreateProgram();
        if (m_shaderProgram == 0)
        {
            Logger::LogError("Unable to create shader program.");
        }
        return false;
    }

    glShaderSource(shader, 1, &strFileData, NULL);
    glCompileShader(shader);

    GLint status;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &status);
    if (status == GL_FALSE)
    {
        GLint infoLogLength;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &infoLogLength);

        GLchar *strInfoLog = new GLchar[infoLogLength + 1];
        glGetShaderInfoLog(shader, infoLogLength, NULL, strInfoLog);

        char *strShaderType;
        switch (shaderType)
        {
            case GL_VERTEX_SHADER: strShaderType = "vertex";
                break;
            case GL_GEOMETRY_SHADER: strShaderType = "geometry";
                break;
            case GL_FRAGMENT_SHADER: strShaderType = "fragment";
                break;
            case GL_COMPUTE_SHADER: strShaderType = "compute";
                break;
        }

        fprintf(stderr, "Compile failure in %s shader:\n%s\n", strShaderType, strInfoLog);
        delete[] strInfoLog;

        Logger::LogError("Compile failure in" + std::string(strShaderType) + "in shader: " + strInfoLog );

        return false;
    }

    m_compiledShaders.push_back(shader);
    return true;
}

void Shader::detachAndDeleteShaders()
{
    GLint numberOfShaders = 0;
    glGetProgramiv(m_shaderProgram, GL_ATTACHED_SHADERS, &numberOfShaders);
    std::vector<GLuint> shaderNames(numberOfShaders);
    glGetAttachedShaders(m_shaderProgram, numberOfShaders, NULL, shaderNames.data());
    for (GLuint attachedShader: shaderNames)
    {
        glDetachShader(m_shaderProgram, attachedShader);
        glDeleteShader(attachedShader);
    }
}

void Shader::findUniformLocations()
{
    m_uniformLocations.clear();

    GLint i;
    GLint count;
    GLint size; // size of the variable
    GLenum type; // type of the variable (float, vec3 or mat4, etc)

    const GLsizei bufSize = 64; // maximum name length
    GLchar name[bufSize]; // variable name in GLSL
    GLsizei length; // name length
    glGetProgramiv(m_shaderProgram, GL_ACTIVE_UNIFORMS, &count);
    for (i = 0; i < count; i++)
    {
        glGetActiveUniform(m_shaderProgram, (GLuint) i, bufSize, &length, &size, &type, name);

        printf("Uniform #%d Type: %u Name: %s\n", i, type, name);
        m_uniformLocations[name] = glGetUniformLocation(m_shaderProgram, name);
    };
}

void Shader::findAttributeLocations()
{
    GLint i;
    GLint count;
    GLint size; // size of the variable
    GLenum type; // type of the variable (float, vec3 or mat4, etc)

    const GLsizei bufSize = 16; // maximum name length
    GLchar name[bufSize]; // variable name in GLSL
    GLsizei length; // name length
    glGetProgramiv(m_shaderProgram, GL_ACTIVE_ATTRIBUTES, &count);
    printf("Active Attributes: %d\n", count);

    for (i = 0; i < count; i++)
    {
        glGetActiveAttrib(m_shaderProgram, (GLuint) i, bufSize, &length, &size, &type, name);

        printf("Attribute #%d Type: %u Name: %s\n", i, type, name);
        m_attributeLocations[name] = glGetAttribLocation(m_shaderProgram, name);;
    }
}

void Shader::setUniform(const char *name, const glm::mat4 &m)
{
    GLint loc = getUniformLocation(name);
    glUniformMatrix4fv(loc, 1, GL_FALSE, &m[0][0]);
}

void Shader::setUniform(const char *name, const glm::vec3 &v)
{
    GLint loc = getUniformLocation(name);
    glUniform3f(loc, v.x, v.y, v.z);
}

void Shader::setUniform(const char *name, const glm::vec2 &v)
{
    GLint loc = getUniformLocation(name);
    glUniform2f(loc, v.x, v.y);
}

void Shader::setUniform(const char *name, float val)
{
    GLint loc = getUniformLocation(name);
    glUniform1f(loc, val);
}

void Shader::setUniform(const char *name, int val)
{
    GLint loc = getUniformLocation(name);
    glUniform1i(loc, val);
}

int Shader::getUniformLocation(const char *name)
{
    //traverse map
    auto index = m_uniformLocations.find(name);

    //not found, means uniform was not included
    if (index == m_uniformLocations.end())
    {
        //case uniform is not present in map, include in map if uniform location is valid ( > 0)
        GLint loc = glGetUniformLocation(m_shaderProgram, name);
        if (loc >= 0)
        {
            m_uniformLocations[name] = loc;
            return loc;
        } else
        {
            std::string output = name;
            output = "uniform: " + output + " not found!";
            fprintf(stderr, "%s", output.c_str());
            return -1;
        }
    }
    return index->second;
}

bool Shader::setHandle(GLuint handle)
{
    if (handle != 0)
    {
        m_shaderProgram = handle;
        return true;
    } else
        std::cerr << "invalid shader program!" << std::endl;
    return false;
}

//********************************************************  CAMERA ********************************************************
void Camera::update(float t)
{
    if (!m_follow)
    {
        updateMove(t);
        setTransform();
    }
    else
    {
        follow();
    }
}

void Camera::updateMove(float t)
{
    const float maxSpeed = 20.0f;
    const float speedStep = 0.25f;

    //float something = smoothStep(somevariable+=speedStep, 0, 1)*maxSpeed;

    //forward backward
    if (m_keyMap & 1)
    {
        if(m_motion.vForward < 0)
        {
            m_motion.vForward += m_motion.deacceleration;
        }
        m_motion.vForward += ViewerUtil::smoothStep(m_motion.iForward += speedStep, 0, maxSpeed);
        m_motion.vForward = (m_motion.vForward > maxSpeed) ? maxSpeed : m_motion.vForward;
    }
    else if (m_keyMap & 2)
    {
        if(m_motion.vForward > 0)
        {
            m_motion.vForward -= m_motion.deacceleration;
        }
        m_motion.vForward -= ViewerUtil::smoothStep(m_motion.iForward += speedStep, 0, maxSpeed);
        m_motion.vForward = (m_motion.vForward < -maxSpeed) ? -maxSpeed : m_motion.vForward;
    }
    else
    {
        m_motion.iForward = 0;

        if (abs(m_motion.vForward) > m_motion.stopSpeed)
        {
            m_motion.vForward *= m_motion.deacceleration;
        }
        else
            m_motion.vForward = 0.0f;

    }

    if (m_keyMap & 4)
    {
        if(m_motion.vSide < 0)
        {
            m_motion.vSide += m_motion.deacceleration;
        }
        m_motion.vSide += ViewerUtil::smoothStep(m_motion.iSide += speedStep, 0, maxSpeed);
        m_motion.vSide = (m_motion.vSide > maxSpeed) ? maxSpeed : m_motion.vSide;
    }
    else if (m_keyMap & 8)
    {
        if(m_motion.vSide > 0)
        {
            m_motion.vSide -= m_motion.deacceleration;
        }
        m_motion.vSide -= ViewerUtil::smoothStep(m_motion.iSide += speedStep, 0, maxSpeed);
        m_motion.vSide = (m_motion.vSide < -maxSpeed) ? -maxSpeed : m_motion.vSide;
    }
    else
    {
        m_motion.iSide = 0;
        if (abs(m_motion.vSide) > m_motion.stopSpeed)
        {
            m_motion.vSide *= m_motion.deacceleration;
        }
        else
            m_motion.vSide = 0.0f;
    }


    if(m_zoom > 0)
    {
        if(m_motion.vForward < 0)
        {
            m_motion.vForward += m_motion.deacceleration;
        }
        m_motion.vForward += m_motion.iZoom;
        m_motion.vForward = (m_motion.vForward > maxSpeed) ? maxSpeed : m_motion.vForward;
    }
    else if(m_zoom < 0)
    {
        if(m_motion.vForward > 0)
        {
            m_motion.vForward -= m_motion.deacceleration;
        }
        m_motion.vForward -= m_motion.iZoom;
        m_motion.vForward = (m_motion.vForward < -maxSpeed) ? -maxSpeed : m_motion.vForward;
    }
    m_zoom = 0;

    m_position = m_position + (m_forward * m_stepSensitivity * m_motion.vForward * t);
    m_position = m_position + (m_right * m_stepSensitivity * m_motion.vSide * t);
}

void Camera::setTransform()
{
    glm::mat4 posMat(1.0f);
    posMat[3] = glm::vec4(m_position,1.0f);

    glm::mat4 rotMat(1.0);
    rotMat[0] = glm::vec4(m_right, 0.0f);
    rotMat[1] = glm::vec4(m_up, 0.0f);
    rotMat[2] = glm::vec4(-m_forward, 0.0f);
    m_orientation[0] = glm::vec3(rotMat[0]);
    m_orientation[1] = glm::vec3(rotMat[1]);
    m_orientation[2] = glm::vec3(rotMat[2]);

    //TODO: rename this to camW and camC or something mor coherent
    //world space
    glm::mat4 m_transform = posMat * rotMat;

    //camera space
    m_viewMatrix = glm::transpose(m_orientation); // Inverse rotation matrix
    m_viewMatrix[3] = glm::vec4(-glm::transpose(m_orientation) * m_position, 1.0f);
}

void Camera::setProjectionTransform()
{
    m_projectionMatrix = glm::perspective(glm::radians(m_fov),static_cast<float>(m_width/m_height),m_near,m_far);
}

void Camera::initialize()
{
    m_projectionMatrix = glm::mat4(1.0f);
    m_viewMatrix = glm::mat4(1.0f);
    m_viewProjectionMatrix= glm::mat4(1.0f);
    m_forward = glm::normalize(m_forward);
    m_up = glm::normalize(m_up);
    m_right = glm::cross(m_up, m_forward);
    m_right = glm::normalize(m_right);
    m_fov = 90;
    m_near = 1;
    m_far = 1000;

    setProjectionTransform();

    m_horAngle = -90.0f;
    m_verAngle = 0;
}

void Camera::onMove(int key, int mode)
{
    switch (key)
    {
        case 119: //w, front
        {
            m_keyMap = (mode == 2) ? m_keyMap & ~(0x01) : m_keyMap = m_keyMap | 1;
            break;
        }
        case 115: //s, back
        {
            m_keyMap = (mode == 2) ? m_keyMap & ~(0x02) : m_keyMap = m_keyMap | 2;
            break;
        }
        case 100: //d, right
        {
            m_keyMap = (mode == 2) ? m_keyMap & ~(0x04) : m_keyMap = m_keyMap | 4;
            break;
        }
        case 97: //a, left
        {
            m_keyMap = (mode == 2) ? m_keyMap & ~(0x08) : m_keyMap = m_keyMap | 8;
            break;
        }
        default:
        {
            break;
        }
    }

}

void Camera::follow()
{
    // Extract orientation (3x3 rotation)
    glm::mat3 R = glm::mat3(m_target);

    // Extract keyframe position
    glm::vec3 kfPos = glm::vec3(m_target[3]);

    // Forward and up from target's orientation
    glm::vec3 forward = glm::normalize(glm::vec3(R[2]));
    glm::vec3 up = glm::normalize(glm::vec3(R[1]));

    // Position camera behind AND above the target
    m_position = kfPos - forward * m_followDistance + up * m_followHeight;

    // Recompute forward to look at target from new position
    m_forward = glm::normalize(kfPos - m_position);

    // Use target's up vector to maintain orientation alignment
    m_right = glm::normalize(glm::cross(up, m_forward));
    m_up = glm::normalize(glm::cross( m_forward,m_right));

    setTransform();
}

void Camera::onLook(int x, int y)
{
    if (!m_follow)
    {
        //temp vectors
        glm::vec3 right(1.0f, 0.0f, 0.0f);
        glm::vec3 up(0.0f, 1.0f, 0.0f);
        glm::vec3 target(1.0f, 0.0f, 0.0f);


        //update mouse to current cursor pos
        if (!m_isInitialized)
        {
            m_isInitialized = true;
            m_mouseX = (float)x;
            m_mouseY = (float)y;
        }


        m_dx = ((float)x - m_mouseX) * m_horSensitivity;
        m_dy = ((float)y - m_mouseY) * m_verSensitivity;

        m_mouseX = (float)x;
        m_mouseY = (float)y;

        const float alpha = 0.85f;

        m_sdx = (1.0f-alpha)*m_sdx + static_cast<float>(m_dx)*alpha;
        m_sdy = (1.0f-alpha)*m_sdy + static_cast<float>(m_dy)*alpha;

        m_horAngle += m_sdx / 3.0f;
        m_verAngle += m_sdy / 3.0f;

        m_verAngle = (m_verAngle < m_maxVerAngle) ? m_maxVerAngle : m_verAngle;
        m_verAngle = (m_verAngle > -m_maxVerAngle) ? -m_maxVerAngle : m_verAngle;

        float horizontalAngleRad = glm::radians(m_horAngle);
        float verticalAngleRad = glm::radians(m_verAngle);

        glm::vec3 verticalVector(0.0f, 1.0f, 0.0f);
        glm::vec3 viewVector(1.0f, 0.0f, 0.0f);

        viewVector = ViewerUtil::rotateAngleAxis(viewVector, horizontalAngleRad, verticalVector);
        viewVector = glm::normalize(viewVector);

        glm::vec3 rightVector = glm::cross(verticalVector, viewVector);
        rightVector = glm::normalize(rightVector);

        viewVector = ViewerUtil::rotateAngleAxis(viewVector, verticalAngleRad, rightVector);
        viewVector = glm::normalize(viewVector);

        glm::vec3 upVector = glm::cross(viewVector, rightVector);
        upVector = glm::normalize(upVector);

        m_forward = viewVector;
        m_up = upVector;
        m_right = rightVector;

        setTransform();
    }
    else
    {
        m_isInitialized = false;
    }
}

//********************************************************  CANVAS ********************************************************

void Canvas::updateImage(const cv::Mat &image)
{
    m_image = image.clone();
    cv::cvtColor(m_image, m_image, cv::COLOR_BGR2RGB);
    glBindTexture(GL_TEXTURE_2D, m_texture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, m_width, m_height, GL_RGB, GL_UNSIGNED_BYTE, m_image.data);
}

void Canvas::render() const
{
    if (m_vao == 0) return;

    glDisable(GL_DEPTH_TEST);
    glBindVertexArray(m_vao);
    glDrawElements(GL_TRIANGLES, m_N, GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);
    glEnable(GL_DEPTH_TEST);
}

void Canvas::renderTexture() const
{
    if (m_vao != 0)
    {
        glDisable(GL_DEPTH_TEST);
        glBindVertexArray(m_vao);


#if GLIDE_DEBUG_GL_ERRORS
        GLenum err = glGetError();
        if (err != GL_NO_ERROR) std::cout << "VAO bind error: " << err << std::endl;
#endif
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, m_texture);


#if GLIDE_DEBUG_GL_ERRORS
        err = glGetError();
        if (err != GL_NO_ERROR) std::cout << "Texture bind error: " << err << std::endl;
#endif
        glDrawElements(GL_TRIANGLES, m_N, GL_UNSIGNED_INT, 0);

#if GLIDE_DEBUG_GL_ERRORS
        err = glGetError();
        if (err != GL_NO_ERROR) std::cout << "Draw error: " << err << std::endl;
#endif
        glBindVertexArray(0);
        glEnable(GL_DEPTH_TEST);
    }
}

void Canvas::renderTexture(GLuint texture) const
{
    if (m_vao == 0 || texture == 0) return;

    glDisable(GL_DEPTH_TEST);
    glBindVertexArray(m_vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, texture);
    glDrawElements(GL_TRIANGLES, m_N, GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);
    glEnable(GL_DEPTH_TEST);
}

void Canvas::initialize(bool bindOwnTexture)
{
    std::vector<glm::vec3> points;
    std::vector<GLfloat> glpoints;
    std::vector<GLuint> indices;
    std::vector<GLfloat> glTexCoords;

    //quad vertices
    points.emplace_back(-1, -1, 0); //left lower
    points.emplace_back(-1, 1, 0); //left upper
    points.emplace_back(1, 1, 0); //right upper
    points.emplace_back(1, -1, 0); //right lower

    //indices
    indices = {0, 2, 1, 0, 3, 2};

    //texture coordinates
    std::vector<glm::vec2> texCoords;
    texCoords.emplace_back(0, 1);
    texCoords.emplace_back(0, 0);
    texCoords.emplace_back(1, 0);
    texCoords.emplace_back(1, 1);


    ViewerUtil::convertToGL(points, glpoints);
    ViewerUtil::convertToGL(texCoords, glTexCoords);

    initializeBuffers(&glpoints, &indices, &glTexCoords);

    //bind own texture
    if (bindOwnTexture)
        bindTexture();
}

void Canvas::initializeBuffers(std::vector<GLfloat> *glPoints, std::vector<GLuint> *indices,std::vector<GLfloat> *texCoords)
{
    if (!m_buffers.empty()) deleteBuffers();

    // Must have data for points, indices, texture coordinates
    if (indices == nullptr || glPoints == nullptr || texCoords == nullptr)
    {
        return;
    }

    m_N = indices->size();

    GLuint posBuffer = 0, indexBuffer = 0, textCoordBuffer = 0;

    //index
    glGenBuffers(1, &indexBuffer);
    m_buffers.push_back(indexBuffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices->size() * sizeof(GLuint), indices->data(), GL_STATIC_DRAW);

    //points position
    glGenBuffers(1, &posBuffer);
    m_buffers.push_back(posBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glBufferData(GL_ARRAY_BUFFER, glPoints->size() * sizeof(GLfloat), glPoints->data(), GL_STATIC_DRAW);

    //texture coords.
    glGenBuffers(1, &textCoordBuffer);
    m_buffers.push_back(textCoordBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, textCoordBuffer);
    glBufferData(GL_ARRAY_BUFFER, texCoords->size() * sizeof(GLfloat), texCoords->data(), GL_STATIC_DRAW);

    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);

    //index
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);

    // Position
    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0); // Vertex position

    // Tex coords
    glBindBuffer(GL_ARRAY_BUFFER, textCoordBuffer);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(1); // Tex coord

    glBindVertexArray(0);
}

void Canvas::bindTexture()
{
    glGenTextures(1, &m_texture);
    glBindTexture(GL_TEXTURE_2D, m_texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, m_width, m_height, 0,GL_RGB, GL_UNSIGNED_BYTE, nullptr);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void Canvas::deleteBuffers()
{
    if (m_buffers.size() > 0)
    {
        glDeleteBuffers((GLsizei) m_buffers.size(), m_buffers.data());
        m_buffers.clear();
    }

    if (m_vao != 0)
    {
        glDeleteVertexArrays(1, &m_vao);
        m_vao = 0;
    }
}

//********************************************************  GL ELEMENTS ********************************************************

void GraphicPrimitive::initialize()
{
}

void GraphicPrimitive::loadPoints(const std::vector<glm::vec3> &points, const std::vector<glm::vec3> &pointsColor)
{
    std::vector<GLfloat> glPoints;
    std::vector<GLfloat> glPointsColor;

    ViewerUtil::convertToGL(points, glPoints);
    ViewerUtil::convertToGL(pointsColor, glPointsColor);
    initializeBuffers(&glPoints, &glPointsColor);
}

void GraphicPrimitive::loadPoints(const std::vector<glm::vec3> &points)
{
    std::vector<GLfloat> glPoints;
    ViewerUtil::convertToGL(points, glPoints);
    initializeBuffers(&glPoints);
}

void GraphicPrimitive::initializeBuffers(std::vector<GLfloat> *glPoints, std::vector<GLfloat> *glpointsColors)
{
    if (glPoints == nullptr || glpointsColors == nullptr)
        return;

    GLuint posBuffer = 0, colorBuffer = 0;
    int vtxPosAttributeIndex = 0;
    int vtxColorAttributeIndex = 1;
    m_N = glPoints->size();


    glGenBuffers(1, &posBuffer);
    m_buffers.push_back(posBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glBufferData(GL_ARRAY_BUFFER, glPoints->size() * sizeof(GLfloat), glPoints->data(), GL_STATIC_DRAW);

    glGenBuffers(1, &colorBuffer);
    m_buffers.push_back(colorBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, colorBuffer);
    glBufferData(GL_ARRAY_BUFFER, glpointsColors->size() * sizeof(GLfloat), glpointsColors->data(), GL_STATIC_DRAW);

    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);

    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glVertexAttribPointer(vtxPosAttributeIndex, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(vtxPosAttributeIndex); // Vertex position

    glBindBuffer(GL_ARRAY_BUFFER, colorBuffer);
    glVertexAttribPointer(vtxColorAttributeIndex, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(vtxColorAttributeIndex);

    glBindVertexArray(0);
}

void GraphicPrimitive::initializeBuffers(std::vector<GLfloat> *glPoints)
{
    if (glPoints == nullptr)
        return;

    GLuint posBuffer = 0, colorBuffer = 0;
    m_N = glPoints->size() / 3;

    glGenBuffers(1, &posBuffer);
    m_buffers.push_back(posBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glBufferData(GL_ARRAY_BUFFER, glPoints->size() * sizeof(GLfloat), glPoints->data(), GL_STATIC_DRAW);

    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);

    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0); // Vertex position

    glBindVertexArray(0);
}

void GraphicPrimitive::render() const
{
    if (m_vao != 0)
    {
        glBindVertexArray(m_vao);
        glDrawArrays(GL_LINES, 0, m_N);
        glBindVertexArray(0);
    }
}

void GraphicPrimitive::deleteBuffers()
{
    if (m_buffers.size() > 0)
    {
        glDeleteBuffers((GLsizei) m_buffers.size(), m_buffers.data());
        m_buffers.clear();
    }

    if (m_vao != 0)
    {
        glDeleteVertexArrays(1, &m_vao);
        m_vao = 0;
    }
}

void GraphicPrimitive::updateBuffer(const std::vector<GLfloat> *glPoints)
{
    if ((!glPoints) || (glPoints->size() <3))
        return;

    m_N = (int)(glPoints->size()/3);
    glBindVertexArray(m_vao);
    glBindBuffer(GL_ARRAY_BUFFER, m_buffers[0]);
    //orphan old storage (will clear and create a new one so doesnt stall cpu)
    glBufferData(GL_ARRAY_BUFFER, glPoints->size() * sizeof(GLfloat), nullptr, GL_STREAM_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0, glPoints->size()*sizeof(GLfloat), glPoints->data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
}

void GraphicPrimitive::updateBuffer(const std::vector<GLfloat> *glPoints,const std::vector<GLfloat> *glpointsColors)
{
    if ((!glPoints) || (!glpointsColors)) return;
    if ((glPoints->size() < 3) || (glpointsColors->size() < 3)) return;

    m_N = (int)(glPoints->size()/3);
    glBindBuffer(GL_ARRAY_BUFFER, m_buffers[0]);
    glBufferData(GL_ARRAY_BUFFER, glPoints->size() * sizeof(GLfloat), nullptr, GL_STREAM_DRAW);
    glBufferData(GL_ARRAY_BUFFER, glPoints->size() * sizeof(GLfloat), glPoints->data(), GL_DYNAMIC_DRAW);


    glBindBuffer(GL_ARRAY_BUFFER, m_buffers[1]);
    glBufferData(GL_ARRAY_BUFFER, glpointsColors->size() * sizeof(GLfloat), nullptr, GL_STREAM_DRAW);
    glBufferData(GL_ARRAY_BUFFER, glpointsColors->size() * sizeof(GLfloat), glpointsColors->data(), GL_DYNAMIC_DRAW);


    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);
}

void GraphicPrimitive::initializeEmptyBuffer()
{
    // Generate VAO
    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);

    // Generate VBO
    glGenBuffers(1, &m_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, m_vbo);


    // Initialize VBO with an empty buffer
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_STATIC_DRAW);

    // Set up vertex attributes (if needed)
    // For example, assuming points are 3D coordinates stored as floats:
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(float) * 3, nullptr);
    glEnableVertexAttribArray(0);

    // Unbind VAO and VBO
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    m_buffers.push_back(m_vbo);
}

void GraphicPrimitive::initializeBuffers(const std::vector<GLfloat> *points, const std::vector<GLuint> *indices)
{
    if (!m_buffers.empty()) deleteBuffers();

    m_N = points->size() / 2;
    int vtxAttributeIndex = 0;


    // Must have data for indices, points
    if (indices == nullptr || points == nullptr)
    {
        return;
    }


    GLuint indexBuf = 0, posBuf = 0, normBuf = 0, tcBuf = 0, tangentBuf = 0, vertexColorsBuf = 0;
    glGenBuffers(1, &indexBuf);
    m_buffers.push_back(indexBuf);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuf);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices->size() * sizeof(GLuint), indices->data(), GL_STATIC_DRAW);

    glGenBuffers(1, &posBuf);
    m_buffers.push_back(posBuf);
    glBindBuffer(GL_ARRAY_BUFFER, posBuf);
    glBufferData(GL_ARRAY_BUFFER, points->size() * sizeof(GLfloat), points->data(), GL_STATIC_DRAW);

    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuf);

    // Position
    glBindBuffer(GL_ARRAY_BUFFER, posBuf);
    glVertexAttribPointer(vtxAttributeIndex, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(vtxAttributeIndex); // Vertex position
    vtxAttributeIndex++;

    glBindVertexArray(0);
}

void AxisGizmo::initialize()
{
    std::vector<glm::vec3> points;
    points.push_back(glm::vec3(0, 0, 0));
    points.push_back(glm::vec3(-1, 0, 0));

    points.push_back(glm::vec3(0, 0, 0));
    points.push_back(glm::vec3(0, 1, 0));

    points.push_back(glm::vec3(0, 0, 0));
    points.push_back(glm::vec3(0, 0, 1));

    std::vector<glm::vec3> pointsColors;
    pointsColors.push_back(glm::vec3(1, 0, 0));
    pointsColors.push_back(glm::vec3(1, 0, 0));

    pointsColors.push_back(glm::vec3(0, 1, 0));
    pointsColors.push_back(glm::vec3(0, 1, 0));

    pointsColors.push_back(glm::vec3(0, 0, 1));
    pointsColors.push_back(glm::vec3(0, 0, 1));
    loadPoints(points, pointsColors);
}

void FrameGizmo::initialize()
{
    //update position and rotation matrix
    m_R[0] = m_pose[0];
    m_R[1] = m_pose[1];
    m_R[2] = m_pose[2];
    m_t = m_pose[3];


    std::vector<glm::vec3> points;
    //top
    points.push_back(glm::vec3(-0.5, 0.5, 0.5));
    points.push_back(glm::vec3(0.5, 0.5, 0.5));

    //right
    points.push_back(glm::vec3(0.5, 0.5, 0.5));
    points.push_back(glm::vec3(0.5, -0.5, 0.5));

    //bottom
    points.push_back(glm::vec3(0.5, -0.5, 0.5));
    points.push_back(glm::vec3(-0.5, -0.5, 0.5));

    //left
    points.push_back(glm::vec3(-0.5, -0.5, 0.5));
    points.push_back(glm::vec3(-0.5, 0.5, 0.5));

    //center
    points.push_back(glm::vec3(0.0, 0.0, 0.0));
    points.push_back(glm::vec3(-0.5, 0.5, 0.5));

    points.push_back(glm::vec3(0.0, 0.0, 0.0));
    points.push_back(glm::vec3(0.5, 0.5, 0.5));

    points.push_back(glm::vec3(0.0, 0.0, 0.0));
    points.push_back(glm::vec3(0.5, -0.5, 0.5));

    points.push_back(glm::vec3(0.0, 0.0, 0.0));
    points.push_back(glm::vec3(-0.5, -0.5, 0.5));


    loadPoints(points);
}

void FrameGizmo::setParentNode(FrameGizmo *frameGizmo)
{
    m_parent = frameGizmo;
}

void FrameGizmo::renderAxisGizmos() const
{
    m_axisGizmo.render();
}

void PathGizmo::updatePoints(const std::vector<glm::vec3> &points)
{
    m_N = points.size();
    std::vector<GLfloat> glPoints;
    ViewerUtil::convertToGL(points, glPoints);
    updateBuffer(&glPoints);
}

void PathGizmo::render() const
{
    GraphicPrimitive::render();
}

void Lines2D::updatePoints(const std::vector<glm::vec3> &points)
{
    m_N = points.size();
    std::vector<GLfloat> glPoints;
    ViewerUtil::convertToGL(points, glPoints);
    updateBuffer(&glPoints);
}

void Lines2D::render() const
{
    GraphicPrimitive::render();
}

void TrailGizmo::render() const
{
    if (m_vao == 0) return;

    glBindVertexArray(m_vao);
    glDrawArrays(GL_POINTS, 0, m_N);
    glBindVertexArray(0);
}

void PointCloud::render() const
{
    if (m_vao == 0) return;

    glBindVertexArray(m_vao);
    glDrawArrays(GL_POINTS, 0, m_N);
    glBindVertexArray(0);
}

void PointCloud::initializeEmptyBuffer()
{
    // Generate VAO
    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);

    // Generate VBO for positions
    GLuint posBuffer;
    glGenBuffers(1, &posBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_STATIC_DRAW); // Empty buffer for positions
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr); // Attribute 0: positions
    glEnableVertexAttribArray(0);

    // Generate VBO for colors
    GLuint colorBuffer;
    glGenBuffers(1, &colorBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, colorBuffer);
    glBufferData(GL_ARRAY_BUFFER, 0, nullptr, GL_STATIC_DRAW); // Empty buffer for colors
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 0, nullptr); // Attribute 1: colors
    glEnableVertexAttribArray(1);

    // Unbind VAO and buffers
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glBindVertexArray(0);

    // Store the buffer IDs
    m_buffers.push_back(posBuffer);
    m_buffers.push_back(colorBuffer);
}

//TODO: use single conversion for points and frames etc.
void PointCloud::updatePoints(const std::vector<glm::vec3> &points)
{
    std::vector<GLfloat> glPoints;
    ViewerUtil::convertToGL(points, glPoints);
    updateBuffer(&glPoints);
}

void PointCloud::updatePoints(const std::vector<glm::vec3> &points,const std::vector<glm::vec3> &pointsColor)
{
    std::vector<GLfloat> glPoints;
    std::vector<GLfloat> glpointsColors;

    ViewerUtil::convertToGL(points, glPoints);
    ViewerUtil::convertToGL(pointsColor, glpointsColors);
    updateBuffer(&glPoints,&glpointsColors);
}
GuiWindow::GuiWindow() : m_width(800), m_height(600), m_title("ImageSLAM")
{
    Logger::LogInfoIV("\n Viewer: Creating window:" + m_title);
    initializeWindow(EGL_NO_CONTEXT);
}

GuiWindow::GuiWindow(int x, int y, int width, int height, const std::string &title) : m_xOffset(x), m_yOffset(y), m_width(width), m_height(height), m_title(title)
{
    Logger::LogInfoIV("\n Viewer: Creating window:" + m_title);
    initializeWindow(EGL_NO_CONTEXT);
}

//hidden window
GuiWindow::GuiWindow(int x, int y, int width, int height, const std::string &title, bool hidden)
    : m_xOffset(x), m_yOffset(y), m_width(width), m_height(height), m_title(title), m_hidden(hidden)
{
    Logger::LogInfoIV("\n Viewer: Creating window:" + m_title);
    initializeWindow(EGL_NO_CONTEXT);
}
//Share resources between windows
GuiWindow::GuiWindow(int x, int y, int width, int height, const std::string &title, EGLContext otherContext, EGLDisplay otherDisplay, EGLConfig otherConfig)
    : m_xOffset(x), m_yOffset(y), m_width(width),m_height(height), m_title(title)
{
    Logger::LogInfoIV("\n Viewer: Creating window:" + m_title);
    initializeWindowShared(otherContext, otherDisplay, otherConfig);
}

GuiWindow::GuiWindow(int x, int y, int width, int height, const std::string &title, EGLContext otherContext,
    EGLDisplay otherDisplay, EGLConfig otherConfig, bool createNewContext)
    : m_xOffset(x), m_yOffset(y), m_width(width), m_height(height), m_title(title)  // <-- ADD THIS LINE!
{
    Logger::LogInfoIV("\n Viewer: Creating window:" + m_title);

    if (createNewContext)
    {
        // Old behavior - create a new shared context
        initializeWindowShared(otherContext, otherDisplay, otherConfig);
        m_ownsContext = true;
    }
    else
    {
        // NEW behavior - just create surface, reuse context
        initializeWindowSurfaceOnly(otherContext, otherDisplay, otherConfig);
        m_ownsContext = false;  // Don't destroy this context in cleanup!
    }
}
GuiWindow * GuiWindow::createSharedSurfaceWindow(int x, int y, int width, int height, const std::string &title,
    EGLContext existingContext, EGLDisplay existingDisplay, EGLConfig existingConfig)
{
    return new GuiWindow(x, y, width, height, title,
                        existingContext, existingDisplay, existingConfig,
                        false);
}

GuiWindow::~GuiWindow()
{
}

GuiWindow *GuiWindow::createWindow()
{
    return new GuiWindow();
}

GuiWindow *GuiWindow::createWindow(int x, int y, int width, int height, const std::string &title)
{
    return new GuiWindow(x, y, width, height, title);
}

GuiWindow *GuiWindow::createWindow(int x, int y, int width, int height, const std::string& title, bool hidden)
{
    return new GuiWindow(x, y, width, height, title, hidden);

}
//Share resources
GuiWindow *GuiWindow::createWindow(int x, int y, int width, int height, const std::string &title, EGLContext otherContext, EGLDisplay otherDisplay, EGLConfig otherConfig)
{
    return new GuiWindow(x, y, width, height, title, otherContext, otherDisplay, otherConfig);
}


bool GuiWindow::initializeWindowShared(EGLContext sharedContext, EGLDisplay sharedDisplay, EGLConfig sharedConfig)
{
    const EGLint configAttribs[] =
    {
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_NONE
    };

    EGLint contextAttribs[] = {
        EGL_CONTEXT_MAJOR_VERSION_KHR, 3,
        EGL_NONE
    };


    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        Logger::LogError("Unable to initialize SDL: " + std::string(SDL_GetError()));
        return false;
    } else
    {
        Logger::LogInfoI("Initialized SDL" + std::string(SDL_GetError()));
    }

    int displayIndex = 0;
    SDL_Rect displayBounds;
    if (SDL_GetDisplayBounds(displayIndex, &displayBounds) < 0)
    {
        Logger::LogError("Failed to get display bounds");
    }

    Uint32 flags = SDL_WINDOW_OPENGL;
    if (m_hidden) flags |= SDL_WINDOW_HIDDEN;
    m_window = SDL_CreateWindow(m_title.c_str(),
                                displayBounds.x + m_xOffset,
                                displayBounds.y + m_yOffset,
                                m_hidden ? 1 : m_width,
                                m_hidden ? 1 : m_height,
                                flags);
    if (m_window == NULL)
    {
        Logger::LogError("Unable to create window SDL: " + std::string(SDL_GetError()));
        SDL_Quit();
        return false;
    } else
    {
        Logger::LogInfoI("Created window SDL" + std::string(SDL_GetError()));
    }


    // ------------------------------------------------------------
    // Use the main window’s EGLDisplay and EGLConfig
    // ------------------------------------------------------------
    if (sharedDisplay != EGL_NO_DISPLAY)
        m_eglDisplay = sharedDisplay;
    else
        m_eglDisplay = eglGetDisplay(EGL_DEFAULT_DISPLAY);

    if (sharedConfig)
        m_eglConfig = sharedConfig;
    else {
        EGLint numConfigs;
        if (!eglChooseConfig(m_eglDisplay, configAttribs, &m_eglConfig, 1, &numConfigs))
        {
            EGLint error = eglGetError();
            const char *errorMessage = eglGetErrorString(error);
            Logger::LogError("Failed to choose EGL config" + std::string(errorMessage));
            SDL_DestroyWindow(m_window);
            SDL_Quit();
            return false;
        }
    }


    SDL_SysWMinfo sysInfo;
    SDL_VERSION(&sysInfo.version);
    SDL_GetWindowWMInfo(m_window, &sysInfo);


    if (!eglBindAPI(EGL_OPENGL_ES_API))
    {
        EGLint error = eglGetError();
        Logger::LogError("eglBindAPI(OpenGL ES) failed: " + std::to_string(error));
        return false;
    }

    // ------------------------------------------------------------
    // Create a new context sharing with the main one
    // ------------------------------------------------------------
    m_eglContext = eglCreateContext(m_eglDisplay, m_eglConfig, sharedContext, contextAttribs);
    if (m_eglContext == EGL_NO_CONTEXT)
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to create shared EGL context" + std::string(errorMessage));
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("Shared EGL context created ok " + std::string(errorMessage));
    }

    // ------------------------------------------------------------
    // Create window surface using the same display/config
    // ------------------------------------------------------------
    m_eglSurface = eglCreateWindowSurface(m_eglDisplay, m_eglConfig,
                                          (EGLNativeWindowType) sysInfo.info.x11.window, NULL);
    if (m_eglSurface == EGL_NO_SURFACE)
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to create EGL window surface" + std::string(errorMessage));
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("EGL window surface created ok " + std::string(errorMessage));
    }

    if (!eglMakeCurrent(m_eglDisplay, m_eglSurface, m_eglSurface, m_eglContext))
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to make shared EGL current" + std::string(errorMessage));
        eglDestroySurface(m_eglDisplay, m_eglSurface);
        eglDestroyContext(m_eglDisplay, m_eglContext);
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("Shared EGL made current ok " + std::string(errorMessage));
    }

    eglSwapInterval(m_eglDisplay, 0);

    if (!gladLoadGLES2Loader((GLADloadproc) eglGetProcAddress))
    {
        Logger::LogError("Failed to initialize GLAD");
    }

    setUICallBacks();

    return true;
}

bool GuiWindow::initializeWindowSurfaceOnly(EGLContext existingContext,
                                             EGLDisplay existingDisplay,
                                             EGLConfig existingConfig)
{
    // Initialize SDL window (same as before)
    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        Logger::LogError("Unable to initialize SDL: " + std::string(SDL_GetError()));
        return false;
    }

    int displayIndex = 0;
    SDL_Rect displayBounds;
    if (SDL_GetDisplayBounds(displayIndex, &displayBounds) < 0)
    {
        Logger::LogError("Failed to get display bounds");
    }

    Uint32 flags = SDL_WINDOW_OPENGL;
    if (m_hidden) flags |= SDL_WINDOW_HIDDEN;

    m_window = SDL_CreateWindow(m_title.c_str(),
                                displayBounds.x + m_xOffset,
                                displayBounds.y + m_yOffset,
                                m_hidden ? 1 : m_width,
                                m_hidden ? 1 : m_height,
                                flags);
    if (m_window == NULL)
    {
        Logger::LogError("Unable to create window SDL: " + std::string(SDL_GetError()));
        SDL_Quit();
        return false;
    }

    // REUSE existing display, config, and context
    m_eglDisplay = existingDisplay;
    m_eglConfig = existingConfig;
    m_eglContext = existingContext;  // REUSE, don't create new!

    // Get window info
    SDL_SysWMinfo sysInfo;
    SDL_VERSION(&sysInfo.version);
    SDL_GetWindowWMInfo(m_window, &sysInfo);

    // Create ONLY the surface (not a new context!)
    m_eglSurface = eglCreateWindowSurface(m_eglDisplay, m_eglConfig,
                                          (EGLNativeWindowType)sysInfo.info.x11.window,
                                          NULL);
    if (m_eglSurface == EGL_NO_SURFACE)
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to create EGL window surface: " + std::string(errorMessage));
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    }

    Logger::LogInfoI("EGL surface created (reusing existing context)");

    // Set callbacks
    setUICallBacks();

    return true;
}

bool GuiWindow::initializeWindow(EGLContext sharedContext)
{
    const EGLint configAttribs[] =
    {
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8,
        EGL_GREEN_SIZE, 8,
        EGL_BLUE_SIZE, 8,
        EGL_NONE
    };

    EGLint contextAttribs[] =
    {
        EGL_CONTEXT_MAJOR_VERSION_KHR, 3,
        EGL_NONE
    };


    if (SDL_Init(SDL_INIT_VIDEO) < 0)
    {
        Logger::LogError("Unable to initialize SDL: " + std::string(SDL_GetError()));
        return false;
    } else
    {
        Logger::LogInfoI("Initialized SDL" + std::string(SDL_GetError()));
    }

    int displayIndex = 0;
    SDL_Rect displayBounds;
    if (SDL_GetDisplayBounds(displayIndex, &displayBounds) < 0)
    {
        Logger::LogError("Failed to get display bounds");
    }

    Uint32 flags = SDL_WINDOW_OPENGL;
    if (m_hidden) flags |= SDL_WINDOW_HIDDEN;
    m_window = SDL_CreateWindow(m_title.c_str(),
                                displayBounds.x + m_xOffset,
                                displayBounds.y + m_yOffset,
                                m_hidden ? 1 : m_width,
                                m_hidden ? 1 : m_height,
                                flags);
    if (m_window == NULL)
    {
        Logger::LogError("Unable to create window SDL: " + std::string(SDL_GetError()));
        SDL_Quit();
        return false;
    } else
    {
        Logger::LogInfoI("Created window SDL" + std::string(SDL_GetError()));
    }


    m_eglDisplay = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (m_eglDisplay == EGL_NO_DISPLAY)
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to get EGL display" + std::string(errorMessage));
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("EGL display ok " + std::string(errorMessage));
    }

    if (!eglInitialize(m_eglDisplay, NULL, NULL))
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to initialize EGL" + std::string(errorMessage));
        eglTerminate(m_eglDisplay);
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("EGL initialized ok " + std::string(errorMessage));
    }


    EGLint numConfigs;
    if (!eglChooseConfig(m_eglDisplay, configAttribs, &m_eglConfig, 1, &numConfigs))
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to choose EGL config" + std::string(errorMessage));
        eglTerminate(m_eglDisplay);
        SDL_DestroyWindow(m_window);
        SDL_Quit;
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("EGL config chosen ok " + std::string(errorMessage));
    }


    SDL_SysWMinfo sysInfo;
    SDL_VERSION(&sysInfo.version); // Set SDL version
    SDL_GetWindowWMInfo(m_window, &sysInfo);

    if (!eglBindAPI(EGL_OPENGL_ES_API))
    {
        EGLint error = eglGetError();
        Logger::LogError("eglBindAPI(OpenGL ES) failed: " + std::to_string(error));
        return false;
    }


    m_eglContext = eglCreateContext(m_eglDisplay, m_eglConfig, sharedContext, contextAttribs);
    if (m_eglContext == EGL_NO_CONTEXT)
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to create EGL context" + std::string(errorMessage));
        eglTerminate(m_eglDisplay);
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("EGL context created ok " + std::string(errorMessage));
    }
    m_eglSurface = eglCreateWindowSurface(m_eglDisplay, m_eglConfig, (EGLNativeWindowType) sysInfo.info.x11.window,
                                          NULL);
    //m_eglSurface = eglCreateWindowSurface(m_eglDisplay, m_eglConfig,reinterpret_cast<EGLNativeWindowType>(m_window), NULL);
    if (m_eglSurface == EGL_NO_SURFACE)
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to create EGL window surface" + std::string(errorMessage));
        eglTerminate(m_eglDisplay);
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("EGL window surface created ok " + std::string(errorMessage));
    }

    if (!eglMakeCurrent(m_eglDisplay, m_eglSurface, m_eglSurface, m_eglContext))
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogError("Failed to make EGL current" + std::string(errorMessage));
        eglDestroySurface(m_eglDisplay, m_eglSurface);
        eglDestroyContext(m_eglDisplay, m_eglContext);
        eglTerminate(m_eglDisplay);
        SDL_DestroyWindow(m_window);
        SDL_Quit();
        return false;
    } else
    {
        EGLint error = eglGetError();
        const char *errorMessage = eglGetErrorString(error);
        Logger::LogInfoI("EGL made current ok " + std::string(errorMessage));
    }

    eglSwapInterval(m_eglDisplay, 0);
    //eglSwapInterval(m_eglDisplay, 1);

    if (!gladLoadGLES2Loader((GLADloadproc) eglGetProcAddress))
    {
        Logger::LogError("Failed to initialize GLAD");
    }

    setUICallBacks();



    return true;
}



void GuiWindow::setUICallBacks()
{
    //if using EGL + SDL
#ifndef USE_EGL_SDL
    //else using GLFW
	glfwSetMouseButtonCallback(m_windowGLFW, [](GLFWwindow* window, int button, int action, int mods)
	{
			WindowData& data = *(WindowData*)glfwGetWindowUserPointer(window);
			MouseButtonPressedUIEvent event((float)0, (float)0);
			data.eventCallBack(event);

	});


	glfwSetCursorPosCallback(m_windowGLFW, [](GLFWwindow* window, double xPos, double yPos)
	{

		WindowData& data = *(WindowData*)glfwGetWindowUserPointer(window);

		MouseMovedUIEvent event((float)xPos, (float)yPos);
		data.eventCallBack(event);


		//// (1) ALWAYS forward mouse data to ImGui! This is automatic with default backends. With your own backend:
		//ImGuiIO& io = ImGui::GetIO();
		////io.AddMouseButtonEvent(button, down);
		//io.AddMousePosEvent(xPos, yPos);

		//// (2) ONLY forward mouse data to your underlying app/game.
		//if (!io.WantCaptureMouse)
		//{
		//	WindowData& data = *(WindowData*)glfwGetWindowUserPointer(GuiWindow);

		//	MouseMovedUIEvent event((float)xPos, (float)yPos);
		//	data.eventCallBackFunction(event);
		//}

	});

	glfwSetWindowSizeCallback(m_windowGLFW, [](GLFWwindow* window, int width, int height)
	{
		WindowData& data = *(WindowData*)glfwGetWindowUserPointer(window);

		WindowResizeUIEvent event(width, height);
		data.eventCallBack(event);
	});

	glfwSetWindowCloseCallback(m_windowGLFW, [](GLFWwindow* window)
	{
		WindowData& data = *(WindowData*)glfwGetWindowUserPointer(window);
		WindowCloseUIEvent event;
		data.eventCallBack(event);
	});

	glfwSetKeyCallback(m_windowGLFW, [](GLFWwindow* window, int key, int scancode, int action, int mods)
	{
		WindowData& data = *(WindowData*)glfwGetWindowUserPointer(window);

		switch (action)
		{
			case GLFW_PRESS:
			{
				KeyPressUIEvent event(key,0);
				data.eventCallBack(event);
				break;
			}
			case GLFW_RELEASE:
			{
				KeyReleaseUIEvent event(key,2);
				data.eventCallBack(event);
				break;
			}
			case GLFW_REPEAT:
			{
				KeyPressUIEvent event(key, 1);
				data.eventCallBack(event);
				break;
			}
		}
	});

	//glfwSetCharCallback(m_windowGLFW, [](GLFWwindow* GuiWindow, unsigned int keycode)
	//{
	//	WindowData& data = *(WindowData*)glfwGetWindowUserPointer(GuiWindow);

	//	KeyTypedEvent event(keycode);
	//	data.eventCallback(event);
	//});

	//glfwSetMouseButtonCallback(m_windowGLFW, [](GLFWwindow* GuiWindow, int button, int action, int mods)
	//{
	//	WindowData& data = *(WindowData*)glfwGetWindowUserPointer(GuiWindow);

	//	switch (action)
	//	{
	//	case GLFW_PRESS:
	//	{
	//		MouseButtonPressedEvent event(button);
	//		data.EventCallback(event);
	//		break;
	//	}
	//	case GLFW_RELEASE:
	//	{
	//		MouseButtonReleasedEvent event(button);
	//		data.EventCallback(event);
	//		break;
	//	}
	//	}
	//});

	//glfwSetScrollCallback(m_windowGLFW, [](GLFWwindow* GuiWindow, double xOffset, double yOffset)
	//{
	//	WindowData& data = *(WindowData*)glfwGetWindowUserPointer(GuiWindow);

	//	MouseScrolledEvent event((float)xOffset, (float)yOffset);
	//	data.EventCallback(event);
	//});
#endif
}

void GuiWindow::onUpdateWindow()
{
#ifdef USE_EGL_SDL
    eglSwapBuffers(m_eglDisplay, m_eglSurface);
#else
	glfwSwapBuffers(m_windowGLFW);
#endif
}

void GuiWindow::printVersions()
{
    const GLubyte *renderer = glGetString(GL_RENDERER);
    const GLubyte *vendor = glGetString(GL_VENDOR);
    const GLubyte *version = glGetString(GL_VERSION);
    const GLubyte *glslVersion = glGetString(GL_SHADING_LANGUAGE_VERSION);

    GLint major, minor;
#ifdef GL_MAJOR_VERSION
    glGetIntegerv(GL_MAJOR_VERSION, &major);
    glGetIntegerv(GL_MINOR_VERSION, &minor);
#else
    // Parse version string for OpenGL ES 2.0
if (version) {
    sscanf(reinterpret_cast<const char *>(version), "OpenGL ES %d.%d", &major, &minor);
}
#endif

    printf("\n");
    printf("GL Vendor              : %s\n", vendor);
    printf("GL Renderer            : %s\n", renderer);
    printf("GL Version (string)    : %s\n", version);
    printf("GL Version (integer) : %d.%d\n", major, minor);
    printf("GLSL Version           : %s\n", glslVersion);


    //query for supported extensions of the current OpenGL implementation
    bool logExtensions = false;
    if (logExtensions)

    {
        GLint nExtensions = 0;
#ifdef GL_NUM_EXTENSIONS
        glGetIntegerv(GL_NUM_EXTENSIONS, &nExtensions);
        for (int i = 0; i < nExtensions; i++)
        {
            printf("%s\n", glGetStringi(GL_EXTENSIONS, i));
        }
#else
        const char *extensions = reinterpret_cast<const char *>(glGetString(GL_EXTENSIONS));
    if (extensions) {
        printf("%s\n", extensions);
    }
#endif
    }

    printf("\n");
}

void GuiWindow::exit()
{
    cleanup();
}

void GuiWindow::cleanup()
{
#ifdef USE_EGL_SDL
    if (m_eglDisplay != EGL_NO_DISPLAY)
    {
        eglMakeCurrent(m_eglDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);

        // Only destroy context if we own it!
        if (m_ownsContext && m_eglContext != EGL_NO_CONTEXT)
        {
            eglDestroyContext(m_eglDisplay, m_eglContext);
            m_eglContext = EGL_NO_CONTEXT;
        }

        if (m_eglSurface != EGL_NO_SURFACE)
        {
            eglDestroySurface(m_eglDisplay, m_eglSurface);
            m_eglSurface = EGL_NO_SURFACE;
        }

        // Only terminate if we own the context (i.e., this is the main window)
        if (m_ownsContext)
        {
            eglTerminate(m_eglDisplay);
            m_eglDisplay = EGL_NO_DISPLAY;
        }
    }

    if (m_window != nullptr)
    {
        SDL_DestroyWindow(m_window);
        m_window = nullptr;
        SDL_Quit();
    }
#else
    // GLFW cleanup...
#endif
}

void TextRenderer::render() const
{
    if (m_vao == 0 || m_texture == 0 || m_N == 0) return;

    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glBindVertexArray(m_vao);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, m_texture);
    glDrawElements(GL_TRIANGLES, m_N, GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);

    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
}

void TextRenderer::updateText(const std::string &text)
{
    m_text = text;

    std::vector<GLfloat> glpoints;
    std::vector<GLuint> indices;
    std::vector<GLfloat> glTexCoords;

    buildTextGeometry(glpoints, indices, glTexCoords);
    m_N = indices.size();

    if (m_buffers.size() < 3)
    {
        initializeBuffers(&glpoints, &indices, &glTexCoords);
        return;
    }

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, m_buffers[0]);
    if (!indices.empty())
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, indices.size() * sizeof(GLuint), indices.data());

    glBindBuffer(GL_ARRAY_BUFFER, m_buffers[1]);
    if (!glpoints.empty())
        glBufferSubData(GL_ARRAY_BUFFER, 0, glpoints.size() * sizeof(GLfloat), glpoints.data());

    glBindBuffer(GL_ARRAY_BUFFER, m_buffers[2]);
    if (!glTexCoords.empty())
        glBufferSubData(GL_ARRAY_BUFFER, 0, glTexCoords.size() * sizeof(GLfloat), glTexCoords.data());
}

void TextRenderer::initialize()
{
    deleteBuffers();
    deleteTexture();

    const std::vector<std::string> fontAtlasPaths = {
        "include/Font_atlas.png",
        "../include/Font_atlas.png",
        "../../include/Font_atlas.png",
        "Font_atlas.png"
    };

    for (const std::string &path : fontAtlasPaths)
    {
        m_image = cv::imread(path, cv::IMREAD_UNCHANGED);
        if (!m_image.empty())
            break;
    }

    if (m_image.empty())
    {
        Logger::LogError("TextRenderer: Failed to load Font_atlas.png.");
        return;
    }

    if (m_image.channels() == 4)
        cv::cvtColor(m_image, m_image, cv::COLOR_BGRA2RGBA);
    else if (m_image.channels() == 3)
        cv::cvtColor(m_image, m_image, cv::COLOR_BGR2RGBA);
    else if (m_image.channels() == 1)
        cv::cvtColor(m_image, m_image, cv::COLOR_GRAY2RGBA);

    //bind own texture
    bindTexture();

    std::vector<GLfloat> glpoints;
    std::vector<GLuint> indices;
    std::vector<GLfloat> glTexCoords;

    buildTextGeometry(glpoints, indices, glTexCoords);
    initializeBuffers(&glpoints, &indices, &glTexCoords);
}

void TextRenderer::buildTextGeometry(std::vector<GLfloat> &glPoints, std::vector<GLuint> &indices, std::vector<GLfloat> &texCoords) const
{
    glPoints.clear();
    indices.clear();
    texCoords.clear();

    constexpr float glyphW = 8.0f;
    constexpr float glyphH = 8.0f;
    constexpr float atlasW = 128.0f;
    constexpr float atlasH = 64.0f;

    if (m_width <= 0 || m_height <= 0)
        return;

    const size_t textLength = m_text.length();
    uint32_t count = textLength < m_maxLength ? static_cast<uint32_t>(textLength) : m_maxLength;
    const uint32_t charsPerLine = static_cast<uint32_t>(m_width / glyphW);
    if (charsPerLine == 0)
        return;
    if (count > charsPerLine)
        count = charsPerLine;

    const float invWidth = 1.0f / static_cast<float>(m_width);
    const float invHeight = 1.0f / static_cast<float>(m_height);

    for (uint32_t i = 0; i < count; i++)
    {
        const int c = static_cast<unsigned char>(m_text[i]);

        int index = c - 32;
        if (index < 0 || index >= 128)
            index = '?' - 32;

        int col = index % 16;
        int row = index / 16;

        float u0 = static_cast<float>(col) * glyphW / atlasW;
        float u1 = static_cast<float>(col + 1) * glyphW / atlasW;
        float v0 = static_cast<float>(row) * glyphH / atlasH;
        float v1 = static_cast<float>(row + 1) * glyphH / atlasH;

        const float x0 = 16 + static_cast<float>(i) * glyphW;
        const float x1 = x0 + glyphW;
        const float y0 = 16 + 0.0f;
        const float y1 = y0 + glyphH;

        const float tU0 = -1.0f + 2.0f * x0 * invWidth;
        const float tU1 = -1.0f + 2.0f * x1 * invWidth;
        const float tV0 = 1.0f - 2.0f * y1 * invHeight;
        const float tV1 = 1.0f - 2.0f * y0 * invHeight;

        //quad vertices
        glPoints.push_back(tU0);
        glPoints.push_back(tV0);
        glPoints.push_back(0);
        glPoints.push_back(tU0);
        glPoints.push_back(tV1);
        glPoints.push_back(0);
        glPoints.push_back(tU1);
        glPoints.push_back(tV1);
        glPoints.push_back(0);
        glPoints.push_back(tU1);
        glPoints.push_back(tV0);
        glPoints.push_back(0);

        //indices
        const GLuint base = i * 4;
        indices.push_back(base + 0);
        indices.push_back(base + 2);
        indices.push_back(base + 1);
        indices.push_back(base + 0);
        indices.push_back(base + 3);
        indices.push_back(base + 2);

        //texture coordinates
        texCoords.push_back(u0);
        texCoords.push_back(v1);
        texCoords.push_back(u0);
        texCoords.push_back(v0);
        texCoords.push_back(u1);
        texCoords.push_back(v0);
        texCoords.push_back(u1);
        texCoords.push_back(v1);

    }
}

void TextRenderer::bindTexture()
{
    if (m_image.empty())
        return;

    deleteTexture();

    glGenTextures(1, &m_texture);
    glBindTexture(GL_TEXTURE_2D, m_texture);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, m_image.cols, m_image.rows, 0, GL_RGBA, GL_UNSIGNED_BYTE, m_image.data);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void TextRenderer::initializeBuffers(std::vector<GLfloat> *glPoints, std::vector<GLuint> *indices,
    std::vector<GLfloat> *texCoords)
{
    if (!m_buffers.empty()) deleteBuffers();

    if (indices == nullptr || glPoints == nullptr || texCoords == nullptr)
        return;

    m_N = indices->size();

    const GLsizeiptr maxPointBytes = static_cast<GLsizeiptr>(m_maxLength) * 4 * 3 * sizeof(GLfloat);
    const GLsizeiptr maxIndexBytes = static_cast<GLsizeiptr>(m_maxLength) * 6 * sizeof(GLuint);
    const GLsizeiptr maxTexCoordBytes = static_cast<GLsizeiptr>(m_maxLength) * 4 * 2 * sizeof(GLfloat);

    GLuint posBuffer = 0, indexBuffer = 0, texCoordBuffer = 0;

    glGenBuffers(1, &indexBuffer);
    m_buffers.push_back(indexBuffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, maxIndexBytes, nullptr, GL_DYNAMIC_DRAW);
    if (!indices->empty())
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, indices->size() * sizeof(GLuint), indices->data());

    glGenBuffers(1, &posBuffer);
    m_buffers.push_back(posBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glBufferData(GL_ARRAY_BUFFER, maxPointBytes, nullptr, GL_DYNAMIC_DRAW);
    if (!glPoints->empty())
        glBufferSubData(GL_ARRAY_BUFFER, 0, glPoints->size() * sizeof(GLfloat), glPoints->data());

    glGenBuffers(1, &texCoordBuffer);
    m_buffers.push_back(texCoordBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, texCoordBuffer);
    glBufferData(GL_ARRAY_BUFFER, maxTexCoordBytes, nullptr, GL_DYNAMIC_DRAW);
    if (!texCoords->empty())
        glBufferSubData(GL_ARRAY_BUFFER, 0, texCoords->size() * sizeof(GLfloat), texCoords->data());

    glGenVertexArrays(1, &m_vao);
    glBindVertexArray(m_vao);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);

    glBindBuffer(GL_ARRAY_BUFFER, posBuffer);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(0);

    glBindBuffer(GL_ARRAY_BUFFER, texCoordBuffer);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 0, 0);
    glEnableVertexAttribArray(1);

    glBindVertexArray(0);
}

void TextRenderer::deleteBuffers()
{
    if (!m_buffers.empty())
    {
        glDeleteBuffers(static_cast<GLsizei>(m_buffers.size()), m_buffers.data());
        m_buffers.clear();
    }

    if (m_vao != 0)
    {
        glDeleteVertexArrays(1, &m_vao);
        m_vao = 0;
    }

    m_N = 0;
}

void TextRenderer::deleteTexture()
{
    if (m_texture != 0)
    {
        glDeleteTextures(1, &m_texture);
        m_texture = 0;
    }
}
