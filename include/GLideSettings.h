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

#pragma once
#ifndef GPU_ENGINE_SETTINGS
#define GPU_ENGINE_SETTINGS

#include <vector>
#include <string>
#include <glm/glm.hpp>

struct GLideSettings
{
    GLideSettings& operator=(const GLideSettings& other)
	{
		if (this != &other)
		{
            GlideEngineParams    = other.GlideEngineParams;
            GlideEngineParams    = other.GlideEngineParams;
			directTrackParams = other.directTrackParams;
		}
		return *this;
	}

	struct GLideEngineParams
    {
	    int render{0};
	    int render2D{0};
		int renderGrid{0};
		int maxCamFramesRender{1000};
		int renderFireFrames{0};

		int logGPUTiming{0};

    	int mainWindowWidth{640};
    	int mainWindowHeight{480};

    	int sideWindowWidth{320};
    	int sideWindowHeight{240};

    	float scaleFactor{1.0f};
    	int cameraFollow{false};
    	float followDistance{1.0f};
    	float followHeight{1.0f};

    	float gridMainSize{10.0};
    	float gridSecSize{1.0};
    	float gridHeight{0.0};


    	float fov{90.0f};
    	float far{1000.0f};
    	float near{1.0f};
    	float camMoveFactor{1.0f};

    	float featuresMaxDepth{10.0f};
    	std::string windowFramesTitle {"GLidE-SLAM: GL Accelerated Indirect Direct Embedded SLAM"};
    	std::string windowMapTitle {"GLidE-SLAM: 3D Map"};

    	//gl elements default color set to black
    	glm::vec3 bgColor					{ 0.0f,0.0f,0.0f };
    	glm::vec3 currentKeyFrameColor				{ 0.0f,0.0f,0.0f };
    	glm::vec3 allKeyFrameColor					{ 0.0f,0.0f,0.0f };
    	glm::vec3 tweenFrameDirectColor				{ 0.0f,0.0f,0.0f };
    	glm::vec3 tweenFrameColor					{ 0.0f,0.0f,0.0f };
    	glm::vec3 mapPointsColor					{ 0.0f,0.0f,0.0f };
    	glm::vec3 mapPointsRefColor					{ 0.0f,0.0f,0.0f };
    	glm::vec3 featureLinesColor					{0.0f,0.0f,0.0f};
    	glm::vec3 gridMainColor						{0.0f,0.0f,0.0f};
    	glm::vec3 gridSecColor						{0.0f,0.0f,0.0f};

        float camFov{ 0.0f };
        glm::vec3 camPos   { 0.0f,0.0f,0.0f };
        glm::vec3 camRight { 1.0f,0.0f,0.0f };
        glm::vec3 camUp    { 0.0f,1.0f,0.0f };
        glm::vec3 camTarget{ 0.0f,0.0f,1.0f };
    }GlideEngineParams;

	struct DirectTrackingParams
	{
		int width{640};
		int height{480};

		float fx{535.4};
		float fy{539.2};
		float cx{320.1};
		float cy{247.6};

		float k1{0.0f};
		float k2{0.0f};
		float p1{0.0f};
		float p2{0.0f};
		float k3{0.0f};

		float maxBadChi2{1e-5f};
		float maxDegradedChi2{1e-5f};
		float gradEnergyMin{1e-5f};
		int maxWarmup{5};
		int useUndistort{0};
		int maxRecoveryFrames{1};
		int maxFramesDirect{0};

		int nLevels{6};
		int patchSize{7};
		int maxIterations{5};
		float scaleFactor{1.2f};

		int maxPoints{1024};
		int enableAlign{0};
		int searchRadius{3};
		float huberK{0.08f};
		float epsNorm{0.0001f};
		int minPoints{10};
		int mMaxDivCount{3};

		std::vector<float> searchThreshold {0.012f, 0.018f, 0.025f, 0.035f, 0.035f, 0.035f, 0.035f, 0.035f};
		std::vector<float> rejectThreshold {0.025f, 0.035f, 0.050f, 0.070f, 0.090f, 0.110f, 0.110f, 0.110f};
		std::vector<float> maxShift{1.5f,   2.0f,   2.5f,   3.0f,   3.0f,   3.0f,   3.0f,   3.0f};


	}directTrackParams;

};

#endif // !GPU_ENGINE_SETTINGS
