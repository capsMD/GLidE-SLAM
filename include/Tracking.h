/**
* This file is part of ORB-SLAM2.
*
* Copyright (C) 2014-2016 Raúl Mur-Artal <raulmur at unizar dot es> (University of Zaragoza)
* For more information see <https://github.com/raulmur/ORB_SLAM2>
*
* ORB-SLAM2 is free software: you can redistribute it and/or modify
* it under the terms of the GNU General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* ORB-SLAM2 is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU General Public License
* along with ORB-SLAM2. If not, see <http://www.gnu.org/licenses/>.
*
* GLidE-SLAM modifications (last recorded change: 2026-10-19).
* Copyright (C) 2025-2026 Carlos Pinheiro / University of Konstanz
*/


#ifndef TRACKING_H
#define TRACKING_H

#include<opencv2/core/core.hpp>
#include<opencv2/features2d/features2d.hpp>

#include"GLideEngine.h"
#include"Map.h"
#include"LocalMapping.h"
#include"LoopClosing.h"
#include"Frame.h"
#include "ORBVocabulary.h"
#include"KeyFrameDatabase.h"
#include"ORBextractor.h"
#include "Initializer.h"
#include "System.h"
#include "MotionModel.h"
#include "TrackType.h"

#include <mutex>
class GLideEngine;
class GLideSettings;

namespace ORB_SLAM2
{

class FrameDrawer;
class Map;
class LocalMapping;
class LoopClosing;
class System;

class Tracking
{  

public:
    Tracking(System* pSys, ORBVocabulary* pVoc,
        Map* pMap,
        KeyFrameDatabase* pKFDB,
        const string &strSettingPath,
        const int sensor,
        RunTimeStats* runTimeStats);
    cv::Mat GrabImageMonocular(const cv::Mat &im, const double &timestamp);

    void SetLocalMapper(LocalMapping* pLocalMapper);
    void SetLoopClosing(LoopClosing* pLoopClosing);
    void SetViewer(GLideEngine* pViewer);

    // Load new settings
    // The focal lenght should be similar or scale prediction will fail when projecting points
    // TODO: Modify MapPoint::PredictScale to take into account focal lenght
    void ChangeCalibration(const string &strSettingPath);

    // Use this function if you have deactivated local mapping and you only want to localize the camera.
    void InformOnlyTracking(const bool &flag);


public:

    // Tracking states
    enum eTrackingState{
        SYSTEM_NOT_READY=-1,
        NO_IMAGES_YET=0,
        NOT_INITIALIZED=1,
        OK=2,
        LOST=3
    };

    eTrackingState mState;
    eTrackingState mLastProcessedState;

    // Input sensor
    int mSensor;

    // Current Frame
    Frame mCurrentFrame;
    cv::Mat mImGray;

    FrameDirect mCurrentDirectFrame;

    // Initialization Variables (Monocular)
    std::vector<int> mvIniLastMatches;
    std::vector<int> mvIniMatches;
    std::vector<cv::Point2f> mvbPrevMatched;
    std::vector<cv::Point3f> mvIniP3D;
    Frame mInitialFrame;

    // Lists used to recover the full camera trajectory at the end of the execution.
    // Basically we store the reference keyframe for each frame and its relative transformation
    list<cv::Mat> mlRelativeFramePoses;
    list<KeyFrame*> mlpReferences;
    list<double> mlFrameTimes;
    list<bool> mlbLost;

    // True if local mapping is deactivated and we are performing only localization
    bool mbOnlyTracking;

    void Reset();
    void SetGLidEParams(GLideSettings *gLideSettings);


    TrackSample mTrackSample;

protected:

    // Main tracking function. It is independent of the input sensor.
    void Track();

    // Map initialization for stereo and RGB-D
    void StereoInitialization();

    // Map initialization for monocular
    void MonocularInitialization();
    void CreateInitialMapMonocular();

    void CheckReplacedInLastFrame();
    bool TrackReferenceKeyFrame();
    void UpdateLastFrame();
    bool TrackWithMotionModel();

    bool Relocalization();

    void UpdateLocalMap();
    void UpdateLocalPoints();
    void UpdateLocalKeyFrames();

    bool TrackLocalMap();
    void SearchLocalPoints();

    bool NeedNewKeyFrame();
    void CreateNewKeyFrame();

    bool SwitchToIndirect(float chi2);
    bool updateDirectReference();
    bool IsGoodForDirectTracking(MapPoint* pMP, size_t frameIdx) const;
    void updateMotion();

    //void updateMotion(uint32_t frameID);
    void checkResidual(float dt, const cv::Mat& pose, float zRef);
    void LogFrameType(int frameID, bool isDirect, float chi2, double timestamp);

    // In case of performing only localization, this flag is true when there are no matches to
    // points in the map. Still tracking will continue if there are enough matches with temporal points.
    // In that case we are doing visual odometry. The system will try to do relocalization to recover
    // "zero-drift" localization to the map.
    bool mbVO;

    //Other Thread Pointers
    LocalMapping* mpLocalMapper;
    LoopClosing* mpLoopClosing;

    //ORB
    ORBextractor* mpORBextractorLeft, *mpORBextractorRight;
    ORBextractor* mpIniORBextractor;

    //BoW
    ORBVocabulary* mpORBVocabulary;
    KeyFrameDatabase* mpKeyFrameDB;

    // Initalization (only for monocular)
    Initializer* mpInitializer;

    //Local Map
    KeyFrame* mpReferenceKF;
    std::vector<KeyFrame*> mvpLocalKeyFrames;
    std::vector<MapPoint*> mvpLocalMapPoints;



    // System
    System* mpSystem;
    


    //Map
    Map* mpMap;

    //Calibration matrix
    cv::Mat mK;
    cv::Mat mDistortionCoef;
    float mbf;

    //New KeyFrame rules (according to fps)
    int mMinFrames;
    int mMaxFrames;


    // Threshold close/far points
    // Points seen as close by the stereo/RGBD sensor are considered reliable
    // and inserted from just one frame. Far points requiere a match in two keyframes.
    float mThDepth;

    // For RGB-D inputs only. For some datasets (e.g. TUM) the depthmap values are scaled.
    float mDepthMapFactor;

    //Current matches in frame
    int mnMatchesInliers;

    //Last Frame, KeyFrame and Relocalisation Info
    KeyFrame* mpLastKeyFrame;
    Frame mLastFrame;
    unsigned int mnLastKeyFrameId;
    unsigned int mnLastRelocFrameId;

    //Motion Model
    cv::Mat mVelocity;

    //Color order (true RGB, false BGR, ignored if grayscale)
    bool mbRGB;

    list<MapPoint*> mlpTemporalPoints;

    int mCoolDownInit{15};
    int mCoolDownInitCounter{0};

    //******************************* GlidE***********************************
    GLideSettings *mgLideSettings{nullptr};

    enum GLidEStates
    {
        WARMUP=0,
        DIRECT_TRACK=1,
        RECOVER=2,
    };

    GLidEStates mGLidEState{GLidEStates::WARMUP};

    //Drawer
    GLideEngine* mpGLideEngine;

    bool mRender{false};

    float mMaxBadChi2{0.0f};
    float mMaxDegradedChi2{0.0f};

    int mnWarmUpFrames{10};
    double mCurrentTimestamp{0.0};

    FrameDirect mLastDirectFrame;
    std::vector<cv::Mat> mLastGoodFrames;
    uint32_t mpPrevDirectRefID{0};
    cv::Mat mVelocityDirect;

    bool mbUseDirectTracking{false};
    bool mbDirectTrackOk{false};

    bool mbRecoveryDirectTracking{false};
    uint32_t mRecoveryFrameNumber{0};
    uint32_t mMaxRecoveryFrames{1};
    uint32_t mMaxFramesDirect{0};

    float mLastDirectChi2{0.0f};
    int mLastDirectN{0};

    int mWidth{640};
    int mHeight{480};
    float mFx{0.0f};
    float mFy{0.0f};
    float mCx{0.0f};
    float mCy{0.0f};

    uint32_t mnCurrentFrameID{0};
    double mPreviousTimestamp{0.0};
    double mdt;
    MotionModel mMotionModel;

    bool m_logStuff{false};
    RunTimeStats* mpRunTimeStats{nullptr};
};

} //namespace ORB_SLAM

#endif // TRACKING_H
