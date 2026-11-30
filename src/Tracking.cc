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
* GLidE-SLAM modifications (last recorded change: 2026-09-24).
* Copyright (C) 2025-2026 Carlos Pinheiro / University of Konstanz
*/

#include <unistd.h>

#include "Tracking.h"

#include<opencv2/core/core.hpp>
#include<opencv2/features2d/features2d.hpp>

#include"ORBmatcher.h"
//#include"FrameDrawer.h"
#include"Converter.h"
#include"Map.h"
#include"Initializer.h"

#include"Optimizer.h"
#include"PnPsolver.h"

#include "ImageHandler.h"
#include "GLideUtils.h"
#include<algorithm>
#include<iostream>

#include<mutex>


using namespace std;

#if GLIDE_DEBUG_DIRECT_TRACKING
static std::string trackingMatDebugInfo(const cv::Mat& mat)
{
    if (mat.empty())
        return "empty";

    return std::to_string(mat.cols) + "x" + std::to_string(mat.rows) +
           " type=" + std::to_string(mat.type()) +
           " channels=" + std::to_string(mat.channels()) +
           " continuous=" + std::to_string(mat.isContinuous());
}
#endif

namespace ORB_SLAM2
{
    Tracking::Tracking(System *pSys, ORBVocabulary *pVoc, Map *pMap, KeyFrameDatabase *pKFDB,
                       const string &strSettingPath, const int sensor, RunTimeStats* runTimeStats)
    : mState(NO_IMAGES_YET), mSensor(sensor),
    mbOnlyTracking(false), mbVO(false),
    mpORBVocabulary(pVoc),
    mpKeyFrameDB(pKFDB),
    mpInitializer(static_cast<Initializer *>(NULL)),
    mpSystem(pSys), mpGLideEngine(NULL),
    mpMap(pMap), mnLastRelocFrameId(0),
    mpRunTimeStats(runTimeStats)
    {
        // Load camera parameters from settings file

        cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);
        int w = fSettings["Camera.width"];
        int h = fSettings["Camera.height"];
        mWidth = w;
        mHeight = h;
        float fx = fSettings["Camera.fx"];
        float fy = fSettings["Camera.fy"];
        float cx = fSettings["Camera.cx"];
        float cy = fSettings["Camera.cy"];

        cv::Mat K = cv::Mat::eye(3, 3,CV_32F);
        K.at<float>(0, 0) = fx;
        K.at<float>(1, 1) = fy;
        K.at<float>(0, 2) = cx;
        K.at<float>(1, 2) = cy;
        K.copyTo(mK);

        mFx = fx;
        mFy = fy;
        mCx = cx;
        mCy = cy;

        cv::Mat DistCoef(4, 1,CV_32F);
        DistCoef.at<float>(0) = fSettings["Camera.k1"];
        DistCoef.at<float>(1) = fSettings["Camera.k2"];
        DistCoef.at<float>(2) = fSettings["Camera.p1"];
        DistCoef.at<float>(3) = fSettings["Camera.p2"];
        const float k3 = fSettings["Camera.k3"];

        if (k3 != 0)
        {
            DistCoef.resize(5);
            DistCoef.at<float>(4) = k3;
        }
        DistCoef.copyTo(mDistortionCoef);

        mbf = fSettings["Camera.bf"];

        float fps = fSettings["Camera.fps"];
        if (fps == 0)
            fps = 30;

        // Max/Min Frames to insert keyframes and to check relocalisation
        mMinFrames = 0;
        mMaxFrames = fps;

        cout << endl << "Camera Parameters: " << endl;
        cout << "- fx: " << fx << endl;
        cout << "- fy: " << fy << endl;
        cout << "- cx: " << cx << endl;
        cout << "- cy: " << cy << endl;
        cout << "- k1: " << DistCoef.at<float>(0) << endl;
        cout << "- k2: " << DistCoef.at<float>(1) << endl;
        if (DistCoef.rows == 5)
            cout << "- k3: " << DistCoef.at<float>(4) << endl;
        cout << "- p1: " << DistCoef.at<float>(2) << endl;
        cout << "- p2: " << DistCoef.at<float>(3) << endl;
        cout << "- fps: " << fps << endl;


        int nRGB = fSettings["Camera.RGB"];
        mbRGB = nRGB;

        if (mbRGB)
            cout << "- color order: RGB (ignored if grayscale)" << endl;
        else
            cout << "- color order: BGR (ignored if grayscale)" << endl;

        // Load ORB parameters

        int nFeatures = fSettings["ORBextractor.nFeatures"];
        float fScaleFactor = fSettings["ORBextractor.scaleFactor"];
        int nLevels = fSettings["ORBextractor.nLevels"];
        int fIniThFAST = fSettings["ORBextractor.iniThFAST"];
        int fMinThFAST = fSettings["ORBextractor.minThFAST"];

        mpORBextractorLeft = new ORBextractor(nFeatures, fScaleFactor, nLevels, fIniThFAST, fMinThFAST);

        if (sensor == System::STEREO)
            mpORBextractorRight = new ORBextractor(nFeatures, fScaleFactor, nLevels, fIniThFAST, fMinThFAST);

        if (sensor == System::MONOCULAR)
            mpIniORBextractor = new ORBextractor(2 * nFeatures, fScaleFactor, nLevels, fIniThFAST, fMinThFAST);

        cout << endl << "ORB Extractor Parameters: " << endl;
        cout << "- Number of Features: " << nFeatures << endl;
        cout << "- Scale Levels: " << nLevels << endl;
        cout << "- Scale Factor: " << fScaleFactor << endl;
        cout << "- Initial Fast Threshold: " << fIniThFAST << endl;
        cout << "- Minimum Fast Threshold: " << fMinThFAST << endl;

        if (sensor == System::STEREO || sensor == System::RGBD)
        {
            mThDepth = mbf * (float) fSettings["ThDepth"] / fx;
            cout << endl << "Depth Threshold (Close/Far Points): " << mThDepth << endl;
        }

        if (sensor == System::RGBD)
        {
            mDepthMapFactor = fSettings["DepthMapFactor"];
            if (fabs(mDepthMapFactor) < 1e-5)
                mDepthMapFactor = 1;
            else
                mDepthMapFactor = 1.0f / mDepthMapFactor;
        }


    }

    void Tracking::SetLocalMapper(LocalMapping *pLocalMapper)
    {
        mpLocalMapper = pLocalMapper;
    }

    void Tracking::SetLoopClosing(LoopClosing *pLoopClosing)
    {
        mpLoopClosing = pLoopClosing;
    }

    void Tracking::SetViewer(GLideEngine *pViewer)
    {
        mpGLideEngine = pViewer;


        //Adjust settings to GLide
        if (mgLideSettings!=nullptr)
        {
            mgLideSettings->directTrackParams.width = mWidth;
            mgLideSettings->directTrackParams.height = mHeight;
            mgLideSettings->directTrackParams.fx = mFx;
            mgLideSettings->directTrackParams.fy = mFy;
            mgLideSettings->directTrackParams.cx = mCx;
            mgLideSettings->directTrackParams.cy = mCy;

            //decide based on lens distortion if need to undistort image
            const bool hasK3 = mDistortionCoef.rows > 4;
            if (mDistortionCoef.at<float>(0) > 1e-6 ||
                mDistortionCoef.at<float>(1) > 1e-6 ||
                mDistortionCoef.at<float>(2) > 1e-6 ||
                mDistortionCoef.at<float>(3) > 1e-6 ||
                (hasK3 && mDistortionCoef.at<float>(4) > 1e-6))
            {
                mgLideSettings->directTrackParams.useUndistort = true;
                mgLideSettings->directTrackParams.k1 = mDistortionCoef.at<float>(0);
                mgLideSettings->directTrackParams.k2 = mDistortionCoef.at<float>(1);
                mgLideSettings->directTrackParams.p1 = mDistortionCoef.at<float>(2);
                mgLideSettings->directTrackParams.p2 = mDistortionCoef.at<float>(3);
                if (hasK3 && abs(mDistortionCoef.at<float>(4)) > 1e-6 )
                    mgLideSettings->directTrackParams.k3 = mDistortionCoef.at<float>(4);
            }
            else
            {
                mgLideSettings->directTrackParams.useUndistort = false;
            }
        }
    }

    cv::Mat Tracking::GrabImageMonocular(const cv::Mat &im, const double &timestamp)
    {
        mImGray = im;
        mCurrentTimestamp = timestamp;
        mdt = timestamp - mPreviousTimestamp;

        if (mGLidEState == GLidEStates::WARMUP && mnCurrentFrameID >= mnWarmUpFrames)
        {
#if GLIDE_DEBUG_DIRECT_TRACKING
            Logger::LogInfoI("Direct tracking state: WARMUP -> DIRECT_TRACK at frameCounter=" +
                std::to_string(mnCurrentFrameID) +
                " warmup=" + std::to_string(mnWarmUpFrames));
#endif
            mGLidEState = GLidEStates::DIRECT_TRACK;
        }

        if (mImGray.channels() == 3)
        {
            if (mbRGB)
                cvtColor(mImGray, mImGray, cv::COLOR_RGB2GRAY);
            else
                cvtColor(mImGray, mImGray, cv::COLOR_BGR2GRAY);
        } else if (mImGray.channels() == 4)
        {
            if (mbRGB)
                cvtColor(mImGray, mImGray, cv::COLOR_RGBA2GRAY);
            else
                cvtColor(mImGray, mImGray, cv::COLOR_BGR2GRAY);
        }

#if GLIDE_DEBUG_DIRECT_TRACKING
        if (mImGray.type() != CV_8UC1 || mImGray.cols != mWidth || mImGray.rows != mHeight)
        {
            static int inputLogCount = 0;
            if (inputLogCount < 20 || inputLogCount % 100 == 0)
            {
                Logger::LogWarning("Tracking input after grayscale conversion differs from GPU expectation: got " +
                    trackingMatDebugInfo(mImGray) + " expected " + std::to_string(mWidth) +
                    "x" + std::to_string(mHeight) + " CV_8UC1");
            }
            inputLogCount++;
        }
#endif

        if (mState == NOT_INITIALIZED || mState == NO_IMAGES_YET)
        {
            mCurrentFrame = Frame(mImGray, timestamp, mpIniORBextractor, mpORBVocabulary, mK, mDistortionCoef, mbf, mThDepth);
        }
        else
        {

            if (mGLidEState == GLidEStates::DIRECT_TRACK)
            {
                mCurrentDirectFrame = FrameDirect(mImGray, mCurrentTimestamp, mK, mDistortionCoef);


                cv::Mat initPose;
                if (!mLastDirectFrame.mTcw.empty() && !mVelocityDirect.empty())
                    initPose = mVelocityDirect * mLastDirectFrame.mTcw;
                else if (!mLastDirectFrame.mTcw.empty())
                    initPose = mLastDirectFrame.mTcw;
                else
                    initPose = mLastFrame.mTcw;


                //initPose = mLastDirectFrame.mTcw;
                mpGLideEngine->updateNewFrame(mCurrentDirectFrame.mnId, mImGray,initPose);
            }
            else if (mGLidEState == GLidEStates::WARMUP)
            {
                mCurrentFrame = Frame(mImGray, timestamp, mpIniORBextractor, mpORBVocabulary, mK, mDistortionCoef, mbf, mThDepth);
            }

            ++mnCurrentFrameID;
        }




        Track();
        mPreviousTimestamp = timestamp;

        if (mpRunTimeStats)
            mpRunTimeStats->trackingState = static_cast<int>(mState);

        return mCurrentFrame.mTcw.clone();
    }

    void Tracking::Track()
    {
        if (mState == NO_IMAGES_YET)
        {
            mState = NOT_INITIALIZED;
        }

        mLastProcessedState = mState;

        // Get Map Mutex -> Map cannot be changed
        unique_lock<mutex> lock(mpMap->mMutexMapUpdate);

        if (mState == NOT_INITIALIZED)
        {
            if (mSensor == System::STEREO || mSensor == System::RGBD)
                StereoInitialization();
            else
                MonocularInitialization();


            if (mState != OK)
            {
                mpGLideEngine->updateOnlyImageFrame(mCurrentFrame.mnId, mImGray);
                return;
            }
        }
        else
        {
            // System is initialized. Track Frame.
            bool bOK;
            mbUseDirectTracking = false;
            // Initial camera pose estimation using motion model or relocalization (if tracking is lost)
            if (!mbOnlyTracking)
            {
                // Local Mapping is activated. This is the normal behaviour, unless
                // you explicitly activate the "only tracking" mode.

                if (mState == OK)
                {
                    // Local Mapping might have changed some MapPoints tracked in last frame
                    CheckReplacedInLastFrame();

                    cv::Mat resultPoseGLidE;
                    int gpuN;
                    bool bSwitchToIndirect = false;
                    mbDirectTrackOk = false;
                    //bool bScheduleDirectTracking = false;

                    if (mGLidEState == GLidEStates::DIRECT_TRACK)
                    {
                        //By this time, the pose should be ready!
                        mbDirectTrackOk = mpGLideEngine->getTrackResult(mCurrentDirectFrame.mnId, resultPoseGLidE, mLastDirectChi2, gpuN);
                        const int patchArea = std::max(1, mgLideSettings->directTrackParams.patchSize *
                                                          mgLideSettings->directTrackParams.patchSize);
                        mLastDirectN = gpuN / patchArea;

                        bSwitchToIndirect = SwitchToIndirect(mLastDirectChi2);
#if GLIDE_DEBUG_DIRECT_TRACKING
                        if (!mbDirectTrackOk || bSwitchToIndirect)
                        {
                            static int directRejectLogCount = 0;
                            if (directRejectLogCount < 30 || directRejectLogCount % 100 == 0)
                            {
                                Logger::LogWarning("Direct tracking rejected frame=" +
                                    std::to_string(mCurrentDirectFrame.mnId) +
                                    " ok=" + std::to_string(mbDirectTrackOk) +
                                    " switchToIndirect=" + std::to_string(bSwitchToIndirect) +
                                    " chi2=" + std::to_string(mLastDirectChi2) +
                                    " points=" + std::to_string(mLastDirectN));
                            }
                            directRejectLogCount++;
                        }
#endif

                    }

                    if (mGLidEState == GLidEStates::RECOVER)
                    {
                        //Exit recovery into direct tracking
                        if (mnCurrentFrameID >= mRecoveryFrameNumber + mMaxRecoveryFrames)
                        {
                            if (updateDirectReference())
                            {
                                mCurrentDirectFrame = FrameDirect(mImGray, mCurrentTimestamp, mK, mDistortionCoef);

                                //after recovery we want to use the indirect's motion model
                                //(assuming at least 2 ind. frames ran)
                                cv::Mat initPose = mLastFrame.mTcw;

                                if (!mVelocity.empty() && !mLastFrame.mTcw.empty())
                                    initPose = mVelocity * mLastFrame.mTcw;

                                //(push 8bit, convert to 32F on GPU)
                                mpGLideEngine->updateNewFrame(mCurrentDirectFrame.mnId, mImGray,initPose);

                                mGLidEState = GLidEStates::DIRECT_TRACK;
                                //bScheduleDirectTracking = true;
                                mbDirectTrackOk = mpGLideEngine->getTrackResult(mCurrentDirectFrame.mnId, resultPoseGLidE, mLastDirectChi2, gpuN);
                                const int patchArea = std::max(1, mgLideSettings->directTrackParams.patchSize *
                                                                  mgLideSettings->directTrackParams.patchSize);
                                mLastDirectN = gpuN / patchArea;
                                bSwitchToIndirect = SwitchToIndirect(mLastDirectChi2);
#if GLIDE_DEBUG_DIRECT_TRACKING
                                if (!mbDirectTrackOk || bSwitchToIndirect)
                                {
                                    Logger::LogWarning("Direct tracking recovery rejected frame=" +
                                        std::to_string(mCurrentDirectFrame.mnId) +
                                        " ok=" + std::to_string(mbDirectTrackOk) +
                                        " switchToIndirect=" + std::to_string(bSwitchToIndirect) +
                                        " chi2=" + std::to_string(mLastDirectChi2) +
                                        " points=" + std::to_string(mLastDirectN));
                                }
#endif
                            }
                            else
                                bSwitchToIndirect = true;

                        }
                    }


                    if (mbDirectTrackOk && !resultPoseGLidE.empty())
                    {
                        mCurrentDirectFrame.SetPose(resultPoseGLidE);
                    }

                    //is this a good new frame estimate? Is it time to switch to indirect?
                    mbUseDirectTracking = false;
                    if (mbDirectTrackOk && !bSwitchToIndirect)
                    {
                        // Tween frame: use direct pose, skip TrackLocalMap
                        mCurrentFrame.SetPose(mCurrentDirectFrame.mTcw);
                        mbUseDirectTracking = true;
                        bOK = true;

                        if (mRender)
                        {
                            ORB_SLAM2::FramePose framePose;
                            framePose.mFrameId = mCurrentDirectFrame.mnId;
                            framePose.mPose = mCurrentDirectFrame.mTwc;

                            mpMap->AddDirectTweenFrame(framePose);
                            mpMap->NotifyFramesUpdated();
                        }
                    }
                    else
                    {
                        if (mGLidEState != GLidEStates::RECOVER && mGLidEState != GLidEStates::WARMUP)
                        {
                            mRecoveryFrameNumber = mnCurrentFrameID;
                            mGLidEState = GLidEStates::RECOVER;
#if GLIDE_DEBUG_DIRECT_TRACKING
                            Logger::LogWarning("Direct tracking state: DIRECT_TRACK -> RECOVER at frameCounter=" +
                                std::to_string(mnCurrentFrameID) +
                                " directOk=" + std::to_string(mbDirectTrackOk) +
                                " chi2=" + std::to_string(mLastDirectChi2) +
                                " points=" + std::to_string(mLastDirectN));
#endif
                        }

                        mCurrentFrame = Frame(mImGray, mCurrentTimestamp, mpORBextractorLeft, mpORBVocabulary, mK, mDistortionCoef, mbf,mThDepth);


                        if (mVelocity.empty() || mCurrentFrame.mnId < mnLastRelocFrameId + 2)
                        {
                            bOK = TrackReferenceKeyFrame();
                        } else
                        {
                            bOK = TrackWithMotionModel();
                            if (!bOK)
                                bOK = TrackReferenceKeyFrame();
                        }
                    }
                }
                else
                {
                    mCurrentFrame = Frame(mImGray, mCurrentTimestamp,  mpORBextractorLeft, mpORBVocabulary,  mK, mDistortionCoef, mbf, mThDepth);
                    bOK = Relocalization();
                }
            }
            else
            {
                // Localization Mode: Local Mapping is deactivated

                if (mState == LOST)
                {
                    Logger::LogError("Frame: " + std::to_string(mCurrentFrame.mnId) + " Tracking is LOST!");
                    mCurrentFrame = Frame(mImGray, mCurrentTimestamp,
                      mpORBextractorLeft, mpORBVocabulary,
                      mK, mDistortionCoef, mbf, mThDepth);
                    bOK = Relocalization();
                } else
                {
                    if (!mbVO)
                    {
                        // In last frame we tracked enough MapPoints in the map

                        if (!mVelocity.empty())
                        {
                            bOK = TrackWithMotionModel();
                        } else
                        {
                            bOK = TrackReferenceKeyFrame();
                        }
                    } else
                    {
                        // In last frame we tracked mainly "visual odometry" points.

                        // We compute two camera poses, one from motion model and one doing relocalization.
                        // If relocalization is sucessfull we choose that solution, otherwise we retain
                        // the "visual odometry" solution.

                        bool bOKMM = false;
                        bool bOKReloc = false;
                        vector<MapPoint *> vpMPsMM;
                        vector<bool> vbOutMM;
                        cv::Mat TcwMM;
                        if (!mVelocity.empty())
                        {
                            bOKMM = TrackWithMotionModel();
                            vpMPsMM = mCurrentFrame.mvpMapPoints;
                            vbOutMM = mCurrentFrame.mvbOutlier;
                            TcwMM = mCurrentFrame.mTcw.clone();
                        }
                        mCurrentFrame = Frame(mImGray, mCurrentTimestamp,mpORBextractorLeft, mpORBVocabulary,mK, mDistortionCoef, mbf, mThDepth);
                        bOKReloc = Relocalization();

                        if (bOKMM && !bOKReloc)
                        {
                            mCurrentFrame.SetPose(TcwMM);
                            mCurrentFrame.mvpMapPoints = vpMPsMM;
                            mCurrentFrame.mvbOutlier = vbOutMM;

                            if (mbVO)
                            {
                                for (int i = 0; i < mCurrentFrame.N; i++)
                                {
                                    if (mCurrentFrame.mvpMapPoints[i] && !mCurrentFrame.mvbOutlier[i])
                                    {
                                        mCurrentFrame.mvpMapPoints[i]->IncreaseFound();
                                    }
                                }
                            }
                        } else if (bOKReloc)
                        {
                            mbVO = false;
                        }

                        bOK = bOKReloc || bOKMM;
                    }
                }
            }

            mCurrentFrame.mpReferenceKF = mpReferenceKF;

            // If we have an initial estimation of the camera pose and matching. Track the local map.
            if (!mbOnlyTracking)
            {
                if (bOK)
                {
                    //add VO frame for visualization
                    if (!mbUseDirectTracking)
                    {
                        bOK = TrackLocalMap();
                    }
                }
            }
            else
            {
                // mbVO true means that there are few matches to MapPoints in the map. We cannot retrieve
                // a local map and therefore we do not perform TrackLocalMap(). Once the system relocalizes
                // the camera we will use the local map again.
                if (bOK && !mbVO)
                    bOK = TrackLocalMap();
            }

            if (bOK)
                mState = OK;
            else
            {
                Logger::LogError("Frame: " + std::to_string(mCurrentFrame.mnId) + " Tracking is LOST!");
                mState = LOST;
            }
            // Update drawer
            //mpFrameDrawer->Update(this);


            if (mbDirectTrackOk && mbUseDirectTracking)
            {
                //was last pose good enough?
                if (mLastDirectChi2 < 0.002f)
                {
                    //remove first frame
                    if (mLastGoodFrames.size() > 2)
                        mLastGoodFrames.erase(mLastGoodFrames.begin());
                    mLastGoodFrames.push_back(mCurrentDirectFrame.mTcw.clone());
                }
               updateMotion();
            }

            // If tracking were good, check if we insert a keyframe
            if (!mbUseDirectTracking)
            {
                if (bOK)
                {
                    // Update motion model
                    if (!mLastFrame.mTcw.empty())
                    {
                        cv::Mat LastTwc = cv::Mat::eye(4, 4,CV_32F);
                        mLastFrame.GetRotationInverse().copyTo(LastTwc.rowRange(0, 3).colRange(0, 3));
                        mLastFrame.GetCameraCenter().copyTo(LastTwc.rowRange(0, 3).col(3));
                        mVelocity = mCurrentFrame.mTcw * LastTwc;
                    } else
                        mVelocity = cv::Mat();


                    if (mLastGoodFrames.size() > 2)
                        mLastGoodFrames.erase(mLastGoodFrames.begin());

                    mLastGoodFrames.push_back(mCurrentFrame.mTcw.clone());
                    updateMotion();
                    //mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.mTcw);

                    // Clean VO matches
                    for (int i = 0; i < mCurrentFrame.N; i++)
                    {
                        MapPoint *pMP = mCurrentFrame.mvpMapPoints[i];
                        if (pMP)
                            if (pMP->Observations() < 1)
                            {
                                mCurrentFrame.mvbOutlier[i] = false;
                                mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint *>(NULL);
                            }
                    }

                    // Delete temporal MapPoints
                    for (list<MapPoint *>::iterator lit = mlpTemporalPoints.begin(), lend = mlpTemporalPoints.end();
                         lit != lend; lit++)
                    {
                        MapPoint *pMP = *lit;
                        delete pMP;
                    }
                    mlpTemporalPoints.clear();

                    // Check if we need to insert a new keyframe
                    if (NeedNewKeyFrame())
                    {
                        CreateNewKeyFrame();
                        if (!updateDirectReference())
                            mGLidEState = GLidEStates::RECOVER;
                    }
                    //only for direct tracking
                    /*else
                    {
                       NeedNewDirectRef();
                    }*/

                    // We allow points with high innovation (considererd outliers by the Huber Function)
                    // pass to the new keyframe, so that bundle adjustment will finally decide
                    // if they are outliers or not. We don't want next frame to estimate its position
                    // with those points so we discard them in the frame.
                    for (int i = 0; i < mCurrentFrame.N; i++)
                    {
                        if (mCurrentFrame.mvpMapPoints[i] && mCurrentFrame.mvbOutlier[i])
                            mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint *>(NULL);
                    }
                }

                // Reset if the camera get lost soon after initialization
                if (mState == LOST)
                {
                    if (mpMap->KeyFramesInMap() <= 5)
                    {
                        cout << "Track lost soon after initialisation, reseting..." << endl;
                        mpSystem->Reset();
                        return;
                    }
                }

                if (!mCurrentFrame.mpReferenceKF)
                    mCurrentFrame.mpReferenceKF = mpReferenceKF;

                mLastFrame = Frame(mCurrentFrame);
            }

            if (mbDirectTrackOk)
                mLastDirectFrame = FrameDirect(mCurrentDirectFrame);
        }

        // Store frame pose information to retrieve the complete camera trajectory afterwards.
        if (!mCurrentFrame.mTcw.empty())
        {

            cv::Mat Tcr = mCurrentFrame.mTcw * mCurrentFrame.mpReferenceKF->GetPoseInverse();
            mlRelativeFramePoses.push_back(Tcr);
            mlpReferences.push_back(mpReferenceKF);
            mlFrameTimes.push_back(mCurrentFrame.mTimeStamp);
            mlbLost.push_back(mState == LOST);
        } else
        {
            Logger::LogError("pose empty");

            // This can happen if tracking is lost
            mlRelativeFramePoses.push_back(mlRelativeFramePoses.back());
            mlpReferences.push_back(mlpReferences.back());
            mlFrameTimes.push_back(mlFrameTimes.back());
            mlbLost.push_back(mState == LOST);
        }


        mTrackSample.kind   = (mbUseDirectTracking) ? TrackType::Direct : TrackType::Indirect;
        mTrackSample.frameID = (mbUseDirectTracking) ? mCurrentDirectFrame.mnId : mCurrentFrame.mnId;
        mTrackSample.chi2   = (mbUseDirectTracking) ? mLastDirectChi2 : 0.0f;
    }

    void Tracking::updateMotion()
    {
        if (mLastGoodFrames.size() < 2)
        {
            mVelocityDirect = cv::Mat();
            return;
        }

        if (mLastGoodFrames.size() == 2)
        {
            const cv::Mat& P0 = mLastGoodFrames[0];
            const cv::Mat& P1 = mLastGoodFrames[1];
            mVelocityDirect = P1 * P0.inv();
            return;
        }

        const cv::Mat& P0 = mLastGoodFrames[0];
        const cv::Mat& P1 = mLastGoodFrames[1];
        const cv::Mat& P2 = mLastGoodFrames[2];

        cv::Mat D1 = P1 * P0.inv();
        cv::Mat D2 = P2 * P1.inv();

        cv::Mat t1 = D1.rowRange(0,3).col(3).clone();
        cv::Mat t2 = D2.rowRange(0,3).col(3).clone();
        cv::Mat tSmooth = 0.3f * t1 + 0.7f * t2;

        glm::mat3 R1(1.0f), R2(1.0f);
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 3; c++)
            {
                R1[c][r] = D1.at<float>(r,c);
                R2[c][r] = D2.at<float>(r,c);
            }
        }

        glm::quat q1 = glm::normalize(glm::quat_cast(R1));
        glm::quat q2 = glm::normalize(glm::quat_cast(R2));
        glm::quat qSmooth = glm::normalize(glm::slerp(q1, q2, 0.7f));

        glm::mat3 RSmooth = glm::mat3_cast(qSmooth);

        mVelocityDirect = cv::Mat::eye(4,4,CV_32F);
        for (int r = 0; r < 3; r++)
        {
            for (int c = 0; c < 3; c++)
                mVelocityDirect.at<float>(r,c) = RSmooth[c][r];

            mVelocityDirect.at<float>(r,3) = tSmooth.at<float>(r,0);
        }
    }

    bool Tracking::SwitchToIndirect(float chi2)
    {
        if (mpLocalMapper->isStopped() || mpLocalMapper->stopRequested())
            return false;

        // Emergency: tracking is very bad, switch immediately
        const bool bTrackingBad = (chi2 > mMaxBadChi2);
        if (bTrackingBad)
            return true;

        // Must wait minimum frames before considering switch
        if (mCurrentDirectFrame.mnId < mpPrevDirectRefID + mMinFrames)
            return false;

        // Force switch at max baseline
        const bool bWideBaseline = mCurrentDirectFrame.mnId >= mpPrevDirectRefID + mMaxFramesDirect;

        // Allow quality-based switch if mapper is idle
        const bool bMapperIdle = !mpLocalMapper->KeyframesInQueue();
        const bool bTrackingDegraded = (chi2 > mMaxDegradedChi2);  // Relax threshold slightly

        if (bWideBaseline || (bMapperIdle && bTrackingDegraded))
        {
            return true;
        }
        return false;
    }

    bool Tracking::IsGoodForDirectTracking(MapPoint* pMP, size_t frameIdx) const
    {

        if (frameIdx < mCurrentFrame.mvbOutlier.size() && mCurrentFrame.mvbOutlier[frameIdx])
            return false;

        if (!pMP->IsDirectEligible())
            return false;

        if (pMP->GetSource() != MapPointSource::LocalMapping)
            return true;

        if (pMP->Observations() < 2)
            return false;

        if (pMP->GetLastBAReprojChi2() > 3.219f)
            return false;

        return true;
    }

    bool Tracking::updateDirectReference()
    {
        //new direct reference using map points
#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("updateDirectReference ENTER frame=" +
            std::to_string(mCurrentFrame.mnId) +
            " currentFrameMapSlots=" + std::to_string(mCurrentFrame.mvpMapPoints.size()));
#endif


        //GPU preCompute
        std::vector<glm::vec4> mapPointsGLM;
        mapPointsGLM.reserve(mCurrentFrame.mvpMapPoints.size());

        std::vector<MapPoint*> fallbackMPs;


        for (size_t i = 0; i < mCurrentFrame.mvpMapPoints.size(); ++i)
        {
            MapPoint* pMP = mCurrentFrame.mvpMapPoints[i];
            if (!pMP || pMP->isBad())
                continue;

            //as long as map point is not bad, keep it as fallback
            fallbackMPs.push_back(pMP);

            if (!IsGoodForDirectTracking(pMP, i))
                continue;
            cv::Mat pos = pMP->GetWorldPos();
            mapPointsGLM.emplace_back(pos.at<float>(0), pos.at<float>(1), pos.at<float>(2), 1.0f);
        }

#if GLIDE_DEBUG_DIRECT_TRACKING
        Logger::LogWarning("updateDirectReference points frame=" +
            std::to_string(mCurrentFrame.mnId) +
            " eligible=" + std::to_string(mapPointsGLM.size()) +
            " fallback=" + std::to_string(fallbackMPs.size()) +
            " threshold=40");
#endif

        if (mapPointsGLM.size() >= 40)
        {
            mpPrevDirectRefID = mCurrentFrame.mnId;
            mLastDirectFrame = FrameDirect(mCurrentFrame);
#if GLIDE_DEBUG_DIRECT_TRACKING
            Logger::LogInfoI("Direct reference accepted frame=" + std::to_string(mCurrentFrame.mnId) +
                " eligiblePoints=" + std::to_string(mapPointsGLM.size()) +
                " fallbackPoints=" + std::to_string(fallbackMPs.size()));
#endif
#if GLIDE_DEBUG_DIRECT_TRACKING
            Logger::LogWarning("updateDirectReference QUEUE GPU frame=" +
                std::to_string(mCurrentFrame.mnId) +
                " points=" + std::to_string(mapPointsGLM.size()));
#endif
            mpGLideEngine->updateRefFrame(mCurrentFrame.mnId, mImGray, mapPointsGLM, mLastDirectFrame.mTcw);
            return true;
        }
        // if (fallbackMPs.size() >= 40)
        // {
        //     Logger::LogWarning("Frame: " + std::to_string(mCurrentFrame.mnId) +
        //         " Insufficient map points for direct tracking: " + std::to_string(mapPointsGLM.size())
        //         + " attempting fallback: " + std::to_string(fallbackMPs.size()) );
        //     mapPointsGLM.clear();
        //     mapPointsGLM.reserve(fallbackMPs.size());
        //     for (auto mp : fallbackMPs)
        //     {
        //         cv::Mat pos = mp->GetWorldPos();
        //         mapPointsGLM.emplace_back(pos.at<float>(0), pos.at<float>(1), pos.at<float>(2), 1.0f);
        //     }
        //     mpPrevDirectRefID = mCurrentFrame.mnId;
        //     mLastDirectFrame = FrameDirect(mCurrentFrame);
        //     mpGLideEngine->updateRefFrame(mCurrentFrame.mnId, mImGray, mapPointsGLM, mLastDirectFrame.mTcw);
        //     return true;
        // }

        Logger::LogWarning("Frame: " + std::to_string(mCurrentFrame.mnId) +
            " Insufficient map points for direct tracking: " + std::to_string(mapPointsGLM.size())
    + "  fallback: " + std::to_string(fallbackMPs.size()) + " aborting.");

        return false;
    }

    void Tracking::checkResidual(float dt, const cv::Mat& pose, float zRef)
    {
        mMotionModel.checkResidual(dt, pose,zRef);
    }

    void Tracking::LogFrameType(int frameID, bool isDirect, float chi2, double timestamp)
    {
        static std::ofstream logFile("frame_types.txt", std::ios::app);
        static bool headerWritten = false;

        if (!headerWritten)
        {
            logFile << "FrameID,Type,Chi2,Timestamp" << std::endl;
            headerWritten = true;
        }

        logFile << frameID << "," << (isDirect ? "direct" : "indirect") << ","
                << chi2 << "," << timestamp << std::endl;
    }


    void Tracking::StereoInitialization()
    {
        if (mCurrentFrame.N > 500)
        {
            // Set Frame pose to the origin
            mCurrentFrame.SetPose(cv::Mat::eye(4, 4,CV_32F));

            // Create KeyFrame
            KeyFrame *pKFini = new KeyFrame(mCurrentFrame, mpMap, mpKeyFrameDB);

            // Insert KeyFrame in the map
            mpMap->AddKeyFrame(pKFini);

            // Create MapPoints and asscoiate to KeyFrame
            for (int i = 0; i < mCurrentFrame.N; i++)
            {
                float z = mCurrentFrame.mvDepth[i];
                if (z > 0)
                {
                    cv::Mat x3D = mCurrentFrame.UnprojectStereo(i);
                    MapPoint *pNewMP = new MapPoint(x3D, pKFini, mpMap);
                    pNewMP->SetDirectTrackingStatus(MapPointSource::Initialization, true);
                    pNewMP->AddObservation(pKFini, i);
                    pKFini->AddMapPoint(pNewMP, i);
                    pNewMP->ComputeDistinctiveDescriptors();
                    pNewMP->UpdateNormalAndDepth();
                    mpMap->AddMapPoint(pNewMP);

                    mCurrentFrame.mvpMapPoints[i] = pNewMP;
                }
            }

            cout << "New map created with " << mpMap->MapPointsInMap() << " points" << endl;

            mpLocalMapper->InsertKeyFrame(pKFini);

            mLastFrame = Frame(mCurrentFrame);
            mnLastKeyFrameId = mCurrentFrame.mnId;
            mpLastKeyFrame = pKFini;

            mvpLocalKeyFrames.push_back(pKFini);
            mvpLocalMapPoints = mpMap->GetAllMapPoints();
            mpReferenceKF = pKFini;
            mCurrentFrame.mpReferenceKF = pKFini;

            mpMap->SetReferenceMapPoints(mvpLocalMapPoints);

            mpMap->mvpKeyFrameOrigins.push_back(pKFini);

            //mpMapDrawer->SetCurrentCameraPose(mCurrentFrame.mTcw);

            mState = OK;
        }


    }

    void Tracking::MonocularInitialization()
    {
        auto resetInitializer = [&]()
        {
            if (mpInitializer)
            {
                delete mpInitializer;
                mpInitializer = static_cast<Initializer *>(NULL);
            }
            fill(mvIniMatches.begin(), mvIniMatches.end(), -1);
            mCoolDownInitCounter = 0;
        };

        auto countFailedInitAttempt = [&]()
        {
            mCoolDownInitCounter++;
            Logger::LogError("Failed to initialize! Frame=" + std::to_string(mCoolDownInitCounter));
            if (mCoolDownInitCounter >= mCoolDownInit)
                resetInitializer();
        };

        if (!mpInitializer)
        {
            // Set Reference Frame
            if (mCurrentFrame.mvKeys.size() > 100)
            {
                mInitialFrame = Frame(mCurrentFrame);
                mLastFrame = Frame(mCurrentFrame);
                mvbPrevMatched.resize(mCurrentFrame.mvKeysUn.size());
                for (size_t i = 0; i < mCurrentFrame.mvKeysUn.size(); i++)
                    mvbPrevMatched[i] = mCurrentFrame.mvKeysUn[i].pt;

                if (mpInitializer)
                    delete mpInitializer;

                mpInitializer = new Initializer(mCurrentFrame, 1.0, 200);

                fill(mvIniMatches.begin(), mvIniMatches.end(), -1);
                mCoolDownInitCounter = 0;

                return;
            }
            Logger::LogWarning("ORB init rejected: waiting for reference frame, keypoints=" +
                std::to_string(mCurrentFrame.mvKeys.size()) +
                " required>100 frame=" + std::to_string(mCurrentFrame.mnId));
        }
        else
        {
            // Try to initialize
            if ((int) mCurrentFrame.mvKeys.size() <= 100)
            {
                Logger::LogWarning("ORB init rejected: current frame has too few keypoints, keypoints=" +
                    std::to_string(mCurrentFrame.mvKeys.size()) +
                    " required>100 frame=" + std::to_string(mCurrentFrame.mnId));
                countFailedInitAttempt();
                return;
            }

            // Find correspondences
            ORBmatcher matcher(0.9, true);
            int nmatches = matcher.SearchForInitialization(mInitialFrame, mCurrentFrame, mvbPrevMatched, mvIniMatches,
                                                           100);

            // Check if there are enough correspondences
            if (nmatches < 100)
            {
                Logger::LogWarning("ORB init rejected: not enough initialization matches, matches=" +
                    std::to_string(nmatches) +
                    " required>=100 frame=" + std::to_string(mCurrentFrame.mnId));
                countFailedInitAttempt();
                return;
            }

            cv::Mat Rcw; // Current Camera Rotation
            cv::Mat tcw; // Current Camera Translation
            vector<bool> vbTriangulated; // Triangulated Correspondences (mvIniMatches)

            const bool initOk = mpInitializer->Initialize(mCurrentFrame, mvIniMatches, Rcw, tcw, mvIniP3D, vbTriangulated);
            if (initOk)
            {
                for (size_t i = 0, iend = mvIniMatches.size(); i < iend; i++)
                {
                    if (mvIniMatches[i] >= 0 && !vbTriangulated[i])
                    {
                        mvIniMatches[i] = -1;
                        nmatches--;
                    }
                }

                // Set Frame Poses
                mInitialFrame.SetPose(cv::Mat::eye(4, 4,CV_32F));
                cv::Mat Tcw = cv::Mat::eye(4, 4,CV_32F);
                Rcw.copyTo(Tcw.rowRange(0, 3).colRange(0, 3));
                tcw.copyTo(Tcw.rowRange(0, 3).col(3));
                mCurrentFrame.SetPose(Tcw);

                CreateInitialMapMonocular();
                Logger::LogInfoGray("initialized, success!");
                return;
            }

            Logger::LogWarning("ORB init rejected: initializer geometry failed, matches=" +
                std::to_string(nmatches) +
                " frame=" + std::to_string(mCurrentFrame.mnId));
            countFailedInitAttempt();
        }
    }

    void Tracking::CreateInitialMapMonocular()
    {
        // Create KeyFrames
        KeyFrame *pKFini = new KeyFrame(mInitialFrame, mpMap, mpKeyFrameDB);
        KeyFrame *pKFcur = new KeyFrame(mCurrentFrame, mpMap, mpKeyFrameDB);


        pKFini->ComputeBoW();
        pKFcur->ComputeBoW();

        // Insert KFs in the map
        mpMap->AddKeyFrame(pKFini);
        mpMap->AddKeyFrame(pKFcur);


        //Get scene bounds
        float maxX = std::numeric_limits<float>::min();
        float maxY = std::numeric_limits<float>::min();
        float maxZ = std::numeric_limits<float>::min();

        float minX = std::numeric_limits<float>::max();
        float minY = std::numeric_limits<float>::max();
        float minZ = std::numeric_limits<float>::max();

        // Create MapPoints and asscoiate to keyframes
        for (size_t i = 0; i < mvIniMatches.size(); i++)
        {
            if (mvIniMatches[i] < 0)
                continue;

            //Create MapPoint.
            cv::Mat worldPos(mvIniP3D[i]);

            //measure scene bounds
            maxX = std::max(maxX, mvIniP3D[i].x);
            maxY = std::max(maxY, mvIniP3D[i].y);
            maxZ = std::max(maxZ, mvIniP3D[i].z);

            minX = std::min(minX, mvIniP3D[i].x);
            minY = std::min(minY, mvIniP3D[i].y);
            minZ = std::min(minZ, mvIniP3D[i].z);



            MapPoint *pMP = new MapPoint(worldPos, pKFcur, mpMap);
            pMP->SetDirectTrackingStatus(MapPointSource::Initialization, true);

            pKFini->AddMapPoint(pMP, i);
            pKFcur->AddMapPoint(pMP, mvIniMatches[i]);

            pMP->AddObservation(pKFini, i);
            pMP->AddObservation(pKFcur, mvIniMatches[i]);

            pMP->ComputeDistinctiveDescriptors();
            pMP->UpdateNormalAndDepth();

            //Fill Current Frame structure
            mCurrentFrame.mvpMapPoints[mvIniMatches[i]] = pMP;
            mCurrentFrame.mvbOutlier[mvIniMatches[i]] = false;

            //Add to Map
            mpMap->AddMapPoint(pMP);
        }

        // Update Connections
        pKFini->UpdateConnections();
        pKFcur->UpdateConnections();

        // Bundle Adjustment
        Logger::LogInfoII(
            "New Map created with " + std::to_string(mpMap->MapPointsInMap()) + " points. Frames: " +
            std::to_string(mCurrentFrame.mnId) + " - " + std::to_string(mInitialFrame.mnId));

        Optimizer::GlobalBundleAdjustemnt(mpMap, 20);

        // Set median depth to 1
        float medianDepth = pKFini->ComputeSceneMedianDepth(2);
        float invMedianDepth = 1.0f / medianDepth;

        if (medianDepth < 0 || pKFcur->TrackedMapPoints(1) < 100)
        {
            cout << "Wrong initialization, reseting..." << endl;
            Reset();
            return;
        }

        // Scale initial baseline
        cv::Mat Tc2w = pKFcur->GetPose();
        Tc2w.col(3).rowRange(0, 3) = Tc2w.col(3).rowRange(0, 3) * invMedianDepth;
        pKFcur->SetPose(Tc2w);

        // Scale points
        vector<MapPoint *> vpAllMapPoints = pKFini->GetMapPointMatches();
        for (size_t iMP = 0; iMP < vpAllMapPoints.size(); iMP++)
        {
            if (vpAllMapPoints[iMP])
            {
                MapPoint *pMP = vpAllMapPoints[iMP];
                pMP->SetWorldPos(pMP->GetWorldPos() * invMedianDepth);
            }
        }

        float rangeX = (maxX - minX) * invMedianDepth;
        float rangeY = (maxY - minY) * invMedianDepth;
        float rangeZ = (maxZ - minZ) * invMedianDepth;

        float maxRange = std::max({rangeX, rangeY, rangeZ});
        float sceneTargetSize = 50.0f;

        mpGLideEngine->setScaleFactor(sceneTargetSize/maxRange);

        mpLocalMapper->InsertKeyFrame(pKFini);
        mpLocalMapper->InsertKeyFrame(pKFcur);

        mCurrentFrame.SetPose(pKFcur->GetPose());
        mnLastKeyFrameId = mCurrentFrame.mnId;
        mpLastKeyFrame = pKFcur;

        mvpLocalKeyFrames.push_back(pKFcur);
        mvpLocalKeyFrames.push_back(pKFini);
        mvpLocalMapPoints = mpMap->GetAllMapPoints();
        mpReferenceKF = pKFcur;
        mCurrentFrame.mpReferenceKF = pKFcur;

        mLastFrame = Frame(mCurrentFrame);

        mpMap->SetReferenceMapPoints(mvpLocalMapPoints);


        //mpMapDrawer->SetCurrentCameraPose(pKFcur->GetPose());

        mpMap->mvpKeyFrameOrigins.push_back(pKFini);


        if (mRender)
        {
            mpMap->NotifyMapPointsUpdated();
            mpMap->NotifyFramesUpdated();
        }
        //Initialize direct tracking

        //we might actually skip this from now on if using motion model filer
        // mCurrentDirectFrame = FrameDirect(mCurrentFrame);
        // updateDirectReference();

        glm::mat4 m;
        for (size_t r = 0; r < 4;++r)
            for (size_t c = 0; c < 4; ++c)
                m[c][r] = mCurrentFrame.mTcw.at<float>(r, c);
        mMotionModel.reset(m);

        mState = OK;

        mpGLideEngine->clearPreTrackingDisplay();

    }

    void Tracking::CheckReplacedInLastFrame()
    {
        for (int i = 0; i < mLastFrame.N; i++)
        {
            MapPoint *pMP = mLastFrame.mvpMapPoints[i];

            if (pMP)
            {
                MapPoint *pRep = pMP->GetReplaced();
                if (pRep)
                {
                    mLastFrame.mvpMapPoints[i] = pRep;
                }
            }
        }
    }

    bool Tracking::TrackReferenceKeyFrame()
    {
        // Compute Bag of Words vector
        mCurrentFrame.ComputeBoW();

        // We perform first an ORB matching with the reference keyframe
        // If enough matches are found we setup a PnP solver
        ORBmatcher matcher(0.7, true);
        vector<MapPoint *> vpMapPointMatches;

        int nmatches = matcher.SearchByBoW(mpReferenceKF, mCurrentFrame, vpMapPointMatches);

        if (nmatches < 15)
            return false;

        mCurrentFrame.mvpMapPoints = vpMapPointMatches;
        mCurrentFrame.SetPose(mLastFrame.mTcw);

        Optimizer::PoseOptimization(&mCurrentFrame);

        // Discard outliers
        int nmatchesMap = 0;
        for (int i = 0; i < mCurrentFrame.N; i++)
        {
            if (mCurrentFrame.mvpMapPoints[i])
            {
                if (mCurrentFrame.mvbOutlier[i])
                {
                    MapPoint *pMP = mCurrentFrame.mvpMapPoints[i];

                    mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint *>(NULL);
                    mCurrentFrame.mvbOutlier[i] = false;
                    pMP->mbTrackInView = false;
                    pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                    nmatches--;
                } else if (mCurrentFrame.mvpMapPoints[i]->Observations() > 0)
                    nmatchesMap++;
            }
        }

        return nmatchesMap >= 10;
    }

    void Tracking::UpdateLastFrame()
    {
        // Update pose according to reference keyframe
        KeyFrame *pRef = mLastFrame.mpReferenceKF;
        cv::Mat Tlr = mlRelativeFramePoses.back();

        mLastFrame.SetPose(Tlr * pRef->GetPose());

        if (mnLastKeyFrameId == mLastFrame.mnId || mSensor == System::MONOCULAR || !mbOnlyTracking)
            return;

        // Create "visual odometry" MapPoints
        // We sort points according to their measured depth by the stereo/RGB-D sensor
        vector<pair<float, int> > vDepthIdx;
        vDepthIdx.reserve(mLastFrame.N);
        for (int i = 0; i < mLastFrame.N; i++)
        {
            float z = mLastFrame.mvDepth[i];
            if (z > 0)
            {
                vDepthIdx.push_back(make_pair(z, i));
            }
        }

        if (vDepthIdx.empty())
            return;

        sort(vDepthIdx.begin(), vDepthIdx.end());

        // We insert all close points (depth<mThDepth)
        // If less than 100 close points, we insert the 100 closest ones.
        int nPoints = 0;
        for (size_t j = 0; j < vDepthIdx.size(); j++)
        {
            int i = vDepthIdx[j].second;

            bool bCreateNew = false;

            MapPoint *pMP = mLastFrame.mvpMapPoints[i];
            if (!pMP)
                bCreateNew = true;
            else if (pMP->Observations() < 1)
            {
                bCreateNew = true;
            }

            if (bCreateNew)
            {
                cv::Mat x3D = mLastFrame.UnprojectStereo(i);
                MapPoint *pNewMP = new MapPoint(x3D, mpMap, &mLastFrame, i);
                pNewMP->SetDirectTrackingStatus(MapPointSource::Tracking, false);

                mLastFrame.mvpMapPoints[i] = pNewMP;

                mlpTemporalPoints.push_back(pNewMP);
                nPoints++;
            } else
            {
                nPoints++;
            }

            if (vDepthIdx[j].first > mThDepth && nPoints > 100)
                break;
        }
    }

    bool Tracking::TrackWithMotionModel()
    {

        ORBmatcher matcher(0.9, true);

        // Update last frame pose according to its reference keyframe
        // Create "visual odometry" points if in Localization Mode
        UpdateLastFrame();

        mCurrentFrame.SetPose(mVelocity * mLastFrame.mTcw);

        fill(mCurrentFrame.mvpMapPoints.begin(), mCurrentFrame.mvpMapPoints.end(), static_cast<MapPoint *>(NULL));

        // Project points seen in previous frame
        int th;
        if (mSensor != System::STEREO)
            th = 15;
        else
            th = 7;
        int nmatches = matcher.SearchByProjection(mCurrentFrame, mLastFrame, th, mSensor == System::MONOCULAR);

        // If few matches, uses a wider window search
        if (nmatches < 20)
        {
            fill(mCurrentFrame.mvpMapPoints.begin(), mCurrentFrame.mvpMapPoints.end(), static_cast<MapPoint *>(NULL));
            nmatches = matcher.SearchByProjection(mCurrentFrame, mLastFrame, 2 * th, mSensor == System::MONOCULAR);
        }

        if (nmatches < 20)
            return false;

        // Optimize frame pose with all matches
        Optimizer::PoseOptimization(&mCurrentFrame);

        // Discard outliers
        int nmatchesMap = 0;
        for (int i = 0; i < mCurrentFrame.N; i++)
        {
            if (mCurrentFrame.mvpMapPoints[i])
            {
                if (mCurrentFrame.mvbOutlier[i])
                {
                    MapPoint *pMP = mCurrentFrame.mvpMapPoints[i];

                    mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint *>(NULL);
                    mCurrentFrame.mvbOutlier[i] = false;
                    pMP->mbTrackInView = false;
                    pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                    nmatches--;
                } else if (mCurrentFrame.mvpMapPoints[i]->Observations() > 0)
                    nmatchesMap++;
            }
        }

        //std::cout << "Matches after PNP: " << nmatchesMap << std::endl;
        if (mbOnlyTracking)
        {
            mbVO = nmatchesMap < 10;
            return nmatches > 20;
        }

        return nmatchesMap >= 10;
    }

    bool Tracking::TrackLocalMap()
    {
        // We have an estimation of the camera pose and some map points tracked in the frame.
        // We retrieve the local map and try to find matches to points in the local map.

        //In other words, search for more map points from all keyframes that observe
        //this frame's map points and also their neighbors.

        UpdateLocalMap();

        SearchLocalPoints();

        // Optimize Pose
        Optimizer::PoseOptimization(&mCurrentFrame);
        mnMatchesInliers = 0;

        // Update MapPoints Statistics
        for (int i = 0; i < mCurrentFrame.N; i++)
        {
            if (mCurrentFrame.mvpMapPoints[i])
            {
                if (!mCurrentFrame.mvbOutlier[i])
                {
                    mCurrentFrame.mvpMapPoints[i]->IncreaseFound();
                    if (!mbOnlyTracking)
                    {
                        if (mCurrentFrame.mvpMapPoints[i]->Observations() > 0)
                            mnMatchesInliers++;
                    } else
                        mnMatchesInliers++;
                } else if (mSensor == System::STEREO)
                    mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint *>(NULL);
            }
        }

        if (mRender)
        {
            ORB_SLAM2::FramePose framePose;
            framePose.mFrameId = mCurrentFrame.mnId;
            framePose.mPose = mCurrentFrame.mTwc;

            mpMap->AddTweenFrame(framePose);
            mpMap->NotifyFramesUpdated();
        }
        // Decide if the tracking was succesful
        // More restrictive if there was a relocalization recently
        if (mCurrentFrame.mnId < mnLastRelocFrameId + mMaxFrames && mnMatchesInliers < 50)
            return false;

        if (mnMatchesInliers < 30)
            return false;
        else
            return true;
    }

    bool Tracking::NeedNewKeyFrame()
    {
        if (mbOnlyTracking)
            return false;

        // If Local Mapping is freezed by a Loop Closure do not insert keyframes
        if (mpLocalMapper->isStopped() || mpLocalMapper->stopRequested())
            return false;

        const int nKFs = mpMap->KeyFramesInMap();

        // Do not insert keyframes if not enough frames have passed from last relocalisation
        if (mCurrentFrame.mnId < mnLastRelocFrameId + mMaxFrames && nKFs > mMaxFrames)
            return false;

        // Tracked MapPoints in the reference keyframe
        int nMinObs = 3;
        if (nKFs <= 2)
            nMinObs = 2;
        int nRefMatches = mpReferenceKF->TrackedMapPoints(nMinObs);

        // Local Mapping accept keyframes?
        bool bLocalMappingIdle = mpLocalMapper->AcceptKeyFrames();

        // Check how many "close" points are being tracked and how many could be potentially created.
        int nNonTrackedClose = 0;
        int nTrackedClose = 0;
        if (mSensor != System::MONOCULAR)
        {
            for (int i = 0; i < mCurrentFrame.N; i++)
            {
                if (mCurrentFrame.mvDepth[i] > 0 && mCurrentFrame.mvDepth[i] < mThDepth)
                {
                    if (mCurrentFrame.mvpMapPoints[i] && !mCurrentFrame.mvbOutlier[i])
                        nTrackedClose++;
                    else
                        nNonTrackedClose++;
                }
            }
        }

        bool bNeedToInsertClose = (nTrackedClose < 100) && (nNonTrackedClose > 70);

        // Thresholds
        float thRefRatio = 0.75f;
        if (nKFs < 2)
            thRefRatio = 0.4f;

        if (mSensor == System::MONOCULAR)
            thRefRatio = 0.9f;

        // Condition 1a: More than "MaxFrames" have passed from last keyframe insertion
        const bool c1a = mCurrentFrame.mnId >= mnLastKeyFrameId + mMaxFrames;
        // Condition 1b: More than "MinFrames" have passed and Local Mapping is idle
        const bool c1b = (mCurrentFrame.mnId >= mnLastKeyFrameId + mMinFrames && bLocalMappingIdle);
        //Condition 1c: tracking is weak
        const bool c1c = mSensor != System::MONOCULAR && (mnMatchesInliers < nRefMatches * 0.25 || bNeedToInsertClose);
        // Condition 2: Few tracked points compared to reference keyframe. Lots of visual odometry compared to map matches.
        const bool c2 = ((mnMatchesInliers < nRefMatches * thRefRatio || bNeedToInsertClose) && mnMatchesInliers > 15);

        std::string c1aString = (c1a) ? "true" : "false";
        std::string c1bString = (c1b) ? "true" : "false";
        std::string c1cString = (c1c) ? "true" : "false";
        std::string c2String = (c2) ? "true" : "false";


        if ((c1a || c1b || c1c) && c2)
        {
            // If the mapping accepts keyframes, insert keyframe.
            // Otherwise send a signal to interrupt BA
            if (bLocalMappingIdle)
            {
                // Logger::LogInfoI("New KF: " + std::to_string(mCurrentFrame.mnId) +
                //                               ", More than max frames=" + c1aString +
                //                               ", More than min frames=" + c1bString +
                //                               ", Tracking is weak=" + c1cString +
                //                               ", Too few tracked points=" + c2String);


                return true;
            } else
            {
                mpLocalMapper->InterruptBA();
                if (mSensor != System::MONOCULAR)
                {
                    if (mpLocalMapper->KeyframesInQueue() < 3)
                    {
                        // Logger::LogInfoI("New KF: " + std::to_string(mCurrentFrame.mnId) +
                        //                               ", More than max frames=" + c1aString +
                        //                               ", More than min frames=" + c1bString +
                        //                               ", Tracking is weak=" + c1cString +
                        //                               ", Too few tracked points=" + c2String);
                        return true;
                    } else
                        return false;
                } else
                    return false;
            }
        } else
            return false;
    }

    void Tracking::CreateNewKeyFrame()
    {
        if (!mpLocalMapper->SetNotStop(true))
            return;

        KeyFrame *pKF = new KeyFrame(mCurrentFrame, mpMap, mpKeyFrameDB);

        mpReferenceKF = pKF;
        mCurrentFrame.mpReferenceKF = pKF;

        if (mSensor != System::MONOCULAR)
        {
            mCurrentFrame.UpdatePoseMatrices();

            // We sort points by the measured depth by the stereo/RGBD sensor.
            // We create all those MapPoints whose depth < mThDepth.
            // If there are less than 100 close points we create the 100 closest.
            vector<pair<float, int> > vDepthIdx;
            vDepthIdx.reserve(mCurrentFrame.N);
            for (int i = 0; i < mCurrentFrame.N; i++)
            {
                float z = mCurrentFrame.mvDepth[i];
                if (z > 0)
                {
                    vDepthIdx.push_back(make_pair(z, i));
                }
            }

            if (!vDepthIdx.empty())
            {
                sort(vDepthIdx.begin(), vDepthIdx.end());

                int nPoints = 0;
                for (size_t j = 0; j < vDepthIdx.size(); j++)
                {
                    int i = vDepthIdx[j].second;

                    bool bCreateNew = false;

                    MapPoint *pMP = mCurrentFrame.mvpMapPoints[i];
                    if (!pMP)
                        bCreateNew = true;
                    else if (pMP->Observations() < 1)
                    {
                        bCreateNew = true;
                        mCurrentFrame.mvpMapPoints[i] = static_cast<MapPoint *>(NULL);
                    }

                    if (bCreateNew)
                    {
                        cv::Mat x3D = mCurrentFrame.UnprojectStereo(i);
                        MapPoint *pNewMP = new MapPoint(x3D, pKF, mpMap);
                        pNewMP->SetDirectTrackingStatus(MapPointSource::Tracking, true);
                        pNewMP->AddObservation(pKF, i);
                        pKF->AddMapPoint(pNewMP, i);
                        pNewMP->ComputeDistinctiveDescriptors();
                        pNewMP->UpdateNormalAndDepth();
                        mpMap->AddMapPoint(pNewMP);

                        mCurrentFrame.mvpMapPoints[i] = pNewMP;
                        nPoints++;
                    } else
                    {
                        nPoints++;
                    }

                    if (vDepthIdx[j].first > mThDepth && nPoints > 100)
                        break;
                }
            }
        }

        mpLocalMapper->InsertKeyFrame(pKF);

        mpLocalMapper->SetNotStop(false);

        mnLastKeyFrameId = mCurrentFrame.mnId;
        mpLastKeyFrame = pKF;

        if (mRender)
        {
            mpMap->NotifyFramesUpdated();
        }
    }

    void Tracking::SetGLidEParams(GLideSettings *gLideSettings)
    {
        mgLideSettings=gLideSettings;

        mRender = mgLideSettings->GlideEngineParams.render;
        mMaxFramesDirect = mgLideSettings->directTrackParams.maxFramesDirect;
        mMaxRecoveryFrames = mgLideSettings->directTrackParams.maxRecoveryFrames;
        mnWarmUpFrames = mgLideSettings->directTrackParams.maxWarmup;
        mMaxBadChi2 = mgLideSettings->directTrackParams.maxBadChi2;
        mMaxDegradedChi2 = mgLideSettings->directTrackParams.maxDegradedChi2;
    }

    void Tracking::SearchLocalPoints()
    {
        // Do not search map points already matched
        for (vector<MapPoint *>::iterator vit = mCurrentFrame.mvpMapPoints.begin(), vend = mCurrentFrame.mvpMapPoints.
                             end(); vit != vend; vit++)
        {
            MapPoint *pMP = *vit;
            if (pMP)
            {
                if (pMP->isBad())
                {
                    *vit = static_cast<MapPoint *>(NULL);
                } else
                {
                    pMP->IncreaseVisible();
                    pMP->mnLastFrameSeen = mCurrentFrame.mnId;
                    pMP->mbTrackInView = false;
                }
            }
        }

        int nToMatch = 0;

        // Project points in frame and check its visibility
        for (vector<MapPoint *>::iterator vit = mvpLocalMapPoints.begin(), vend = mvpLocalMapPoints.end(); vit != vend;
             vit++)
        {
            MapPoint *pMP = *vit;
            if (pMP->mnLastFrameSeen == mCurrentFrame.mnId)
                continue;
            if (pMP->isBad())
                continue;
            // Project (this fills MapPoint variables for matching)
            if (mCurrentFrame.isInFrustum(pMP, 0.5))
            {
                pMP->IncreaseVisible();
                nToMatch++;
            }
        }

        if (nToMatch > 0)
        {
            ORBmatcher matcher(0.8);
            int th = 1;
            if (mSensor == System::RGBD)
                th = 3;
            // If the camera has been relocalised recently, perform a coarser search
            if (mCurrentFrame.mnId < mnLastRelocFrameId + 2)
                th = 5;
            matcher.SearchByProjection(mCurrentFrame, mvpLocalMapPoints, th);
        }
    }

    void Tracking::UpdateLocalMap()
    {
        // This is for visualization
        mpMap->SetReferenceMapPoints(mvpLocalMapPoints);

        if (mRender)
            mpMap->NotifyMapPointsUpdated();

        // Update
        UpdateLocalKeyFrames();
        UpdateLocalPoints();
    }

    void Tracking::UpdateLocalPoints()
    {
        mvpLocalMapPoints.clear();

        for (vector<KeyFrame *>::const_iterator itKF = mvpLocalKeyFrames.begin(), itEndKF = mvpLocalKeyFrames.end();
             itKF != itEndKF; itKF++)
        {
            KeyFrame *pKF = *itKF;
            const vector<MapPoint *> vpMPs = pKF->GetMapPointMatches();

            for (vector<MapPoint *>::const_iterator itMP = vpMPs.begin(), itEndMP = vpMPs.end(); itMP != itEndMP; itMP
                 ++)
            {
                MapPoint *pMP = *itMP;
                if (!pMP)
                    continue;
                if (pMP->mnTrackReferenceForFrame == mCurrentFrame.mnId)
                    continue;
                if (!pMP->isBad())
                {
                    mvpLocalMapPoints.push_back(pMP);
                    pMP->mnTrackReferenceForFrame = mCurrentFrame.mnId;
                }
            }
        }
    }

    void Tracking::UpdateLocalKeyFrames()
    {
        // Each map point vote for the keyframes in which it has been observed
        map<KeyFrame *, int> keyframeCounter;
        for (int i = 0; i < mCurrentFrame.N; i++)
        {
            if (mCurrentFrame.mvpMapPoints[i])
            {
                MapPoint *pMP = mCurrentFrame.mvpMapPoints[i];
                if (!pMP->isBad())
                {
                    const map<KeyFrame *, size_t> observations = pMP->GetObservations();
                    for (map<KeyFrame *, size_t>::const_iterator it = observations.begin(), itend = observations.end();
                         it != itend; it++)
                        keyframeCounter[it->first]++;
                } else
                {
                    mCurrentFrame.mvpMapPoints[i] = NULL;
                }
            }
        }

        if (keyframeCounter.empty())
            return;

        int max = 0;
        KeyFrame *pKFmax = static_cast<KeyFrame *>(NULL);

        mvpLocalKeyFrames.clear();
        mvpLocalKeyFrames.reserve(3 * keyframeCounter.size());

        // All keyframes that observe a map point are included in the local map. Also check which keyframe shares most points
        for (map<KeyFrame *, int>::const_iterator it = keyframeCounter.begin(), itEnd = keyframeCounter.end();
             it != itEnd; it++)
        {
            KeyFrame *pKF = it->first;

            if (pKF->isBad())
                continue;

            if (it->second > max)
            {
                max = it->second;
                pKFmax = pKF;
            }

            mvpLocalKeyFrames.push_back(it->first);
            pKF->mnTrackReferenceForFrame = mCurrentFrame.mnId;
        }


        // Include also some not-already-included keyframes that are neighbors to already-included keyframes
        for (vector<KeyFrame *>::const_iterator itKF = mvpLocalKeyFrames.begin(), itEndKF = mvpLocalKeyFrames.end();
             itKF != itEndKF; itKF++)
        {
            // Limit the number of keyframes
            if (mvpLocalKeyFrames.size() > 80)
                break;

            KeyFrame *pKF = *itKF;

            const vector<KeyFrame *> vNeighs = pKF->GetBestCovisibilityKeyFrames(10);

            for (vector<KeyFrame *>::const_iterator itNeighKF = vNeighs.begin(), itEndNeighKF = vNeighs.end();
                 itNeighKF != itEndNeighKF; itNeighKF++)
            {
                KeyFrame *pNeighKF = *itNeighKF;
                if (!pNeighKF->isBad())
                {
                    if (pNeighKF->mnTrackReferenceForFrame != mCurrentFrame.mnId)
                    {
                        mvpLocalKeyFrames.push_back(pNeighKF);
                        pNeighKF->mnTrackReferenceForFrame = mCurrentFrame.mnId;
                        break;
                    }
                }
            }

            const set<KeyFrame *> spChilds = pKF->GetChilds();
            for (set<KeyFrame *>::const_iterator sit = spChilds.begin(), send = spChilds.end(); sit != send; sit++)
            {
                KeyFrame *pChildKF = *sit;
                if (!pChildKF->isBad())
                {
                    if (pChildKF->mnTrackReferenceForFrame != mCurrentFrame.mnId)
                    {
                        mvpLocalKeyFrames.push_back(pChildKF);
                        pChildKF->mnTrackReferenceForFrame = mCurrentFrame.mnId;
                        break;
                    }
                }
            }

            KeyFrame *pParent = pKF->GetParent();
            if (pParent)
            {
                if (pParent->mnTrackReferenceForFrame != mCurrentFrame.mnId)
                {
                    mvpLocalKeyFrames.push_back(pParent);
                    pParent->mnTrackReferenceForFrame = mCurrentFrame.mnId;
                    break;
                }
            }
        }

        if (pKFmax)
        {
            mpReferenceKF = pKFmax;
            mCurrentFrame.mpReferenceKF = mpReferenceKF;
        }
    }

    bool Tracking::Relocalization()
    {
        // Compute Bag of Words Vector
        mCurrentFrame.ComputeBoW();

        // Relocalization is performed when tracking is lost
        // Track Lost: Query KeyFrame Database for keyframe candidates for relocalisation
        vector<KeyFrame *> vpCandidateKFs = mpKeyFrameDB->DetectRelocalizationCandidates(&mCurrentFrame);

        if (vpCandidateKFs.empty())
            return false;

        const int nKFs = vpCandidateKFs.size();

        // We perform first an ORB matching with each candidate
        // If enough matches are found we setup a PnP solver
        ORBmatcher matcher(0.75, true);

        vector<PnPsolver *> vpPnPsolvers;
        vpPnPsolvers.resize(nKFs);

        vector<vector<MapPoint *> > vvpMapPointMatches;
        vvpMapPointMatches.resize(nKFs);

        vector<bool> vbDiscarded;
        vbDiscarded.resize(nKFs);

        int nCandidates = 0;

        for (int i = 0; i < nKFs; i++)
        {
            KeyFrame *pKF = vpCandidateKFs[i];
            if (pKF->isBad())
                vbDiscarded[i] = true;
            else
            {
                int nmatches = matcher.SearchByBoW(pKF, mCurrentFrame, vvpMapPointMatches[i]);
                if (nmatches < 15)
                {
                    vbDiscarded[i] = true;
                    continue;
                } else
                {
                    PnPsolver *pSolver = new PnPsolver(mCurrentFrame, vvpMapPointMatches[i]);
                    pSolver->SetRansacParameters(0.99, 10, 300, 4, 0.5, 5.991);
                    vpPnPsolvers[i] = pSolver;
                    nCandidates++;
                }
            }
        }

        // Alternatively perform some iterations of P4P RANSAC
        // Until we found a camera pose supported by enough inliers
        bool bMatch = false;
        ORBmatcher matcher2(0.9, true);

        while (nCandidates > 0 && !bMatch)
        {
            for (int i = 0; i < nKFs; i++)
            {
                if (vbDiscarded[i])
                    continue;

                // Perform 5 Ransac Iterations
                vector<bool> vbInliers;
                int nInliers;
                bool bNoMore;

                PnPsolver *pSolver = vpPnPsolvers[i];
                cv::Mat Tcw = pSolver->iterate(5, bNoMore, vbInliers, nInliers);

                // If Ransac reachs max. iterations discard keyframe
                if (bNoMore)
                {
                    vbDiscarded[i] = true;
                    nCandidates--;
                }

                // If a Camera Pose is computed, optimize
                if (!Tcw.empty())
                {
                    Tcw.copyTo(mCurrentFrame.mTcw);

                    set<MapPoint *> sFound;

                    const int np = vbInliers.size();

                    for (int j = 0; j < np; j++)
                    {
                        if (vbInliers[j])
                        {
                            mCurrentFrame.mvpMapPoints[j] = vvpMapPointMatches[i][j];
                            sFound.insert(vvpMapPointMatches[i][j]);
                        } else
                            mCurrentFrame.mvpMapPoints[j] = NULL;
                    }

                    int nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                    if (nGood < 10)
                        continue;

                    for (int io = 0; io < mCurrentFrame.N; io++)
                        if (mCurrentFrame.mvbOutlier[io])
                            mCurrentFrame.mvpMapPoints[io] = static_cast<MapPoint *>(NULL);

                    // If few inliers, search by projection in a coarse window and optimize again
                    if (nGood < 50)
                    {
                        int nadditional = matcher2.
                                SearchByProjection(mCurrentFrame, vpCandidateKFs[i], sFound, 10, 100);

                        if (nadditional + nGood >= 50)
                        {
                            nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                            // If many inliers but still not enough, search by projection again in a narrower window
                            // the camera has been already optimized with many points
                            if (nGood > 30 && nGood < 50)
                            {
                                sFound.clear();
                                for (int ip = 0; ip < mCurrentFrame.N; ip++)
                                    if (mCurrentFrame.mvpMapPoints[ip])
                                        sFound.insert(mCurrentFrame.mvpMapPoints[ip]);
                                nadditional = matcher2.SearchByProjection(
                                    mCurrentFrame, vpCandidateKFs[i], sFound, 3, 64);

                                // Final optimization
                                if (nGood + nadditional >= 50)
                                {
                                    nGood = Optimizer::PoseOptimization(&mCurrentFrame);

                                    for (int io = 0; io < mCurrentFrame.N; io++)
                                        if (mCurrentFrame.mvbOutlier[io])
                                            mCurrentFrame.mvpMapPoints[io] = NULL;
                                }
                            }
                        }
                    }


                    // If the pose is supported by enough inliers stop ransacs and continue
                    if (nGood >= 50)
                    {
                        bMatch = true;
                        break;
                    }
                }
            }
        }

        if (!bMatch)
        {
            return false;
        } else
        {
            mnLastRelocFrameId = mCurrentFrame.mnId;
            return true;
        }
    }

    void Tracking::Reset()
    {
        cout << "System Reseting" << endl;
        if (mpGLideEngine)
        {
            mpGLideEngine->requestReset();
        }

        // Reset Local Mapping
        cout << "Reseting Local Mapper...";
        mpLocalMapper->RequestReset();
        cout << " done" << endl;

        // Reset Loop Closing
        cout << "Reseting Loop Closing...";
        mpLoopClosing->RequestReset();
        cout << " done" << endl;

        // Clear BoW Database
        cout << "Reseting Database...";
        mpKeyFrameDB->clear();
        cout << " done" << endl;

        // Clear Map (this erase MapPoints and KeyFrames)
        mpMap->clear();

        KeyFrame::nNextId = 0;
        Frame::nNextId = 0;
        mState = NO_IMAGES_YET;

        if (mpInitializer)
        {
            delete mpInitializer;
            mpInitializer = static_cast<Initializer *>(NULL);
        }

        mlRelativeFramePoses.clear();
        mlpReferences.clear();
        mlFrameTimes.clear();
        mlbLost.clear();

        //if(mpViewer)
        //    mpViewer->Release();
    }

    void Tracking::ChangeCalibration(const string &strSettingPath)
    {
        cv::FileStorage fSettings(strSettingPath, cv::FileStorage::READ);
        float fx = fSettings["Camera.fx"];
        float fy = fSettings["Camera.fy"];
        float cx = fSettings["Camera.cx"];
        float cy = fSettings["Camera.cy"];

        cv::Mat K = cv::Mat::eye(3, 3,CV_32F);
        K.at<float>(0, 0) = fx;
        K.at<float>(1, 1) = fy;
        K.at<float>(0, 2) = cx;
        K.at<float>(1, 2) = cy;
        K.copyTo(mK);

        cv::Mat DistCoef(4, 1,CV_32F);
        DistCoef.at<float>(0) = fSettings["Camera.k1"];
        DistCoef.at<float>(1) = fSettings["Camera.k2"];
        DistCoef.at<float>(2) = fSettings["Camera.p1"];
        DistCoef.at<float>(3) = fSettings["Camera.p2"];
        const float k3 = fSettings["Camera.k3"];
        if (k3 != 0)
        {
            DistCoef.resize(5);
            DistCoef.at<float>(4) = k3;
        }
        DistCoef.copyTo(mDistortionCoef);

        mbf = fSettings["Camera.bf"];

        Frame::mbInitialComputations = true;
    }

    void Tracking::InformOnlyTracking(const bool &flag)
    {
        mbOnlyTracking = flag;
    }


    // void Tracking::updateMotion(uint32_t frameID)
    // {
    //
    //     if (mGLidEState != GLidEStates::WARMUP && mState == OK && !mCurrentFrame.mTcw.empty())
    //     {
    //         float zRef = 1.0f;
    //         if (mpLastKeyFrame) zRef = mpLastKeyFrame->ComputeSceneMedianDepth(2);
    //         mMotionModel.checkResidual((float)mdt, mCurrentFrame.mTcw, zRef);
    //         mMotionModel.update(mCurrentFrame.mTcw, (float)mdt, zRef);
    //         glm::mat4 motionPose = mMotionModel.T;
    //
    //         cv::Mat motionPoseCV = cv::Mat::zeros(4,4,CV_32F);
    //         for (size_t r = 0; r < 4;++r)
    //             for (size_t c = 0; c < 4; ++c)
    //                 motionPoseCV.at<float>(r, c) = motionPose[c][r];
    //
    //         mpMap->UpdateFramePrediction(motionPoseCV);
    //         mpMap->NotifyFramesUpdated();
    //     }
    // }

} //namespace ORB_SLAM
