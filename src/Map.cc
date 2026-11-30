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
* GLidE-SLAM modifications (last recorded change: 2026-03-09).
* Copyright (C) 2025-2026 Carlos Pinheiro / University of Konstanz
*/

#include "Map.h"

#include<mutex>

namespace ORB_SLAM2
{

Map::Map():mnMaxKFid(0),mnBigChangeIdx(0)
{
    //mFramePrediction = new FrameDirect();
    cv::Mat pose = cv::Mat::ones(4,4,CV_32F);
    //mFramePrediction->SetPose(pose);
}

void Map::AddKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexMap);
    mspKeyFrames.insert(pKF);
    if(pKF->mnId>mnMaxKFid)
        mnMaxKFid=pKF->mnId;

    ORB_SLAM2::FramePose framePose;
    framePose.mFrameId = pKF->mnId;
    framePose.mPose = pKF->GetPoseInverse();
    mspKFrames.push_back(framePose);
    if (mspKFrames.size() > mMaxTweenFrames)
        mspKFrames.pop_front();
}

void Map::AddTweenFrame(const FramePose &pose)
{
    unique_lock<mutex> lock(mMutexMap);
    mspTweenFrames.push_back(pose);
    if (mspTweenFrames.size() > mMaxTweenFrames)
        mspTweenFrames.pop_front();
}

void Map::AddDirectTweenFrame(const FramePose &pose)
{
    unique_lock<mutex> lock(mMutexMap);
    mspTweenDirectFrames.push_back(pose);
    mspTweenDirectFrames.push_back(pose);
    if (mspTweenDirectFrames.size() > mMaxTweenFrames)
        mspTweenDirectFrames.pop_front();
}

void Map::ClearTweenFrames()
{
    unique_lock<mutex> lock(mMutexMap);
    mspTweenFrames.clear();
    mspTweenDirectFrames.clear();
}

void Map::AddMapPoint(MapPoint *pMP)
{
    unique_lock<mutex> lock(mMutexMap);
    mspMapPoints.insert(pMP);
}

void Map::EraseMapPoint(MapPoint *pMP)
{
    unique_lock<mutex> lock(mMutexMap);
    mspMapPoints.erase(pMP);

    // TODO: This only erase the pointer.
    // Delete the MapPoint
}

void Map::EraseKeyFrame(KeyFrame *pKF)
{
    unique_lock<mutex> lock(mMutexMap);
    mspKeyFrames.erase(pKF);

    // TODO: This only erase the pointer.
    // Delete the MapPoint
}

void Map::SetReferenceMapPoints(const vector<MapPoint *> &vpMPs)
{
    unique_lock<mutex> lock(mMutexMap);
    mvpReferenceMapPoints = vpMPs;
}

void Map::InformNewBigChange()
{
    unique_lock<mutex> lock(mMutexMap);
    mnBigChangeIdx++;
}

int Map::GetLastBigChangeIdx()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnBigChangeIdx;
}

vector<KeyFrame*> Map::GetAllKeyFrames()
{
    unique_lock<mutex> lock(mMutexMap);
    return vector<KeyFrame*>(mspKeyFrames.begin(),mspKeyFrames.end());
}

const std::deque<FramePose> Map::GetKFrames()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspKFrames;
}

const std::deque<FramePose> Map::GetTweenFrames()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspTweenFrames;
}

const std::deque<FramePose> Map::GetDirectTweenFrames()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspTweenDirectFrames;
}

vector<MapPoint*> Map::GetAllMapPoints()
{
    unique_lock<mutex> lock(mMutexMap);
    return vector<MapPoint*>(mspMapPoints.begin(),mspMapPoints.end());
}

uint32_t Map::MapPointsInMap()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspMapPoints.size();
}

uint32_t Map::KeyFramesInMap()
{
    unique_lock<mutex> lock(mMutexMap);
    return mspKeyFrames.size();
}

vector<MapPoint*> Map::GetReferenceMapPoints()
{
    unique_lock<mutex> lock(mMutexMap);
    return mvpReferenceMapPoints;
}

uint32_t Map::GetMaxKFid()
{
    unique_lock<mutex> lock(mMutexMap);
    return mnMaxKFid;
}

void Map::clear()
{
    for(set<MapPoint*>::iterator sit=mspMapPoints.begin(), send=mspMapPoints.end(); sit!=send; sit++)
        delete *sit;

    for(set<KeyFrame*>::iterator sit=mspKeyFrames.begin(), send=mspKeyFrames.end(); sit!=send; sit++)
        delete *sit;

    mspMapPoints.clear();
    mspKeyFrames.clear();
    mnMaxKFid = 0;
    mvpReferenceMapPoints.clear();
    mvpKeyFrameOrigins.clear();
}
//
// void Map::UpdateFramePrediction(const cv::Mat &pose)
// {
//     mFramePrediction->SetPose(pose);
// }
//
// const FrameDirect* Map::GetFramePrediction()
// {
//     unique_lock<mutex> lock(mMutexMap);
//     return mFramePrediction;
// }
} //namespace ORB_SLAM