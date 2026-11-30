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
// Created by caps on 8/14/26.
//

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <thread>
#include <vector>

#include <opencv2/core/core.hpp>

#include <System.h>
#include "GLideIO.h"
#include "TrackType.h"

using namespace std;

static bool gShouldStop = false;

static void signalHandler(int)
{
    gShouldStop = true;

}

static void printUsage(const char* program)
{
    cerr << endl
         << "Usage: " << program << " path_to_vocabulary path_to_settings "
         << "[width height fps camera_index max_frames]" << endl
         << endl
         << "Default camera width/height/fps are read from path_to_settings." << endl
         << "camera_index defaults to 0 and max_frames defaults to 0." << endl
         << "max_frames=0 means run until interrupted." << endl;
}

static bool loadCameraCaptureSettings(const string& settingsPath, int& width, int& height, int& fps)
{
    cv::FileStorage settings(settingsPath, cv::FileStorage::READ);
    if (!settings.isOpened())
    {
        cerr << "Failed to open settings file: " << settingsPath << endl;
        return false;
    }

    width = static_cast<int>(settings["Camera.width"]);
    height = static_cast<int>(settings["Camera.height"]);
    fps = static_cast<int>(static_cast<float>(settings["Camera.fps"]));

    if (width <= 0 || height <= 0 || fps <= 0)
    {
        cerr << "Invalid camera capture settings in " << settingsPath << endl;
        cerr << "Required: Camera.width, Camera.height, Camera.fps" << endl;
        return false;
    }

    return true;
}

int main(int argc, char **argv)
{
    if (argc != 3 && argc != 8)
    {
        printUsage(argv[0]);
        return 1;
    }

    int width = 0;
    int height = 0;
    int fps = 0;
    int cameraIndex = 0;
    int maxFrames = 0;
    float trackingFPS = 0.0f;

    if (!loadCameraCaptureSettings(argv[2], width, height, fps))
        return 1;

    if (argc == 8)
    {
        width = std::atoi(argv[3]);
        height = std::atoi(argv[4]);
        fps = std::atoi(argv[5]);
        cameraIndex = std::atoi(argv[6]);
        maxFrames = std::atoi(argv[7]);
    }

    if (width <= 0 || height <= 0 || fps <= 0 || cameraIndex < 0 || maxFrames < 0)
    {
        printUsage(argv[0]);
        return 1;
    }

    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);

    RunTimeStats* runTimeStats = new RunTimeStats();

    ORB_SLAM2::System SLAM(argv[1], argv[2], ORB_SLAM2::System::MONOCULAR, true, runTimeStats);

    InputFromStream inputStream(InputFromStream::WEB, width, height, fps, cameraIndex);
    if (!inputStream.isOpen())
    {
        cerr << "Failed to open camera index " << cameraIndex
             << " at " << width << "x" << height << "@" << fps << endl;
        return 1;
    }

    cout << endl << "-------" << endl;
    cout << "Start processing camera stream ..." << endl;
    cout << "Camera index: " << cameraIndex << endl;
    cout << "Requested size: " << width << "x" << height << "@" << fps << endl;

    vector<float> vTimesTrack;
    vector<double> vTimestamps;
    vector<TrackSample> vTrackSamples;

    cv::Mat im;
    double timestamp = 0.0;
    int frameCount = 0;
    int droppedFrames = 0;

    float elapsedTime = 0.0f;
    int elapsedFrames = 0;


    while (!gShouldStop && inputStream.isOpen())
    {
        inputStream.getNextFrame(im, timestamp);

        if (im.empty())
        {
            droppedFrames++;
            continue;
        }

        // cv::imshow("Input Camera", im);
        // const int key = cv::waitKey(1);
        // if (key == 27 || key == 'q')
        //     break;

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t1 = std::chrono::monotonic_clock::now();
#endif

        cv::Mat Tcw = SLAM.TrackMonocular(im, timestamp);

        const int state = SLAM.GetTrackingState();
        const std::vector<cv::KeyPoint> keys = SLAM.GetTrackedKeyPointsUn();
        const std::vector<ORB_SLAM2::MapPoint*> mps = SLAM.GetTrackedMapPoints();

        int validMps = 0;
        for (size_t i = 0; i < mps.size(); ++i)
        {
            if (mps[i])
                validMps++;
        }

        if (frameCount % fps == 0)
        {
            cout << "FPS: " << trackingFPS
                 << "state: " << state
                 << " keypoints: " << keys.size()
                 << " map_points: " << validMps
                 << " pose_empty: " << Tcw.empty()
                 << endl;
        }

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t2 = std::chrono::monotonic_clock::now();
#endif

        const double ttrack = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();

        vTimesTrack.push_back(static_cast<float>(ttrack));
        vTimestamps.push_back(timestamp);
        vTrackSamples.push_back(SLAM.GetLastTrackSample());

        elapsedTime += ttrack;
        elapsedFrames ++;

        if (elapsedTime > 2.0)
        {
            trackingFPS = static_cast<float>(elapsedFrames) / elapsedTime;
            elapsedTime = 0.0;
            elapsedFrames = 0;

            if (runTimeStats)
                runTimeStats->trackingFPS.store(trackingFPS);
        }

        frameCount++;

        if (frameCount % fps == 0)
        {
            cout << "Processed frames: " << frameCount
                 << " last_track_s: " << ttrack << endl;
        }

        if (maxFrames > 0 && frameCount >= maxFrames)
            break;
    }

    inputStream.close();

    std::ofstream fTrack("tracking_log.csv", std::ios::out | std::ios::trunc);
    if (fTrack.is_open())
    {
        fTrack << "index,timestamp,track_s,track_type,frame_id,chi2\n";
        for (size_t i = 0; i < vTimesTrack.size(); ++i)
        {
            const TrackSample& s = vTrackSamples[i];
            const int typeInt = (s.kind == TrackType::Direct) ? 0 : 1;
            fTrack << i << "," << vTimestamps[i] << "," << vTimesTrack[i] << ","
                   << typeInt << "," << s.frameID << "," << s.chi2 << "\n";
        }
        fTrack.close();
    }

    if (!vTimesTrack.empty())
    {
        vector<float> sortedTimes = vTimesTrack;
        sort(sortedTimes.begin(), sortedTimes.end());

        float totalTime = 0.0f;
        for (size_t i = 0; i < sortedTimes.size(); ++i)
            totalTime += sortedTimes[i];

        cout << "-------" << endl << endl;
        cout << "total processed frames: " << frameCount << endl;
        cout << "dropped empty frames: " << droppedFrames << endl;
        cout << "median tracking time: " << sortedTimes[sortedTimes.size() / 2] << endl;
        cout << "mean tracking time: " << totalTime / sortedTimes.size() << endl;
    }




    SLAM.SaveTrajectoryTUM("FrameTrajectory.txt");
    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");
    SLAM.Shutdown();


    //exit
    if (runTimeStats)
        delete runTimeStats;
    runTimeStats = nullptr;


    return 0;
}
