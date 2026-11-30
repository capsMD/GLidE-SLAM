/**
* This file is part of ORB-SLAM2.
*
* Copyright (C) 2014-2016 Raul Mur-Artal <raulmur at unizar dot es> (University of Zaragoza)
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
* Adapted for GLidE-SLAM (last recorded change: 2026-09-24).
* Copyright (C) 2025-2026 Carlos Pinheiro / University of Konstanz
*/

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

#include <opencv2/core/core.hpp>

#include <System.h>
#include "TrackType.h"

using namespace std;

bool FileExists(const string &strFile);
string JoinPath(const string &strPath, const string &strName);
void LoadImages(const string &strFile, vector<string> &vstrImageFilenames,
                vector<double> &vTimestamps);

int main(int argc, char **argv)
{
    if(argc != 4 && argc != 5)
    {
        cerr << endl << "Usage: ./mono_sim path_to_vocabulary path_to_settings path_to_sequence [path_to_poses]" << endl;
        cerr << "Default layout: path_to_sequence/images/*.png and path_to_sequence/poses.txt" << endl;
        return 1;
    }

    const string strSequencePath = string(argv[3]);
    const string strPoseFile = (argc == 5) ? string(argv[4]) : JoinPath(strSequencePath, "poses.txt");
    string strImagePath = JoinPath(strSequencePath, "images");

    vector<string> vstrImageFilenames;
    vector<double> vTimestamps;
    LoadImages(strPoseFile, vstrImageFilenames, vTimestamps);

    const int nImages = vstrImageFilenames.size();
    if(nImages == 0)
    {
        cerr << endl << "No images found in pose file: " << strPoseFile << endl;
        return 1;
    }

    if(!FileExists(JoinPath(strImagePath, vstrImageFilenames[0])))
    {
        strImagePath = strSequencePath;
    }

    ORB_SLAM2::System SLAM(argv[1], argv[2], ORB_SLAM2::System::MONOCULAR, true);

    vector<float> vTimesTrack;
    vTimesTrack.resize(nImages);

    vector<TrackSample> vTrackSamples;
    vTrackSamples.resize(nImages);

    cout << endl << "-------" << endl;
    cout << "Start processing sequence ..." << endl;
    cout << "Images in the sequence: " << nImages << endl << endl;

    cv::Mat im;
    int ni;
    for(ni = 0; ni < nImages; ni++)
    {
        const string imagePath = JoinPath(strImagePath, vstrImageFilenames[ni]);
        im = cv::imread(imagePath, cv::IMREAD_UNCHANGED);
        const double tframe = vTimestamps[ni];

        if(im.empty())
        {
            cerr << endl << "Failed to load image at: " << imagePath << endl;
            return 1;
        }

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t1 = std::chrono::monotonic_clock::now();
#endif

        SLAM.TrackMonocular(im, tframe);

#ifdef COMPILEDWITHC11
        std::chrono::steady_clock::time_point t2 = std::chrono::steady_clock::now();
#else
        std::chrono::monotonic_clock::time_point t2 = std::chrono::monotonic_clock::now();
#endif

        const double ttrack = std::chrono::duration_cast<std::chrono::duration<double> >(t2 - t1).count();

        vTimesTrack[ni] = ttrack;
        vTrackSamples[ni] = SLAM.GetLastTrackSample();
    }

    ofstream fTrack("tracking_log.csv", ios::out | ios::trunc);
    if(fTrack.is_open())
    {
        fTrack << "index,timestamp,track_s,track_type,frame_id,chi2\n";
        for(int i = 0; i < nImages; ++i)
        {
            const TrackSample& s = vTrackSamples[i];
            const int typeInt = (s.kind == TrackType::Direct) ? 0 : 1;
            fTrack << i << "," << vTimestamps[i] << "," << vTimesTrack[i] << ","
                   << typeInt << "," << s.frameID << "," << s.chi2 << "\n";
        }
        fTrack.close();
    }

    sort(vTimesTrack.begin(), vTimesTrack.end());
    float totaltime = 0;
    for(int ni = 0; ni < nImages; ni++)
    {
        totaltime += vTimesTrack[ni];
    }

    cout << "-------" << endl << endl;
    cout << "total processed frames: " << ni << endl;
    cout << "median tracking time: " << vTimesTrack[nImages / 2] << endl;
    cout << "mean tracking time: " << totaltime / nImages << endl;

    SLAM.SaveTrajectoryTUM("FrameTrajectory.txt");

    std::this_thread::sleep_for(std::chrono::milliseconds(5000));
    SLAM.SaveKeyFrameTrajectoryTUM("KeyFrameTrajectory.txt");

    SLAM.Shutdown();
    std::this_thread::sleep_for(std::chrono::milliseconds(5000));

    return 0;
}

bool FileExists(const string &strFile)
{
    ifstream f(strFile.c_str());
    return f.good();
}

string JoinPath(const string &strPath, const string &strName)
{
    if(strPath.empty() || strPath[strPath.size() - 1] == '/')
        return strPath + strName;

    return strPath + "/" + strName;
}

void LoadImages(const string &strFile, vector<string> &vstrImageFilenames, vector<double> &vTimestamps)
{
    ifstream f;
    f.open(strFile.c_str());

    if(!f.is_open())
    {
        cerr << endl << "Failed to open pose file: " << strFile << endl;
        return;
    }

    string frameId;
    double timestamp;
    double px, py, pz;
    double qx, qy, qz, qw;

    while(f >> frameId >> timestamp >> px >> py >> pz >> qx >> qy >> qz >> qw)
    {
        vTimestamps.push_back(timestamp);
        vstrImageFilenames.push_back(frameId + ".png");
    }
}
