# GLidE-SLAM
### GL-Accelerated Indirect-Direct Embedded SLAM

**Nearly 10× higher frame rates than ORB-SLAM2 on embedded hardware. No CUDA. No Pangolin. Just OpenGL ES.**

📄 [Paper (IROS 2026)](https://arxiv.org/abs/2607.16897)

GLidE-SLAM is a monocular hybrid Visual SLAM framework built for embedded devices. It is the first complete direct photometric pose estimator running entirely on compute shaders for embedded devices, delivering nearly 10× higher frame rates than the CPU-only baseline while maintaining trajectory accuracy.

## ✨ Highlights

- ⚡ **GPU-accelerated direct photometric tracking** on intermediate frames
- 🌍 **Vendor-agnostic**: pure OpenGL ES 3.1 compute shaders, so it runs on Mali, NVIDIA, AMD and more, with no CUDA required
- 🧠 **Smart CPU-GPU workload separation**: tracking is offloaded to the GPU, freeing the CPU for mapping and backend processes
- 🎨 **Our own 3D rendering engine**: we replaced Pangolin from the original ORB-SLAM2 with a lightweight viewer on the same OpenGL ES 3.1 stack as the tracker. No more Pangolin build and dependency headaches.

## 🚀 Performance

Maximum speedup over ORB-SLAM2 (median frame processing time) reported in the paper:

| Platform | Max speedup |
|---|---|
| NVIDIA Jetson Orin Nano | **9.6×** |
| Radxa Zero 3W (RK3566, Mali-G52) | **2.9×** |
| Laptop (AMD Ryzen AI 9 HX 370, RTX 4060 mobile) | **2.8×** |

## 🎯 Built For

- Autonomous robots and drones
- Wearable AR/VR systems
- Multi-robot systems
- Commodity embedded hardware

Broader hardware validation across additional embedded platforms is ongoing.

## 🔭 Coming Next

GLidE-SLAM is currently a purely monocular visual SLAM system. IMU integration is in progress, turning it into a high-performance visual-inertial SLAM (VI-SLAM) system.


> [!NOTE]
> This repository contains the latest version of GLidE-SLAM, which includes improvements made after the experiments reported in the paper. Performance may therefore differ from the published results. The exact code version used for the paper's evaluation is available from the authors on request.

## Installation

### Quick Install (Debian 12 / Ubuntu 22.04+)
```bash
git clone https://github.com/capsMD/GLidE-SLAM.git
cd GLidE-SLAM
sudo apt update
./install_dependencies.sh
./build.sh
```

The dependency script uses `sudo` and installs packages with `apt`. The build script builds the bundled libraries and extracts the included `Vocabulary/ORBvoc.txt.tar.gz` to `Vocabulary/ORBvoc.txt`; no separate vocabulary download is needed. Run the commands from the repository root. The build requires a C++11 compiler, CMake, OpenCV 4, Eigen, SDL2, GLM, OpenGL/EGL and OpenGL ES development libraries. Other systems require equivalent packages installed manually.

### Requirements

- **OpenGL ES 3.1+** capable GPU
- For embedded platforms: Mali, VideoCore, or similar with compute shader support

Verify GPU support:
```bash
eglinfo | grep "OpenGL ES"
# Should show: OpenGL ES 3.1 or higher
```

#### Build
```bash
# Clone repository
git clone https://github.com/capsMD/GLidE-SLAM.git
cd GLidE-SLAM

# Build everything
./build.sh
```

This will:
1. Build DBoW2 in `Thirdparty/DBoW2/`
2. Build g2o in `Thirdparty/g2o/`
3. Extract vocabulary file
4. Build `libGLidE_SLAM.so` in `lib/`
5. Build example executables in `Examples/Monocular/`

## Usage

### TUM Dataset Example
```bash
./Examples/Monocular/mono_tum \
  Vocabulary/ORBvoc.txt \
  Examples/Monocular/TUM1.yaml \
  /path/to/rgbd_dataset_freiburg1_xyz
```

### EuRoC Dataset Example
```bash
./Examples/Monocular/mono_euroc \
  Vocabulary/ORBvoc.txt \
  Examples/Monocular/EuRoC.yaml \
  /path/to/MH_01_easy/mav0/cam0/data \
  Examples/Monocular/EuRoC_TimeStamps/MH01.txt
```

## License

GLidE-SLAM is distributed under the GNU General Public License version 3. See [LICENSE](LICENSE). Bundled third-party components retain their own copyright notices and licenses; see [DBoW2's license](Thirdparty/DBoW2/LICENSE.txt) and [g2o's license](Thirdparty/g2o/license-bsd.txt).

GLidE-SLAM extends ORB-SLAM2 with GPU-accelerated direct photometric tracking and changes to the tracking and application code. Original ORB-SLAM2 notices are retained in the relevant files; modified files identify the GLidE-SLAM changes and their last recorded change dates.

## Citation

Carlos A. Pinheiro de Sousa, Heiko Hamann, and Oliver Deussen. “GLidE-SLAM: GL-Accelerated Indirect-Direct Embedded SLAM.” IROS 2026; preprint: https://arxiv.org/abs/2607.16897

Raúl Mur-Artal and Juan D. Tardós. “ORB-SLAM2: an Open-Source SLAM System for Monocular, Stereo, and RGB-D Cameras.” IEEE Transactions on Robotics, 33(5), 1255–1262, 2017. https://doi.org/10.1109/TRO.2017.2705103

## Acknowledgments

GLidE-SLAM extends [ORB-SLAM2](https://github.com/raulmur/ORB_SLAM2) by Raúl Mur-Artal and collaborators.
