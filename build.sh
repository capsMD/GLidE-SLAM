#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jobs="${BUILD_JOBS:-2}"

echo "Configuring and building Thirdparty/DBoW2 ..."
cmake -S Thirdparty/DBoW2 -B Thirdparty/DBoW2/build -DCMAKE_BUILD_TYPE=Release
cmake --build Thirdparty/DBoW2/build --parallel "$jobs"

echo "Configuring and building Thirdparty/g2o ..."
cmake -S Thirdparty/g2o -B Thirdparty/g2o/build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS="-DEIGEN_DONT_VECTORIZE -DEIGEN_DISABLE_UNALIGNED_ARRAY_ASSERT"
cmake --build Thirdparty/g2o/build --parallel "$jobs"

echo "Uncompressing vocabulary ..."
if [[ ! -f Vocabulary/ORBvoc.txt ]]; then
  tar -xzf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary
fi

echo "Configuring and building GLidE-SLAM ..."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DGLIDE_PLATFORM_RADXA=OFF -DGLIDE_PLATFORM_JETSON=OFF
cmake --build build --parallel "$jobs"
