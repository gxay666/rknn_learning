#!/bin/bash
set -e
export PATH=/opt/tool_chain/gcc-arm-10.3-2021.07-x86_64-aarch64-none-linux-gnu/bin:$PATH
rm -rf build

cmake -S . -B build \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_CXX_COMPILER=aarch64-rockchip1031-linux-gnu-g++

cmake --build build -j8
cmake --install build
echo "✅ 打包完成！部署目录: $PWD/install"