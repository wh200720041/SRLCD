# SRLCD (IROS 2020, "Online Visual Place Recognition via Saliency Re-identification") on Linux, CPU only.
#
# Upstream is a Visual Studio 2017 project (OpenCV 3, Eigen, FFTW, DBoW3 headers). This image builds the
# upstream sources with CMake/g++ on Ubuntu 18.04 (OpenCV 3.2):
#   srlcd_upstream  upstream src/main.cpp unchanged (build check only: it opens the authors' local video
#                   path and ends with `while (1);`)
#   srlcd_kitti     docker/demo/srlcd_kitti.cpp: the same per-frame pipeline on a folder of PNGs, headless,
#                   self-terminating, one result line per frame
# The demo runs srlcd_kitti on KITTI odometry sequence 00 (left grey camera) and scores the detected loop
# frames against the KITTI ground-truth poses (docker/demo/evaluate.py), printing `[demo] RESULT: PASS|FAIL`.
#
# Build:
#   docker build -t osrr/wh200720041__srlcd:demo .
# Demo (fetches frames 50-299 and 1500-1749 of KITTI 00, ~120 MB, into the mounted folder on first run):
#   mkdir -p data && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -u $(id -u):$(id -g) -v $PWD/data:/data \
#       osrr/wh200720041__srlcd:demo
# Whole sequence (4541 frames, ~1.1 GB; about 10-20 min of CPU):
#   python3 -I docker/fetch_kitti00.py data_all all
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -u $(id -u):$(id -g) -v $PWD/data_all:/data osrr/wh200720041__srlcd:demo
FROM ubuntu:18.04

ARG DEBIAN_FRONTEND=noninteractive
ARG DBOW3_COMMIT=1cc587bbfc08c0adb0ea2d00d81ad6cd4103ce39
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates pkg-config \
        libopencv-dev libeigen3-dev libfftw3-dev \
        python3 python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# DBoW3: upstream Util.h includes <DBoW3.h> and <DescManip.h> (headers only are used)
RUN git clone https://github.com/rmsalinas/DBow3.git /opt/DBow3 \
    && git -C /opt/DBow3 checkout ${DBOW3_COMMIT} \
    && mkdir /opt/DBow3/build && cd /opt/DBow3/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_UTILS=OFF -DUSE_CONTRIB=OFF \
    && make -j3 install && cd / \
    && rm -rf /opt/DBow3 && ldconfig

COPY src /opt/srlcd/src
COPY docker/CMakeLists.txt /opt/srlcd/CMakeLists.txt
COPY docker/demo/srlcd_kitti.cpp /opt/srlcd/demo/srlcd_kitti.cpp
RUN mkdir /opt/srlcd/build && cd /opt/srlcd/build \
    && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j3 \
    && install -m 755 /opt/srlcd/build/srlcd_kitti /opt/srlcd/build/srlcd_upstream /usr/local/bin/

COPY docker/fetch_kitti00.py docker/demo/evaluate.py docker/demo/run_demo.sh /opt/srlcd/
RUN useradd -m -u 1000 srlcd && mkdir -p /data && chown srlcd /data
USER srlcd
WORKDIR /home/srlcd
CMD ["/opt/srlcd/run_demo.sh"]
