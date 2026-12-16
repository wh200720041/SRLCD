---
venue: IROS
year: 2020
repo: wh200720041__SRLCD
url: https://github.com/wh200720041/SRLCD
commit: 78e725b
paper: Online Visual Place Recognition via Saliency Re-identification
languages: C++, MATLAB
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/CMakeLists.txt, docker/fetch_kitti00.py, docker/demo/srlcd_kitti.cpp, docker/demo/evaluate.py, docker/demo/run_demo.sh
base_image: ubuntu:18.04
gpu_required: "no"
data: downloaded KITTI odometry 00 left grey images by HTTP range requests from the KITTI raw zip 2011_10_03_drive_0027 (demo subset frames 50-299 + 1500-1749, 126 MB; full 4541 frames, 1.2 GB) + GT poses
demo: upstream SRLCD pipeline (spectral-residual saliency, KCC region database, ORB/temporal re-identification) over KITTI 00 frames, loop frames scored against GT poses
run_command: docker build -t osrr/wh200720041__srlcd:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -u $(id -u):$(id -g) -v $PWD/data:/data osrr/wh200720041__srlcd:demo
result: partial
result_detail: "Full KITTI 00 (4541 frames): 510 loop frames, precision 1.000, recall 0.560 (GT = frame >500 older within 10 m; 0.616 vs the authors' hard-coded GT ranges), 150 ms/frame on 3 CPUs; authors' bundled saliency2.txt scores 1.000/0.593 on the same GT (455 of its 540 frames also detected here), paper figure ~0.70 at precision 1; demo subset: 42/42 TP, recall 0.424"
fixes: Linux CMake build for the Visual Studio-only project (docker/CMakeLists.txt); DBoW3 built from source (pinned 1cc587b) for the unused <DBoW3.h> include, header dir added to include path; -include Eigen/Dense (Util.h includes opencv2/core/eigen.hpp before Eigen); headless driver srlcd_kitti.cpp replaces main.cpp's hard-coded Windows video path and final while(1) (same pipeline and parameters, PNG input with original frame numbers); KITTI data fetched per-PNG via HTTP range requests; cmake 3.10 has no -S/-B
image_size: 1.06 GB
build_minutes: 2
work_minutes: 80
date: "2026-12-16"
---

## Summary

SRLCD is a Windows/Visual Studio 2017 C++ project (OpenCV, Eigen, FFTW) for visual loop-closure detection by
saliency-region re-identification. It was built on Ubuntu 18.04 / OpenCV 3.2 with an added CMake file (all upstream
sources compile unchanged, including `main.cpp`) and run headless on KITTI odometry sequence 00, the sequence
hard-coded in `main.cpp`. On the full sequence it detects 510 loop frames, all of them true loops (precision 1.000),
recall 0.560 against a pose-based ground truth (0.616 against the authors' own ground-truth frame ranges in
`main.cpp`), at 150 ms/frame on 3 CPU cores. The authors' bundled result file `DBoW/saliency2.txt` scores 1.000 /
0.593 on the same ground truth, and 455 of its 540 loop frames are also found here. The paper's PR figure shows
recall ~0.70 at precision 1 for KITTI 00; the exact ground-truth definition is not in the repo.
All runs were CPU only with `--cpus=3`, builds with `make -j3`.

## Repository

- `src/`: `main.cpp` (experiment loop over the authors' local video `../../../Dataset/KITTI/sequence00//KITTI1_grey.avi`,
  ends with `while (1);`), `saliency_detection.*` (spectral residual + region filters), `kcc.*` (KCC database,
  train/test, similarity gates), `saliency_region.*`, `Util.*` (FFTW fft/ifft), `LoopClass.*`; leftover
  `correlation_flow_node.cpp` (ROS, not part of the method).
- `DBoW/`: authors' result text files (`saliency*.txt` "t1=.. coincides with t2=..", per-frame times) and MATLAB scripts
  (`count_recall_rate.m`, `display.m` with Windows paths), plus Windows build artefacts (`Debug/`, `x64/`).
- No data, no Linux build files, no Docker.

## Steps

1. Read README and sources. The only runnable program is `main.cpp`, hard-wired to a KITTI 00 grey video that is not
   distributed. The `Util.h` include of `DBoW3.h`/`DescManip.h` is unused, but required to compile.
2. Data: KITTI odometry 00 == raw drive 2011_10_03_drive_0027 (18 GB zip). `docker/fetch_kitti00.py` reads the zip
   central directory once and then each left grey PNG (`image_00`) with one HTTP range request (16 threads), plus
   `data_odometry_poses.zip` -> `poses_00.txt`. Default subset 50-299 + 1500-1749 (126 MB, ~1 min; contains the
   first revisit 1550-1648 -> 111-208); `all` = 4541 frames (1.2 GB, ~12 min; one request needed retries).
3. `docker/CMakeLists.txt`: `srlcd_core` from the upstream sources, `srlcd_upstream` (upstream `main.cpp`, build check)
   and `srlcd_kitti`. Errors fixed: `cmake -S/-B` not in cmake 3.10 -> `mkdir build && cmake ..`;
   `fatal error: DBoW3.h: No such file or directory` (DBoW3 installs into `include/DBoW3/`) -> `find_path(... PATH_SUFFIXES DBoW3)`;
   `-include Eigen/Dense` added because `Util.h` includes `opencv2/core/eigen.hpp` before Eigen. Build ~2 min.
4. `docker/demo/srlcd_kitti.cpp`: copy of the `main.cpp` per-frame loop (saliency_extraction -> salience_filtering ->
   query_database -> temporal_reidentification / similarity > 0.6 + ORB feature matching > 20 good matches) with the
   upstream classes and parameters; reads `NNNNNN.png` keeping original frame numbers (so the 500-frame gap also
   works on the subset), writes `frame loop matched_frame time_ms`, exits. Changes vs upstream: grey PNG read directly
   (upstream reads BGR video frames and converts), a bounds check for frames < 4 in the temporal test, and empty
   descriptor / single-neighbour guards in the ORB matching.
5. `docker/demo/evaluate.py`: a processed frame is a GT loop frame if a processed frame more than 500 frames older is
   within 10 m (KITTI poses); frame-level precision/recall; PASS if >= 1 TP and precision >= 0.95.
6. Subset demo (auto-fetch into an empty mounted folder): PASS, 42 loop frames 1591-1634, all TP, matched database frames
   150-191 all within 10 m; recall 0.424 (99 GT frames). Re-run as non-root with `-u $(id -u):$(id -g)`: same result.
7. Full sequence (mounted read-only): PASS, see Result (about 12 min). Per revisit: 1550-1648: 42/99; 3262-3856: 384/595;
   4418-4540: 84/123; 1384-1421 (0/38) and 2422-2477 (0/56) not detected, and the authors' `saliency2.txt` also has 0 there.
8. Authors' MATLAB `DBoW/count_recall_rate.m` run in Octave 9.4 (`gnuoctave/octave:9.4.0`) on the bundled
   `saliency2.txt`: `final_num = 540`, matching my count of its distinct loop frames.

## Result

Full sequence (`-v <data_all>:/data:ro`):

```
[srlcd] 4541 frames (0..4540) from /data/image_0
...
[srlcd] frame 4540 regions=3 db=9674 LOOP with 596 (355.636 ms)
[srlcd] total object number 9674
[srlcd] loop frames 510 / 4541
[srlcd] average time=150.207ms
[eval] frames=4541 gt_loop_frames=911 detected=510 TP=510 FP=0 FN=401
[eval] precision=1.000 recall=0.560 (radius 10 m, gap 500 frames)
[eval] matched database frame within 10 m for 419/510 detections
[eval] average time per frame 150.2 ms
[demo] RESULT: PASS (precision 1.000, recall 0.560)
```

Default demo (subset):

```
[srlcd] 500 frames (50..1749) from /data/image_0
[srlcd] frame 1591 regions=2 db=895 LOOP with 150 (112.855 ms)
...
[srlcd] frame 1634 regions=6 db=992 LOOP with 184 (99.6751 ms)
[srlcd] loop frames 42 / 500
[eval] frames=500 gt_loop_frames=99 detected=42 TP=42 FP=0 FN=57
[eval] precision=1.000 recall=0.424 (radius 10 m, gap 500 frames)
[demo] RESULT: PASS (precision 1.000, recall 0.424)
```

Recall on the full sequence for other GT radii (precision 1.000 in all cases): 5 m 0.634, 15 m 0.516, 20 m 0.487;
against the authors' hard-coded GT ranges in `geometry_reidentification_gt()` (1570-1634, 2345-2459, 3288-3844,
4450-4540; 828 frames): 510 TP, 0 FP, recall 0.616.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/wh200720041__SRLCD.git
cd wh200720041__SRLCD
docker build -t osrr/wh200720041__srlcd:demo .
# demo subset (fetched on first run, 126 MB)
mkdir -p data && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -u $(id -u):$(id -g) -v $PWD/data:/data osrr/wh200720041__srlcd:demo
# whole sequence 00 (1.2 GB, ~12 min download, ~12 min run)
python3 -I docker/fetch_kitti00.py <data_all> all
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void -u $(id -u):$(id -g) -v <data_all>:/data:ro osrr/wh200720041__srlcd:demo
```

Set `OUT_DIR` (with a mounted folder) to keep `srlcd_result.txt`; `RADIUS` changes the GT radius (default 10 m).

## Limitations / notes

- Only KITTI 00 was run (the sequence in `main.cpp`); the paper also reports KITTI 02/05/07, Oxford RobotCar, TUM
  freiburg3, CityCenter and NewCollege, which need other loaders and per-dataset parameters not in the repo.
- The paper's curve is a PR curve; the code has one fixed operating point, so only one point (precision 1.000) is
  reproduced. Recall 0.56-0.62 depends on the GT definition (not given in the repo) and is a little below the
  figure's ~0.70, but close to the authors' own bundled result file (0.593 on the same GT).
- The demo uses the raw-drive images (1242x375) instead of the authors' video made from the odometry images
  (1241x376); `srlcd_upstream` (upstream `main.cpp`) is built but not run, because it needs that video at a fixed
  relative path and never exits.
- Times (150 ms/frame, growing to ~350 ms near the end as the database reaches 9674 regions) are on 3 cores of a
  shared host; the paper reports ~240 ms average.
- The DBoW/HALOC/HBST/iBoW comparisons are in a separate repository (VRP_Comparison) and were not run.

## Reviewer note (main session, 2026-12-16)
Downgraded from success to partial. The upstream sources compile on Linux unchanged, and on full KITTI 00 they reach precision 1.000. But recall is 0.560 (0.616 against the authors' hard-coded GT ranges), below the paper figure's ~0.70 at precision 1. The GT definition and the scoring are our own; the repo gives none. The run used our own driver: upstream main.cpp reads a hard-coded Windows video path and ends in while(1). Images came from KITTI raw, not the authors' video. Only KITTI 00 and one operating point were run; the other datasets and the baselines were not. The authors' bundled saliency2.txt scores 1.000/0.593 on the same GT, which agrees with our run.
