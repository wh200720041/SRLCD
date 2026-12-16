#!/bin/bash
# Run SRLCD on KITTI odometry sequence 00 images and score the loop detections.
#   DATA_DIR  folder with image_0/NNNNNN.png and poses_00.txt (docker/fetch_kitti00.py); default /data
#   OUT_DIR   where results are written; default: a new temporary directory
set -eo pipefail
DATA_DIR=${DATA_DIR:-/data}
OUT_DIR=${OUT_DIR:-$(mktemp -d)}
mkdir -p "$OUT_DIR"
if [ ! -f "$DATA_DIR/poses_00.txt" ]; then
  echo "[demo] no data in $DATA_DIR: fetching the demo subset of KITTI 00 (frames 50-299, 1500-1749, ~120 MB)"
  python3 -I /opt/srlcd/fetch_kitti00.py "$DATA_DIR"
fi
srlcd_kitti "$DATA_DIR/image_0" "$OUT_DIR/srlcd_result.txt" | tee "$OUT_DIR/srlcd_stdout.txt"
python3 -I /opt/srlcd/evaluate.py "$OUT_DIR/srlcd_result.txt" "$DATA_DIR/poses_00.txt" "${RADIUS:-10}"
echo "[demo] results in $OUT_DIR"
