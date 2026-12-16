#!/usr/bin/env python3
"""Score SRLCD loop detections against KITTI ground-truth poses.

A processed frame i is a ground-truth loop frame if some processed frame j with i - j > GAP (500, the
upstream KCC_Database::frame_space) lies within RADIUS metres of it (KITTI poses, x/z translation).
Frame-level precision = detected loop frames that are ground-truth loop frames / detected loop frames;
recall = detected ground-truth loop frames / ground-truth loop frames. The matched (database) frame of
every detection is also checked against the same radius.

Usage: evaluate.py RESULT_TXT POSES_TXT [RADIUS_M]
"""
import sys

import numpy as np

GAP = 500


def main():
    res = np.loadtxt(sys.argv[1], ndmin=2)
    poses = np.loadtxt(sys.argv[2])[:, [3, 7, 11]]
    radius = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    frames = res[:, 0].astype(int)
    det = res[:, 1] > 0.5
    matched = res[:, 2].astype(int)
    times = res[:, 3]

    pos = poses[frames]
    gt = np.zeros(len(frames), bool)
    for k, f in enumerate(frames):
        older = frames < f - GAP
        if older.any():
            gt[k] = np.linalg.norm(pos[older] - pos[k], axis=1).min() < radius
    tp = int((det & gt).sum())
    fp = int((det & ~gt).sum())
    fn = int((~det & gt).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    pair_ok = sum(1 for k in np.flatnonzero(det)
                  if matched[k] >= 0 and np.linalg.norm(poses[matched[k]] - poses[frames[k]]) < radius)
    print("[eval] frames=%d gt_loop_frames=%d detected=%d TP=%d FP=%d FN=%d" % (
        len(frames), int(gt.sum()), int(det.sum()), tp, fp, fn))
    print("[eval] precision=%.3f recall=%.3f (radius %.0f m, gap %d frames)" % (precision, recall, radius, GAP))
    print("[eval] matched database frame within %.0f m for %d/%d detections" % (radius, pair_ok, int(det.sum())))
    print("[eval] average time per frame %.1f ms" % times.mean())
    ok = tp > 0 and precision >= 0.95
    print("[demo] RESULT: %s (precision %.3f, recall %.3f)" % ("PASS" if ok else "FAIL", precision, recall))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
