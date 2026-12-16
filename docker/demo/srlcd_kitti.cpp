// Headless SRLCD driver for a folder of KITTI-style images (NNNNNN.png, file name == frame number).
//
// It runs the same per-frame pipeline as the upstream src/main.cpp (spectral-residual saliency map ->
// salience filtering -> KCC database query -> temporal / geometric (ORB, ratio 0.6, > 20 matches)
// re-identification) with the upstream classes and parameters, but
//   * reads PNG files instead of the authors' local video "../../../Dataset/KITTI/sequence00/KITTI1_grey.avi",
//   * keeps the original frame numbers (so the upstream 500-frame gap also works on a subset),
//   * writes one line per frame (frame, loop flag, matched frame, time) and exits instead of `while (1);`.
//
// Usage: srlcd_kitti IMAGE_DIR OUTPUT_TXT
#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "Util.h"
#include "LoopClass.h"
#include "kcc.h"
#include "saliency_detection.h"
#include "saliency_region.h"

namespace {

cv::Ptr<cv::FeatureDetector> keypoint_detector = cv::ORB::create(1000);
cv::Ptr<cv::DescriptorExtractor> descriptor_extractor = cv::ORB::create();
KCC_Database Database;
std::string image_dir;

std::string frame_path(int frame) {
  char name[32];
  std::snprintf(name, sizeof(name), "/%06d.png", frame);
  return image_dir + name;
}

// upstream geometry_reidentification_feature_matching(), reading PNGs instead of video frames
bool geometry_reidentification_feature_matching(int i, int j) {
  cv::Mat image1 = cv::imread(frame_path(i), cv::IMREAD_GRAYSCALE);
  cv::Mat image2 = cv::imread(frame_path(j), cv::IMREAD_GRAYSCALE);
  std::vector<cv::KeyPoint> keypoints1, keypoints2;
  cv::Mat descriptors1, descriptors2;
  keypoint_detector->detect(image1, keypoints1);
  keypoint_detector->detect(image2, keypoints2);
  descriptor_extractor->compute(image1, keypoints1, descriptors1);
  descriptor_extractor->compute(image2, keypoints2, descriptors2);
  if (descriptors1.empty() || descriptors2.empty()) return false;
  std::vector<std::vector<cv::DMatch> > matches;
  cv::BFMatcher matcher(cv::NORM_HAMMING);
  matcher.knnMatch(descriptors1, descriptors2, matches, 2);
  std::vector<cv::DMatch> good_matches;
  const float distance_th = 0.6f;
  for (size_t m = 0; m < matches.size(); m++) {
    if (matches[m].size() == 2 && matches[m][0].distance <= matches[m][1].distance * distance_th)
      good_matches.push_back(matches[m][0]);
  }
  return good_matches.size() > 20;
}

// upstream temporal_reidentification(): a loop in one of the 4 previous frames
bool temporal_reidentification(const ArrayXXf& loop_result, int num_count) {
  for (int i = 1; i < 5; i++) {
    if (num_count - i >= 0 && loop_result(num_count - i, 0) > 0.9) return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " IMAGE_DIR OUTPUT_TXT" << std::endl;
    return 2;
  }
  image_dir = argv[1];
  std::vector<int> frames;
  if (DIR* d = opendir(image_dir.c_str())) {
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() == 10 && n.substr(6) == ".png") frames.push_back(std::atoi(n.substr(0, 6).c_str()));
    }
    closedir(d);
  }
  std::sort(frames.begin(), frames.end());
  if (frames.empty()) {
    std::cerr << "no NNNNNN.png images in " << image_dir << std::endl;
    return 1;
  }
  const int size = frames.back() + 1;
  std::cout << "[srlcd] " << frames.size() << " frames (" << frames.front() << ".." << frames.back() << ") from "
            << image_dir << std::endl;

  std::ofstream fout(argv[2]);
  fout << "# frame loop matched_frame time_ms\n";
  Saliency_Extraction salienceFilter;
  Database.init(size);
  ArrayXXf loop_result = ArrayXXf::Zero(size, 1);
  double total_ms = 0;
  int n_loops = 0;

  for (size_t k = 0; k < frames.size(); k++) {
    const int num_count = frames[k];
    cv::Mat image = cv::imread(frame_path(num_count), cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
      std::cerr << "cannot read " << frame_path(num_count) << std::endl;
      return 1;
    }
    image.convertTo(image, CV_32F);
    cv::Mat saliency_map = cv::Mat::zeros(cv::Size(image.cols, image.rows), CV_8U);
    auto t0 = std::chrono::high_resolution_clock::now();
    salienceFilter.saliency_extraction(image, saliency_map);
    std::vector<SR> sr_arr;
    salienceFilter.salience_filtering(saliency_map, image, sr_arr);
    int matched = -1;
    for (size_t p = 0; p < sr_arr.size(); p++) {
      sr_arr[p].set_frame_num(num_count);
      std::vector<Loop> loop_candidate = Database.query_database(sr_arr[p]);
      for (size_t i = 0; i < loop_candidate.size(); i++) {
        if (temporal_reidentification(loop_result, num_count)) {
          loop_result(num_count, 0) = 1;
          matched = loop_candidate[i].loop_frame;
          break;
        } else if (loop_candidate[i].similarity > 0.6) {
          if (geometry_reidentification_feature_matching(num_count, loop_candidate[i].loop_frame)) {
            loop_result(num_count, 0) = 1;
            matched = loop_candidate[i].loop_frame;
            break;
          }
        }
      }
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    total_ms += ms;
    const int loop = loop_result(num_count, 0) > 0.5 ? 1 : 0;
    n_loops += loop;
    fout << num_count << " " << loop << " " << matched << " " << ms << "\n";
    if (k % 250 == 0 || loop)
      std::cout << "[srlcd] frame " << num_count << " regions=" << sr_arr.size() << " db=" << Database.image_database.size()
                << (loop ? " LOOP with " + std::to_string(matched) : std::string()) << " (" << ms << " ms)" << std::endl;
  }
  fout.close();
  std::cout << "[srlcd] total object number " << Database.image_database.size() << std::endl;
  std::cout << "[srlcd] loop frames " << n_loops << " / " << frames.size() << std::endl;
  std::cout << "[srlcd] average time=" << total_ms / frames.size() << "ms" << std::endl;
  return 0;
}
