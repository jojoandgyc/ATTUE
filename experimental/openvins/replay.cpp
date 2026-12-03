// Feed an ATTUE EuRoC-format recording to the OpenVINS v2.7 estimator, without ROS.
#include "core/VioManager.h"
#include "core/VioManagerOptions.h"
#include "state/State.h"
#include "utils/print.h"
#include "utils/sensor_data.h"
#include "utils/opencv_yaml_parse.h"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

static std::vector<std::string> next_row(std::ifstream &input) {
  std::string line, column;
  while (std::getline(input, line)) {
    if (line.empty() || line.front() == '#') continue;
    if (line.back() == '\r') line.pop_back();
    std::vector<std::string> row;
    std::istringstream csv(line);
    while (std::getline(csv, column, ',')) row.push_back(column);
    return row;
  }
  return {};
}

static int replay(const fs::path &dataset, const char *settings, const fs::path &output, const fs::path &mask_dir,
                  const fs::path &timing_path) {
  using Clock = std::chrono::steady_clock;
  std::ofstream timings;
  if (!timing_path.empty()) {
    if (fs::exists(timing_path) || fs::absolute(output) == fs::absolute(timing_path))
      throw std::runtime_error("choose a distinct new timing output");
    timings.exceptions(std::ios::badbit | std::ios::failbit);
    timings.open(timing_path);
    timings << "color_device_ns,imu_until_ns,initialized,imu_feed_ms,archive_png_io_ms,camera_feed_ms\n"
            << std::setprecision(10);
  }
  if (fs::exists(output)) throw std::runtime_error("choose a new trajectory output");
  const fs::path mav = dataset / "mav0";
  std::ifstream cams(mav / "cam0/data.csv"), imu(mav / "imu0/data.csv");
  if (!cams || !imu) throw std::runtime_error("missing EuRoC input");
  auto parser = std::make_shared<ov_core::YamlParser>(settings);
  ov_core::Printer::setPrintLevel("INFO");
  ov_msckf::VioManagerOptions options;
  options.print_and_load(parser);
  options.use_multi_threading_subs = false;
  options.use_multi_threading_pubs = false;
  if (!parser->successful() || options.state_options.num_cameras != 1 || options.use_stereo)
    throw std::runtime_error("invalid monocular configuration");
  ov_msckf::VioManager estimator(options);

  std::vector<ov_core::ImuData> samples;
  for (auto row = next_row(imu); !row.empty(); row = next_row(imu)) {
    if (row.size() != 7) throw std::runtime_error("invalid IMU row");
    ov_core::ImuData sample;
    sample.timestamp = static_cast<double>(std::stoll(row[0])) * 1e-9;
    for (int axis = 0; axis < 3; ++axis) {
      sample.wm[axis] = std::stod(row[1 + axis]);
      sample.am[axis] = std::stod(row[4 + axis]);
    }
    if (!sample.wm.allFinite() || !sample.am.allFinite() ||
        (!samples.empty() && sample.timestamp <= samples.back().timestamp))
      throw std::runtime_error("invalid IMU clock or vectors");
    samples.push_back(sample);
  }
  if (samples.size() < 2) throw std::runtime_error("insufficient IMU samples");
  std::ofstream poses(output);
  poses.exceptions(std::ios::badbit | std::ios::failbit);
  poses << "color_device_ns,px_m,py_m,pz_m,JPL_q_GtoI_x,JPL_q_GtoI_y,JPL_q_GtoI_z,JPL_q_GtoI_w,features_msckf,features_slam\n";
  poses << std::setprecision(15);
  std::size_t consumed = 0, seen = 0, initialized = 0;
  long long previous_ns = 0;
  for (auto row = next_row(cams); !row.empty(); row = next_row(cams)) {
    if (row.size() != 2) throw std::runtime_error("invalid color row");
    const auto device_ns = std::stoll(row[0]);
    if (device_ns <= previous_ns || row[1] != std::to_string(device_ns) + ".png")
      throw std::runtime_error("invalid frame clock or filename");
    previous_ns = device_ns;
    ov_core::CameraData camera;
    camera.timestamp = static_cast<double>(device_ns) * 1e-9;
    // Supply the first IMU sample at/after exposure for the engine's boundary interpolation.
    if (camera.timestamp < samples.front().timestamp || camera.timestamp > samples.back().timestamp)
      throw std::runtime_error("unbracketed camera exposure");
    const auto imu_begin = Clock::now();
    while (consumed < samples.size() && (!consumed || samples[consumed - 1].timestamp < camera.timestamp))
      estimator.feed_measurement_imu(samples[consumed++]);
    const auto images_begin = Clock::now();
    const auto image = cv::imread((mav / "cam0/data" / row[1]).string(), cv::IMREAD_GRAYSCALE);
    if (image.empty()) throw std::runtime_error("unreadable frame " + row[1]);
    camera.sensor_ids.push_back(0);
    camera.images.push_back(image);
    if (mask_dir.empty()) {
      camera.masks.emplace_back(cv::Mat::zeros(image.size(), CV_8UC1));
    } else {
      const auto mask = cv::imread((mask_dir / row[1]).string(), cv::IMREAD_GRAYSCALE);
      if (mask.empty() || mask.size() != image.size()) throw std::runtime_error("invalid recording mask " + row[1]);
      camera.masks.emplace_back(mask);
    }
    const auto camera_begin = Clock::now();
    estimator.feed_measurement_camera(camera);
    ++seen;
    auto state = estimator.get_state();
    const bool current = estimator.initialized() && std::abs(state->_timestamp - camera.timestamp) <= 1e-6;
    if (timings.is_open()) {
      const auto camera_done = Clock::now();
      using Ms = std::chrono::duration<double, std::milli>;
      timings << device_ns << ',' << std::llround(samples[consumed-1].timestamp*1e9) << ',' << int(current)
              << ',' << Ms(images_begin-imu_begin).count() << ',' << Ms(camera_begin-images_begin).count()
              << ',' << Ms(camera_done-camera_begin).count() << '\n';
    }
    if (!current) continue;
    const auto p = state->_imu->pos();
    const auto q = state->_imu->quat();
    if (!p.allFinite() || !q.allFinite()) throw std::runtime_error("nonfinite filter state");
    poses << device_ns;
    for (int i = 0; i < 3; ++i) poses << ',' << p(i);
    for (int i = 0; i < 4; ++i) poses << ',' << q(i);
    poses << ',' << estimator.get_good_features_MSCKF().size() << ',' << state->_features_SLAM.size() << '\n';
    ++initialized;
  }
  poses.close();
  std::cout << "images=" << seen << " imu_consumed=" << consumed
            << " measured_time_states=" << initialized << "\n";
  return initialized ? 0 : 3;
}

int main(int argc, char **argv) {
  if (argc < 4 || argc > 6) { std::cerr << "usage: attue_vio_replay DATASET estimator_config.yaml NEW_TRAJECTORY.csv [MASK_DIR [NEW_TIMINGS.csv]]\n"; return 2; }
  try { return replay(argv[1], argv[2], argv[3], argc >= 5 ? argv[4] : "", argc == 6 ? argv[5] : ""); }
  catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
}
