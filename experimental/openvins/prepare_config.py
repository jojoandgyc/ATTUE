"""Make an explicit experimental 335/OpenVINS config from one rectified ATTUE EuRoC export."""
import argparse
import json
from pathlib import Path
import re

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="OpenVINS v2.7 source")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    meta = json.loads((args.dataset / "metadata.json").read_text(encoding="utf-8"))
    if (meta["schema"] != "attue.euroc-preparation.v1" or meta["camera_model"] != "pinhole"
            or meta["distortion"] != [0., 0., 0., 0.]):
        raise ValueError("expected ATTUE rectified mono export")
    template = args.source / "config/euroc_mav"
    settings = (template / "estimator_config.yaml").read_text(encoding="utf-8")
    overrides = {"max_cameras": "1", "use_stereo": "false", "calib_cam_extrinsics": "false",
                 "calib_cam_intrinsics": "false", "calib_cam_timeoffset": "false",
                 "try_zupt": "true", "zupt_only_at_beginning": "true",
                 "init_dyn_use": "true", "num_opencv_threads": "1"}
    for key, val in overrides.items():
        settings, n = re.subn(rf"(?m)^({key}: )[^ #\n]+", rf"\g<1>{val}", settings)
        if n != 1:
            raise ValueError("missing v2.7 key " + key)
    k = np.asarray(meta["K_rectified"])
    imu_from_cam = np.linalg.inv(meta["T_cam0_from_imu0_factory"])
    intr = [k[0, 0], k[1, 1], k[0, 2], k[1, 2]]
    camera = ("%YAML:1.0\ncam0:\n  T_imu_cam:\n" +
              "".join("    - " + json.dumps(row.tolist()) + "\n" for row in imu_from_cam) +
              "  camera_model: pinhole\n  distortion_model: radtan\n  distortion_coeffs: [0., 0., 0., 0.]\n" +
              "  intrinsics: " + json.dumps(intr) + "\n  resolution: " + json.dumps(meta["size"]) +
              "\n  timeshift_cam_imu: 0.0\n  rostopic: /cam0/image_raw\n")
    imu = (template / "kalibr_imu_chain.yaml").read_text(encoding="utf-8")
    imu = re.sub(r"(?m)^(  update_rate: )200.0", r"\g<1>100.0", imu)
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, value in (("estimator_config.yaml", settings), ("kalibr_imucam_chain.yaml", camera),
                            ("kalibr_imu_chain.yaml", imu)):
        (args.output / filename).write_text(value, encoding="utf-8")
    notes = dict(input=meta["run"], first_cap=meta["first_cap"], last_cap=meta["last_cap"],
                 placeholder_imu_noise="OpenVINS v2.7 EuRoC template densities and random walks, not Gemini measurements",
                 time_offset_s=0, time_offset_measured=False, input_rolling_shutter_compensated=False,
                 initialized_from_ground_truth=False, masks="No people mask in this experimental OpenVINS feed",
                 notes="100 Hz nominal IMU with rigid factory camera transform; camera K after K6 rectification.",
                 experimental_overrides=overrides)
    (args.output / "assumptions.json").write_text(json.dumps(notes, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
