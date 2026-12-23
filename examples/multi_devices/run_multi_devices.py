"""Stream the head camera and wrist cameras, and show them in Rerun.

`--mode preview` shows images and IMU. `--mode slam` runs the shared map.
"""

from __future__ import annotations

import argparse
import select
import sys
import time
from pathlib import Path

import cuvslam
import numpy as np

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from utils.camera_util import load_camera_configs, load_config, make_rig, open_cameras
from utils.preprocess import preprocess_stereo
from utils.visualization import MultiDeviceVisualizer


def _default_config_dir() -> Path:
    return _ROOT / "configs"


def _default_data_dir() -> Path:
    return _ROOT / "data"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="头部相机与手腕相机的读图与可视化")
    parser.add_argument("--config-dir", default=str(_default_config_dir()), help="相机与 cuVSLAM 配置目录")
    parser.add_argument("--mode", choices=("preview", "slam"), default="preview")
    parser.add_argument("--data-dir", default=str(_default_data_dir()), help="需要保存的文件只写到这里")
    return parser.parse_args()


def _pose(rotation: np.ndarray, translation: np.ndarray) -> cuvslam.Pose:
    return cuvslam.Pose(rotation=rotation.tolist(), translation=translation.tolist())


def _quat_mul(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Hamilton product of two xyzw quaternions."""
    x1, y1, z1, w1 = lhs
    x2, y2, z2, w2 = rhs
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def _rotate(rotation: np.ndarray, point: np.ndarray) -> np.ndarray:
    xyz = rotation[:3]
    cross = np.cross(xyz, point)
    return point + 2.0 * rotation[3] * cross + 2.0 * np.cross(xyz, cross)


def _pose_mul(lhs, rhs) -> cuvslam.Pose:
    """Compose poses. `lhs * rhs` applies `rhs` first."""
    rotation = _quat_mul(np.asarray(lhs.rotation, dtype=np.float64), np.asarray(rhs.rotation, dtype=np.float64))
    translation = _rotate(np.asarray(lhs.rotation, dtype=np.float64), np.asarray(rhs.translation, dtype=np.float64))
    translation = translation + np.asarray(lhs.translation, dtype=np.float64)
    return _pose(rotation, translation)


def _pose_inv(pose) -> cuvslam.Pose:
    rotation = np.asarray(pose.rotation, dtype=np.float64).copy()
    rotation[:3] *= -1.0
    translation = -_rotate(rotation, np.asarray(pose.translation, dtype=np.float64))
    return _pose(rotation, translation)


def _transform_points(pose, points: list[np.ndarray]) -> list[list[float]]:
    rotation = np.asarray(pose.rotation, dtype=np.float64)
    translation = np.asarray(pose.translation, dtype=np.float64)
    return [(_rotate(rotation, point) + translation).tolist() for point in points]


class _Landmark:
    def __init__(self, identifier: int, coords: list[float]) -> None:
        self.id = identifier
        self.coords = coords


def _with_odometry_enums(values: dict) -> dict:
    converted = dict(values)
    if isinstance(converted.get("odometry_mode"), str):
        converted["odometry_mode"] = cuvslam.Odometry.OdometryMode[converted["odometry_mode"]]
    if isinstance(converted.get("multicam_mode"), str):
        converted["multicam_mode"] = cuvslam.Odometry.MulticameraMode[converted["multicam_mode"]]
    return converted


def _images(left: np.ndarray, right: np.ndarray) -> list[np.ndarray]:
    return [np.ascontiguousarray(left), np.ascontiguousarray(right)]


def _enter_pressed() -> bool:
    if not sys.stdin.isatty():
        return False
    ready, _, _ = select.select([sys.stdin], [], [], 0)
    if not ready:
        return False
    sys.stdin.readline()
    return True


def main() -> int:
    args = _parse_args()
    if args.mode == "slam":
        return _run_slam(args)
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir = Path(args.config_dir)
    handles = {}
    try:
        cuvslam_cfg = load_config(str(config_dir / "cuvslam.yaml"))
        head_cfg, wrist_cfgs = load_camera_configs(cuvslam_cfg, str(config_dir))
        camera_cfgs = [head_cfg, *wrist_cfgs]
        handles = open_cameras(camera_cfgs)
        rigs = {name: make_rig(handle, cfg) for name, handle, cfg in _zip_configs(handles, camera_cfgs)}
        for cfg in camera_cfgs:
            handle = handles[cfg["name"]]
            width, height = rigs[cfg["name"]].cameras[0].size
            print(
                f"{handle.name} device_id={handle.device_id} serial={handle.serial_number} "
                f"resolution={int(width)}x{int(height)}"
            )
        log_imu = bool(cuvslam_cfg["visualization"]["log_imu"])
        imu_names = [cfg["name"] for cfg in camera_cfgs if log_imu and cfg["imu"]["enabled"]]
        visualizer = MultiDeviceVisualizer(
            [(cfg["name"], cfg["device_id"]) for cfg in camera_cfgs],
            imu_names,
        )
        identity = cuvslam.Pose(rotation=[0.0, 0.0, 0.0, 1.0], translation=[0.0, 0.0, 0.0])
        for cfg in camera_cfgs:
            visualizer.log_rig(cfg["name"], rigs[cfg["name"]])
            visualizer.log_pose(cfg["name"], identity)
        _preview_loop(handles, camera_cfgs, visualizer, imu_names)
    except KeyboardInterrupt:
        print("pipeline 已停止")
        return 0
    except (ValueError, RuntimeError) as exc:
        print(exc)
        return 1
    finally:
        for handle in handles.values():
            handle.stop()
    return 0


def _zip_configs(handles, camera_cfgs):
    for cfg in camera_cfgs:
        yield cfg["name"], handles[cfg["name"]], cfg


def _preview_loop(handles, camera_cfgs, visualizer: MultiDeviceVisualizer, imu_names: list[str]) -> None:
    last_timestamp: dict[str, int] = {}
    frame = 0
    while True:
        logged = False
        visualizer.set_frame(frame)
        for cfg in camera_cfgs:
            name = cfg["name"]
            sample = handles[name].latest()
            if sample is None or last_timestamp.get(name) == sample.timestamp_ns:
                continue
            last_timestamp[name] = sample.timestamp_ns
            left, right = preprocess_stereo(sample.left, sample.right, cfg)
            visualizer.log_stereo(name, sample.timestamp_ns, left, right)
            if name in imu_names:
                visualizer.log_imu(name, handles[name].pop_imu_until(sample.timestamp_ns))
            logged = True
        if logged:
            frame += 1
        time.sleep(0.01)


def _run_slam(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    config_dir = Path(args.config_dir)
    handles = {}
    try:
        cuvslam_cfg = load_config(str(config_dir / "cuvslam.yaml"))
        head_cfg, wrist_cfgs = load_camera_configs(cuvslam_cfg, str(config_dir))
        camera_cfgs = [head_cfg, *wrist_cfgs]
        handles = open_cameras(camera_cfgs)
        rigs = {name: make_rig(handle, cfg) for name, handle, cfg in _zip_configs(handles, camera_cfgs)}
        for cfg in camera_cfgs:
            handle = handles[cfg["name"]]
            width, height = rigs[cfg["name"]].cameras[0].size
            print(
                f"{handle.name} device_id={handle.device_id} serial={handle.serial_number} "
                f"resolution={int(width)}x{int(height)}"
            )
        common = _with_odometry_enums(cuvslam_cfg["odometry"]["common"])
        by_model = {
            model: _with_odometry_enums(values) for model, values in cuvslam_cfg["odometry"]["by_model"].items()
        }
        head_tracker = cuvslam.Tracker(
            rigs[head_cfg["name"]],
            cuvslam.Tracker.Mode.OdometryWithSlamOffline,
            cuvslam.Odometry.Config(**common, **by_model[head_cfg["model"]]),
            cuvslam.Slam.Config(**cuvslam_cfg["slam"]),
        )
        wrists = []
        for cfg in wrist_cfgs:
            wrists.append(
                {
                    "cfg": cfg,
                    "rig": rigs[cfg["name"]],
                    "tracker": cuvslam.Tracker(
                        rigs[cfg["name"]],
                        cuvslam.Tracker.Mode.OdometryOnlyOffline,
                        cuvslam.Odometry.Config(**common, **by_model[cfg["model"]]),
                    ),
                    "localized": False,
                    "world_from_odom": None,
                    "odom_pose": None,
                    "state": None,
                }
            )
        settings = cuvslam.Slam.LocalizationSettings(**cuvslam_cfg["localization"])
        log_imu = bool(cuvslam_cfg["visualization"]["log_imu"])
        imu_names = [cfg["name"] for cfg in camera_cfgs if log_imu and cfg["imu"]["enabled"]]
        every_n = int(cuvslam_cfg["visualization"]["map_landmarks_every_n_frames"])
        visualizer = MultiDeviceVisualizer(
            [(cfg["name"], cfg["device_id"]) for cfg in camera_cfgs],
            imu_names,
        )
        for cfg in camera_cfgs:
            visualizer.log_rig(cfg["name"], rigs[cfg["name"]])
        print("按 Enter 让尚未定位的手腕相机在头部地图中重定位")
        _slam_loop(handles, head_cfg, head_tracker, wrists, settings, visualizer, imu_names, every_n)
    except KeyboardInterrupt:
        print("pipeline 已停止")
        return 0
    except (ValueError, RuntimeError) as exc:
        print(exc)
        return 1
    finally:
        for handle in handles.values():
            handle.stop()
    return 0


def _slam_loop(handles, head_cfg, head_tracker, wrists, settings, visualizer, imu_names, every_n: int) -> None:
    last_timestamp: dict[str, int] = {}
    frame = 0
    while True:
        if _enter_pressed():
            _localize_wrists(head_tracker, wrists, settings)
        visualizer.set_frame(frame)
        logged = _track_head(handles, head_cfg, head_tracker, visualizer, imu_names, last_timestamp, every_n, frame)
        for wrist in wrists:
            logged = _track_wrist(handles, wrist, head_tracker, visualizer, last_timestamp) or logged
        if logged:
            frame += 1
        time.sleep(0.01)


def _track_head(handles, head_cfg, head_tracker, visualizer, imu_names, last_timestamp, every_n, frame) -> bool:
    name = head_cfg["name"]
    sample = handles[name].latest()
    if sample is None or last_timestamp.get(name) == sample.timestamp_ns:
        return False
    last_timestamp[name] = sample.timestamp_ns
    left, right = preprocess_stereo(sample.left, sample.right, head_cfg)
    visualizer.log_stereo(name, sample.timestamp_ns, left, right)
    if name in imu_names:
        measurements = handles[name].pop_imu_until(sample.timestamp_ns)
        for measurement in measurements:
            head_tracker.register_imu_measurement(0, measurement)
        visualizer.log_imu(name, measurements)
    estimate, slam_pose = head_tracker.track(sample.timestamp_ns, _images(left, right))
    if estimate.world_from_rig is None:
        return True
    odom_pose = estimate.world_from_rig.pose
    world_pose = slam_pose if slam_pose is not None else odom_pose
    visualizer.log_pose(name, world_pose)
    visualizer.log_features(name, 0, head_tracker.odometry.get_last_observations(0))
    visualizer.log_features(name, 1, head_tracker.odometry.get_last_observations(1))
    # get_last_landmarks is in the current rig frame, so the shared-world pose is world_from_rig.
    landmarks = _LandmarkView(world_pose, head_tracker.odometry.get_last_landmarks())
    visualizer.log_camera_landmarks(name, landmarks)
    if every_n > 0 and frame % every_n == 0:
        map_landmarks = head_tracker.slam.get_landmarks(cuvslam.Slam.DataLayer.Map)
        visualizer.log_map_landmarks(map_landmarks.landmarks)
    return True


def _track_wrist(handles, wrist, head_tracker, visualizer, last_timestamp) -> bool:
    cfg = wrist["cfg"]
    name = cfg["name"]
    sample = handles[name].latest()
    if sample is None or last_timestamp.get(name) == sample.timestamp_ns:
        return False
    last_timestamp[name] = sample.timestamp_ns
    left, right = preprocess_stereo(sample.left, sample.right, cfg)
    visualizer.log_stereo(name, sample.timestamp_ns, left, right)
    tracker = wrist["tracker"]
    estimate, _slam_pose = tracker.track(sample.timestamp_ns, _images(left, right))
    visualizer.log_features(name, 0, tracker.odometry.get_last_observations(0))
    visualizer.log_features(name, 1, tracker.odometry.get_last_observations(1))
    if estimate.world_from_rig is None:
        return True
    odom_pose = estimate.world_from_rig.pose
    wrist["odom_pose"] = odom_pose
    wrist["state"] = tracker.odometry.get_state()
    if not wrist["localized"] or wrist["world_from_odom"] is None:
        return True
    world_from_rig = _pose_mul(wrist["world_from_odom"], odom_pose)
    corrected = head_tracker.slam.track_device(cfg["device_id"], wrist["rig"], wrist["state"], world_from_rig)
    if corrected is not None:
        wrist["world_from_odom"] = _pose_mul(corrected, _pose_inv(odom_pose))
        world_from_rig = corrected
    visualizer.log_pose(name, world_from_rig)
    visualizer.log_camera_landmarks(name, _LandmarkView(world_from_rig, tracker.odometry.get_last_landmarks()))
    return True


def _LandmarkView(pose, landmarks):
    points = [np.asarray(landmark.coords, dtype=np.float64) for landmark in landmarks]
    coords = _transform_points(pose, points)
    return [_Landmark(int(landmark.id), coord) for landmark, coord in zip(landmarks, coords)]


def _localize_wrists(head_tracker, wrists, settings) -> None:
    guess = head_tracker.slam.get_pose()
    for wrist in wrists:
        name = wrist["cfg"]["name"]
        if wrist["localized"]:
            continue
        if wrist["state"] is None or wrist["odom_pose"] is None:
            print(f"{name} 重定位失败：还没有里程计位姿")
            continue
        pose = head_tracker.slam.localize_in_live_map(wrist["rig"], wrist["state"], guess, settings)
        if pose is None:
            print(f"{name} 重定位失败")
            continue
        wrist["world_from_odom"] = _pose_mul(pose, _pose_inv(wrist["odom_pose"]))
        wrist["localized"] = True
        print(f"{name} 重定位成功")


if __name__ == "__main__":
    sys.exit(main())
