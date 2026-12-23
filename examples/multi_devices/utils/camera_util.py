"""Load camera configs and stream stereo infrared plus IMU."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

import cuvslam
from pyorbbecsdk import (
    Config,
    Context,
    OBAccelFullScaleRange,
    OBFormat,
    OBFrameAggregateOutputMode,
    OBFrameType,
    OBGyroSampleRate,
    OBPermissionType,
    OBPropertyID,
    OBSensorType,
    Pipeline,
)

_CAMERA_FIELDS = ("name", "model", "device_id", "serial_number", "device_name_token")
_STEREO_FIELDS = ("width", "height", "fps", "format", "disable_laser", "frame_sync")
_IMU_FIELDS = (
    "sample_rate_hz",
    "accel_full_scale",
    "gyroscope_noise_density",
    "gyroscope_random_walk",
    "accelerometer_noise_density",
    "accelerometer_random_walk",
)
_SLAM_FIELDS = ("use_gpu", "sync_mode", "map_cell_size", "max_landmarks_distance", "max_map_size")
_LOCALIZATION_FIELDS = (
    "horizontal_search_radius",
    "vertical_search_radius",
    "horizontal_step",
    "vertical_step",
    "angular_step_rads",
)
_IMU_QUEUE_LIMIT = 4000


@dataclass
class StereoSample:
    """One synchronized infrared pair."""

    timestamp_ns: int
    left: np.ndarray
    right: np.ndarray


class CameraHandle:
    """One opened stereo camera, plus an IMU stream when the config asks for it."""

    def __init__(
        self,
        name: str,
        device_id: int,
        serial_number: str,
        pipeline: Pipeline,
        grabber: "StereoGrabber",
        imu_pipeline: Optional[Pipeline],
        session: "_DeviceSession",
    ) -> None:
        self.name = name
        self.device_id = device_id
        self.serial_number = serial_number
        self.pipeline = pipeline
        self.grabber = grabber
        self.imu_pipeline = imu_pipeline
        self._session = session
        self._imu_stop = threading.Event()
        self._imu_thread: Optional[threading.Thread] = None
        self._imu_lock = threading.Lock()
        self._imu: deque[tuple[int, tuple[float, float, float], tuple[float, float, float]]] = deque()
        self._stopped = False

    def start_imu(self) -> None:
        """Start the background IMU reader. No-op when this camera has no IMU pipeline."""
        if self.imu_pipeline is None or self._imu_thread is not None:
            return
        self._imu_thread = threading.Thread(target=self._read_imu, name=f"imu-{self.name}", daemon=True)
        self._imu_thread.start()

    def latest(self) -> Optional[StereoSample]:
        """Return the newest stereo pair, or None if none has arrived."""
        return self.grabber.latest()

    def pop_imu_until(self, timestamp_ns: int) -> list[cuvslam.ImuMeasurement]:
        """Remove and return IMU samples at or before timestamp_ns, oldest first."""
        if self.imu_pipeline is None:
            return []
        with self._imu_lock:
            ready = [sample for sample in self._imu if sample[0] <= timestamp_ns]
            self._imu = deque(sample for sample in self._imu if sample[0] > timestamp_ns)
        ready.sort(key=lambda sample: sample[0])
        return [
            cuvslam.ImuMeasurement(
                timestamp_ns=sample[0],
                linear_accelerations=sample[1],
                angular_velocities=sample[2],
            )
            for sample in ready
        ]

    def stop(self) -> None:
        """Stop grabber threads and pipelines. Safe to call more than once."""
        if self._stopped:
            return
        self._stopped = True
        self.grabber.stop()
        self._imu_stop.set()
        for pipeline in (self.pipeline, self.imu_pipeline):
            if pipeline is None:
                continue
            try:
                pipeline.stop()
            except Exception as exc:
                print(f"{self.name}: 停止 pipeline 失败: {exc}")
        self.grabber.join(timeout=2.0)
        if self._imu_thread is not None:
            self._imu_thread.join(timeout=2.0)

    def _read_imu(self) -> None:
        assert self.imu_pipeline is not None
        previous = None
        try:
            while not self._imu_stop.is_set():
                frames = self.imu_pipeline.wait_for_frames(100)
                if frames is None:
                    continue
                accel = frames.get_accel_frame()
                gyro = frames.get_gyro_frame()
                if accel is None or gyro is None:
                    continue
                timestamp_ns = int(max(accel.get_timestamp_us(), gyro.get_timestamp_us()) * 1000)
                if previous is not None and timestamp_ns <= previous:
                    continue
                previous = timestamp_ns
                accel_value = accel.get_value()
                gyro_value = gyro.get_value()
                sample = (
                    timestamp_ns,
                    (float(accel_value.x), float(accel_value.y), float(accel_value.z)),
                    (float(gyro_value.x), float(gyro_value.y), float(gyro_value.z)),
                )
                with self._imu_lock:
                    self._imu.append(sample)
                    while len(self._imu) > _IMU_QUEUE_LIMIT:
                        self._imu.popleft()
        except Exception as exc:
            if not self._imu_stop.is_set():
                print(f"{self.name}: IMU 线程异常: {exc}")


class StereoGrabber(threading.Thread):
    """Keep the newest synchronized stereo pair and the stream profiles of the first pair."""

    def __init__(self, pipeline: Pipeline) -> None:
        super().__init__(daemon=True)
        self.pipeline = pipeline
        self.profiles_ready = threading.Event()
        self.left_profile = None
        self.right_profile = None
        self._lock = threading.Lock()
        self._latest: Optional[StereoSample] = None
        self._stopped_event = threading.Event()

    def run(self) -> None:
        while not self._stopped_event.is_set():
            frames = self.pipeline.wait_for_frames(200)
            if frames is None:
                continue
            left_frame = frames.get_frame(OBFrameType.LEFT_IR_FRAME)
            right_frame = frames.get_frame(OBFrameType.RIGHT_IR_FRAME)
            if left_frame is None or right_frame is None:
                continue
            left = _ir_to_gray(left_frame)
            right = _ir_to_gray(right_frame)
            if left is None or right is None:
                continue
            if not self.profiles_ready.is_set():
                self.left_profile = left_frame.as_video_frame().get_stream_profile().as_video_stream_profile()
                self.right_profile = right_frame.as_video_frame().get_stream_profile().as_video_stream_profile()
                self.profiles_ready.set()
            sample = StereoSample(int(left_frame.get_timestamp_us() * 1000), left, right)
            with self._lock:
                self._latest = sample

    def latest(self) -> Optional[StereoSample]:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stopped_event.set()


class _DeviceSession:
    """Keep the SDK context alive for every camera opened from it."""

    def __init__(self) -> None:
        self.context = Context()
        self.devices = self.context.query_devices()


def load_config(path: str) -> dict[str, Any]:
    """Read a yaml mapping. The error names the file when it is missing or not a mapping."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"{file_path.name}: 找不到配置文件 {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{file_path.name}: 配置必须是映射")
    return data


def load_camera_configs(cuvslam_cfg: dict[str, Any], config_dir: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (head_cfg, wrist_cfgs). Raises ValueError naming the conflicting file and field."""
    filename = "cuvslam.yaml"
    devices = _require_mapping(cuvslam_cfg, "devices", filename)
    head_file = _require(devices, "head", filename)
    if not isinstance(head_file, str) or not head_file:
        raise ValueError(f"{filename}: 字段 'devices.head' 必须是配置文件名")
    wrist_files = _require(devices, "wrists", filename)
    if not isinstance(wrist_files, list) or not wrist_files:
        raise ValueError(f"{filename}: 字段 'devices.wrists' 为空")
    odometry = _require_mapping(cuvslam_cfg, "odometry", filename)
    _require_mapping(odometry, "common", filename)
    by_model = _require_mapping(odometry, "by_model", filename)
    slam = _require_mapping(cuvslam_cfg, "slam", filename)
    for key in _SLAM_FIELDS:
        _require(slam, key, filename)
    localization = _require_mapping(cuvslam_cfg, "localization", filename)
    for key in _LOCALIZATION_FIELDS:
        _require(localization, key, filename)
    visualization = _require_mapping(cuvslam_cfg, "visualization", filename)
    _require(visualization, "map_landmarks_every_n_frames", filename)
    _require(visualization, "log_imu", filename)

    config_path = Path(config_dir)
    head_cfg = _load_camera(config_path / head_file, by_model)
    wrist_cfgs = [_load_camera(config_path / wrist_file, by_model) for wrist_file in wrist_files]
    _validate_roles(head_cfg, wrist_cfgs)
    return head_cfg, wrist_cfgs


def open_cameras(configs: list[dict[str, Any]]) -> dict[str, CameraHandle]:
    """Open stereo streams in the given order. The returned dict keeps that order."""
    session = _DeviceSession()
    connected = _connected_devices(session.devices)
    opened: dict[str, CameraHandle] = {}
    used_indexes: set[int] = set()
    try:
        for config in configs:
            handle = _open_one(session, config, connected, used_indexes)
            opened[handle.name] = handle
    except Exception:
        for handle in opened.values():
            handle.stop()
        raise
    return opened


def make_rig(handle: CameraHandle, config: dict[str, Any]) -> cuvslam.Rig:
    """Build a cuvslam rig from the first stereo pair. Translation is in meters."""
    if not handle.grabber.profiles_ready.wait(timeout=5.0):
        raise RuntimeError(f"{handle.name}: 5 秒内没有读到双目图像，无法读取内参")
    left_profile = handle.grabber.left_profile
    right_profile = handle.grabber.right_profile
    rig = cuvslam.Rig()
    rig.cameras = [
        _camera_from_intrinsic(left_profile.get_intrinsic()),
        _camera_from_intrinsic(right_profile.get_intrinsic(), right_profile.get_extrinsic_to(left_profile)),
    ]
    if config["imu"]["enabled"]:
        extrinsic = _accel_extrinsic_to_camera(handle.pipeline, left_profile, config["imu"])
        rig.imus = [_make_imu_calibration(extrinsic, config["imu"])]
    intrinsic = left_profile.get_intrinsic()
    baseline_mm = float(np.linalg.norm(np.array(right_profile.get_extrinsic_to(left_profile).transform)))
    print(
        f"{handle.name} fx={intrinsic.fx:.2f} fy={intrinsic.fy:.2f} baseline={baseline_mm:.2f} mm"
    )
    return rig


def _load_camera(path: Path, by_model: dict[str, Any]) -> dict[str, Any]:
    config = load_config(str(path))
    filename = path.name
    for key in _CAMERA_FIELDS:
        _require(config, key, filename)
    stereo = _require_mapping(config, "stereo", filename)
    for key in _STEREO_FIELDS:
        _require(stereo, key, filename)
    if stereo["format"] != "Y8":
        raise ValueError(f"{filename}: 字段 'stereo.format' 目前只支持 Y8，当前为 {stereo['format']!r}")
    imu = _require_mapping(config, "imu", filename)
    _require(imu, "enabled", filename)
    if imu["enabled"]:
        for key in _IMU_FIELDS:
            _require(imu, key, filename)
    if not isinstance(config["name"], str) or not config["name"]:
        raise ValueError(f"{filename}: 字段 'name' 必须是非空字符串")
    if not isinstance(config["model"], str) or not config["model"]:
        raise ValueError(f"{filename}: 字段 'model' 必须是非空字符串")
    if config["model"] not in by_model:
        raise ValueError(f"{filename}: 字段 'model' 的值 {config['model']!r} 不在 odometry.by_model 中")
    if isinstance(config["device_id"], bool) or not isinstance(config["device_id"], int):
        raise ValueError(f"{filename}: 字段 'device_id' 必须是整数")
    if config["serial_number"] is None:
        config["serial_number"] = ""
    elif not isinstance(config["serial_number"], str):
        raise ValueError(f"{filename}: 字段 'serial_number' 必须是字符串")
    config["config_file"] = filename
    return config


def _validate_roles(head_cfg: dict[str, Any], wrist_cfgs: list[dict[str, Any]]) -> None:
    if head_cfg["device_id"] != 0:
        raise ValueError(f"{head_cfg['config_file']}: 字段 'device_id' 必须为 0，当前为 {head_cfg['device_id']}")
    seen_ids: dict[int, str] = {0: head_cfg["config_file"]}
    seen_names: dict[str, str] = {head_cfg["name"]: head_cfg["config_file"]}
    seen_serials: dict[str, str] = {}
    head_serial = head_cfg["serial_number"].strip()
    if head_serial:
        seen_serials[head_serial] = head_cfg["config_file"]
    for config in wrist_cfgs:
        filename = config["config_file"]
        device_id = config["device_id"]
        if device_id < 1 or device_id > 255:
            raise ValueError(f"{filename}: 字段 'device_id' 必须在 1-255，当前为 {device_id}")
        if device_id in seen_ids:
            raise ValueError(f"device_id {device_id} 在 {seen_ids[device_id]} 与 {filename} 中重复")
        seen_ids[device_id] = filename
        if config["name"] in seen_names:
            raise ValueError(f"name {config['name']!r} 在 {seen_names[config['name']]} 与 {filename} 中重复")
        seen_names[config["name"]] = filename
        serial = config["serial_number"].strip()
        if serial:
            if serial in seen_serials:
                raise ValueError(f"serial_number {serial!r} 在 {seen_serials[serial]} 与 {filename} 中重复")
            seen_serials[serial] = filename


def _open_one(
    session: _DeviceSession,
    config: dict[str, Any],
    connected: list[tuple[str, str, int]],
    used_indexes: set[int],
) -> CameraHandle:
    index, serial_number = _match_device(config, connected)
    if index in used_indexes:
        raise RuntimeError(f"相机 {config['name']} 与已打开的相机是同一台设备（序列号 {serial_number}）")
    used_indexes.add(index)
    device = session.devices.get_device_by_index(index)
    pipeline = _start_stereo(device, config["stereo"])
    grabber = StereoGrabber(pipeline)
    grabber.start()
    imu_pipeline = _start_imu_pipeline(device, config["imu"]) if config["imu"]["enabled"] else None
    handle = CameraHandle(config["name"], config["device_id"], serial_number, pipeline, grabber, imu_pipeline, session)
    handle.start_imu()
    return handle


def _match_device(config: dict[str, Any], connected: list[tuple[str, str, int]]) -> tuple[int, str]:
    listing = _format_connected(connected)
    serial = config["serial_number"].strip()
    if serial:
        hits = [row for row in connected if row[1] == serial]
        if len(hits) != 1:
            raise RuntimeError(f"找不到相机 {config['name']}（序列号 {serial}）。已连接：{listing}")
    else:
        token = config["device_name_token"]
        hits = [row for row in connected if token in row[0]]
        if len(hits) != 1:
            raise RuntimeError(
                f"相机 {config['name']} 按名称 {token!r} 匹配到 {len(hits)} 台，需要恰好 1 台。已连接：{listing}"
            )
    return hits[0][2], hits[0][1]


def _connected_devices(devices) -> list[tuple[str, str, int]]:
    rows = []
    for index in range(devices.get_count()):
        rows.append(
            (
                devices.get_device_name_by_index(index),
                devices.get_device_serial_number_by_index(index),
                index,
            )
        )
    return rows


def _format_connected(connected: list[tuple[str, str, int]]) -> str:
    if not connected:
        return "(无)"
    return ", ".join(f"{name} ({serial})" for name, serial, _index in connected)


def _start_stereo(device, stereo: dict[str, Any]) -> Pipeline:
    pipeline = Pipeline(device)
    if stereo["disable_laser"] and not _set_laser(device, False):
        print("无法关闭红外投射器，继续使用当前状态")
    config = Config()
    width = int(stereo["width"])
    height = int(stereo["height"])
    fps = int(stereo["fps"])
    for sensor_type in (OBSensorType.LEFT_IR_SENSOR, OBSensorType.RIGHT_IR_SENSOR):
        profiles = pipeline.get_stream_profile_list(sensor_type)
        profile = profiles.get_video_stream_profile(width, height, OBFormat.Y8, fps)
        config.enable_stream(profile)
    if stereo["frame_sync"]:
        try:
            pipeline.enable_frame_sync()
        except Exception as exc:
            print(f"警告: 无法打开帧同步: {exc}")
    pipeline.start(config)
    return pipeline


def _start_imu_pipeline(device, imu: dict[str, Any]) -> Pipeline:
    pipeline = Pipeline(device)
    config = Config()
    sample_rate = _gyro_sample_rate(int(imu["sample_rate_hz"]))
    config.enable_accel_stream(sample_rate=sample_rate)
    config.enable_gyro_stream(sample_rate=sample_rate)
    config.set_frame_aggregate_output_mode(OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
    pipeline.start(config)
    return pipeline


def _set_laser(device, enabled: bool) -> bool:
    try:
        prop = OBPropertyID.OB_PROP_LASER_BOOL
        if device.is_property_supported(prop, OBPermissionType.PERMISSION_READ_WRITE):
            device.set_bool_property(prop, enabled)
            if device.get_bool_property(prop) == enabled:
                print(f"红外投射器已{'打开' if enabled else '关闭'} (OB_PROP_LASER_BOOL)")
                return True
    except Exception as exc:
        print(f"OB_PROP_LASER_BOOL 不可用: {exc}")
    try:
        prop = OBPropertyID.OB_PROP_LASER_CONTROL_INT
        if device.is_property_supported(prop, OBPermissionType.PERMISSION_READ_WRITE):
            device.set_int_property(prop, 1 if enabled else 0)
            print(f"红外投射器已{'打开' if enabled else '关闭'} (OB_PROP_LASER_CONTROL_INT)")
            return True
    except Exception as exc:
        print(f"OB_PROP_LASER_CONTROL_INT 不可用: {exc}")
    return False


def _accel_extrinsic_to_camera(pipeline: Pipeline, camera_profile, imu: dict[str, Any]):
    profiles = pipeline.get_stream_profile_list(OBSensorType.ACCEL_SENSOR)
    try:
        accel_profile = profiles.get_accel_stream_profile(
            _accel_full_scale(str(imu["accel_full_scale"])),
            _gyro_sample_rate(int(imu["sample_rate_hz"])),
        )
    except Exception:
        accel_profile = profiles.get_stream_profile_by_index(0)
    return accel_profile.get_extrinsic_to(camera_profile)


def _make_imu_calibration(extrinsic, imu: dict[str, Any]) -> cuvslam.ImuCalibration:
    calibration = cuvslam.ImuCalibration()
    calibration.rig_from_imu = _extrinsic_to_pose(extrinsic)
    calibration.gyroscope_noise_density = float(imu["gyroscope_noise_density"])
    calibration.gyroscope_random_walk = float(imu["gyroscope_random_walk"])
    calibration.accelerometer_noise_density = float(imu["accelerometer_noise_density"])
    calibration.accelerometer_random_walk = float(imu["accelerometer_random_walk"])
    calibration.frequency = float(imu["sample_rate_hz"])
    return calibration


def _camera_from_intrinsic(intrinsic, extrinsic=None) -> cuvslam.Camera:
    camera = cuvslam.Camera()
    camera.distortion = cuvslam.Distortion(cuvslam.Distortion.Model.Pinhole)
    camera.focal = (intrinsic.fx, intrinsic.fy)
    camera.principal = (intrinsic.cx, intrinsic.cy)
    camera.size = (intrinsic.width, intrinsic.height)
    if extrinsic is not None:
        camera.rig_from_camera = _extrinsic_to_pose(extrinsic)
    return camera


def _extrinsic_to_pose(extrinsic) -> cuvslam.Pose:
    rotation = np.array(extrinsic.rot).reshape(3, 3)
    translation = np.array(extrinsic.transform) / 1000.0
    return cuvslam.Pose(rotation=Rotation.from_matrix(rotation).as_quat(), translation=translation)


def _gyro_sample_rate(sample_rate_hz: int):
    name = f"SAMPLE_RATE_{sample_rate_hz}_HZ"
    if not hasattr(OBGyroSampleRate, name):
        raise ValueError(f"不支持的 IMU 采样率 {sample_rate_hz} Hz")
    return getattr(OBGyroSampleRate, name)


def _accel_full_scale(full_scale: str):
    name = f"ACCEL_FS_{full_scale}"
    if not hasattr(OBAccelFullScaleRange, name):
        raise ValueError(f"不支持的加速度计量程 {full_scale}")
    return getattr(OBAccelFullScaleRange, name)


def _ir_to_gray(frame) -> Optional[np.ndarray]:
    video = frame.as_video_frame()
    data = np.asanyarray(video.get_data())
    height = video.get_height()
    width = video.get_width()
    if video.get_format() == OBFormat.Y8:
        return data.reshape((height, width)).astype(np.uint8)
    if video.get_format() == OBFormat.Y16:
        pixels = np.frombuffer(data, dtype=np.uint16).reshape((height, width))
        return (pixels / 256).astype(np.uint8)
    print(f"不支持的红外格式: {video.get_format()}")
    return None


def _require(data: dict[str, Any], key: str, filename: str) -> Any:
    if key not in data or (data[key] is None and key != "serial_number"):
        raise ValueError(f"{filename}: 缺少字段 '{key}'")
    return data[key]


def _require_mapping(data: dict[str, Any], key: str, filename: str) -> dict[str, Any]:
    value = _require(data, key, filename)
    if not isinstance(value, dict):
        raise ValueError(f"{filename}: 字段 '{key}' 必须是映射")
    return value

