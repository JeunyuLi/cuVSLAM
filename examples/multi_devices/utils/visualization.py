"""Rerun views for the head camera and any number of wrist cameras."""

from __future__ import annotations

import os
import sys
from typing import Optional, Sequence

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

CAMERA_COLORS = [
    [0, 200, 80],
    [80, 140, 255],
    [255, 160, 40],
    [220, 80, 180],
    [255, 220, 40],
    [80, 220, 220],
    [180, 80, 255],
    [255, 90, 90],
]
_AXIS_COLORS = {"x": [255, 80, 80], "y": [80, 200, 80], "z": [80, 140, 255]}
_SIDES = ("left_ir", "right_ir")


def color_from_id(identifier: int) -> list[int]:
    """Stable pseudo-random color for a landmark or feature id."""
    identifier = int(identifier)
    return [(identifier * 17) % 256, (identifier * 31) % 256, (identifier * 47) % 256]


def camera_color(device_id: int) -> list[int]:
    """Color for a camera. device_id 0 is green and 1 is blue."""
    return CAMERA_COLORS[int(device_id) % len(CAMERA_COLORS)]


def prepare_display() -> None:
    """Let the Rerun viewer start from this conda environment."""
    env_bin = os.path.dirname(sys.executable)
    os.environ["PATH"] = env_bin + os.pathsep + os.environ.get("PATH", "")
    if os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
        return
    for display in ("0", "1"):
        if os.path.exists(f"/tmp/.X11-unix/X{display}"):
            os.environ["DISPLAY"] = f":{display}"
            return


class MultiDeviceVisualizer:
    """Left column holds each camera's images and its IMU plots. The right column is the 3D view."""

    def __init__(self, cameras: list[tuple[str, int]], imu_names: list[str]) -> None:
        prepare_display()
        self._colors = {name: camera_color(device_id) for name, device_id in cameras}
        self._trajectories: dict[str, list[np.ndarray]] = {}
        self._frame: Optional[int] = None
        rr.init("multi_devices", spawn=True)
        rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Y_DOWN, static=True)
        image_rows = [
            rrb.Horizontal(
                contents=[
                    rrb.Spatial2DView(origin=f"world/{name}/rig/left_ir", name=f"{name} left_ir"),
                    rrb.Spatial2DView(origin=f"world/{name}/rig/right_ir", name=f"{name} right_ir"),
                ]
            )
            for name, _device_id in cameras
        ]
        for name in imu_names:
            image_rows.append(rrb.TimeSeriesView(origin=f"imu/{name}/accel", name=f"{name} accel"))
            image_rows.append(rrb.TimeSeriesView(origin=f"imu/{name}/gyro", name=f"{name} gyro"))
            self._log_imu_style(name)
        rr.send_blueprint(
            rrb.Blueprint(
                rrb.TimePanel(state="collapsed"),
                rrb.Horizontal(
                    column_shares=[0.45, 0.55],
                    contents=[
                        rrb.Vertical(contents=image_rows),
                        rrb.Spatial3DView(
                            origin="world",
                            name="3D",
                            contents=["+ /**", "- /**/image", "- /**/features"],
                        ),
                    ],
                ),
            ),
            make_active=True,
        )

    def set_frame(self, index: int) -> None:
        """Set the frame timeline used by the next log calls."""
        self._frame = int(index)

    def log_rig(self, name: str, rig) -> None:
        """Log both cameras' extrinsics and intrinsics once."""
        for index, side in enumerate(_SIDES):
            camera = rig.cameras[index]
            pose = camera.rig_from_camera
            width, height = camera.size
            focal_x, focal_y = camera.focal
            principal_x, principal_y = camera.principal
            rr.log(
                f"world/{name}/rig/{side}",
                rr.Transform3D(
                    translation=np.asarray(pose.translation),
                    rotation=rr.Quaternion(xyzw=np.asarray(pose.rotation)),
                    relation=rr.TransformRelation.ParentFromChild,
                ),
                rr.Pinhole(
                    image_from_camera=np.array(
                        [[focal_x, 0.0, principal_x], [0.0, focal_y, principal_y], [0.0, 0.0, 1.0]]
                    ),
                    width=int(width),
                    height=int(height),
                    image_plane_distance=0.1,
                ),
                static=True,
            )

    def log_stereo(self, name: str, timestamp_ns: int, left: np.ndarray, right: np.ndarray) -> None:
        """Log the left and right infrared images."""
        self._set_times(timestamp_ns)
        rr.log(f"world/{name}/rig/left_ir/image", rr.Image(left).compress(jpeg_quality=80))
        rr.log(f"world/{name}/rig/right_ir/image", rr.Image(right).compress(jpeg_quality=80))

    def log_features(self, name: str, camera_index: int, observations: Sequence) -> None:
        """Log feature points on left_ir (0) or right_ir (1)."""
        if camera_index not in (0, 1):
            raise ValueError(f"camera_index 必须是 0 或 1，当前为 {camera_index}")
        if observations:
            points = [[obs.u, obs.v] for obs in observations]
            colors = [color_from_id(obs.id) for obs in observations]
        else:
            points = []
            colors = []
        self._set_times(None)
        rr.log(
            f"world/{name}/rig/{_SIDES[camera_index]}/features",
            rr.Points2D(points, radii=5, colors=colors),
        )

    def log_pose(self, name: str, pose) -> None:
        """Move the rig and append its trajectory in the shared world frame."""
        translation = np.asarray(pose.translation, dtype=np.float64)
        trajectory = self._trajectories.setdefault(name, [])
        trajectory.append(translation.copy())
        self._set_times(None)
        rr.log(
            f"world/{name}/rig",
            rr.Transform3D(translation=translation, quaternion=np.asarray(pose.rotation)),
        )
        if len(trajectory) >= 2:
            rr.log(
                f"world/{name}/trajectory",
                rr.LineStrips3D([np.vstack(trajectory)], colors=[self._colors.get(name, [255, 255, 255])]),
            )

    def log_camera_landmarks(self, name: str, landmarks: Sequence) -> None:
        """Log the current frame's landmarks in the shared world frame."""
        points = [landmark.coords for landmark in landmarks]
        color = self._colors.get(name, [255, 255, 255])
        self._set_times(None)
        rr.log(f"world/{name}/landmarks", rr.Points3D(points, radii=0.02, colors=[color]))

    def log_map_landmarks(self, landmarks: Sequence) -> None:
        """Log the shared map. Each landmark is colored by its id."""
        points = [landmark.coords for landmark in landmarks]
        colors = [color_from_id(landmark.id) for landmark in landmarks]
        self._set_times(None)
        rr.log("world/map/landmarks", rr.Points3D(points, radii=0.01, colors=colors))

    def log_imu(self, name: str, measurements: Sequence) -> None:
        """Log accelerometer and gyroscope samples on the sensor_time timeline."""
        for measurement in measurements:
            self._set_times(int(measurement.timestamp_ns))
            accel = measurement.linear_accelerations
            gyro = measurement.angular_velocities
            for axis, accel_value, gyro_value in zip("xyz", accel, gyro):
                rr.log(f"imu/{name}/accel/{axis}", rr.Scalars(float(accel_value)))
                rr.log(f"imu/{name}/gyro/{axis}", rr.Scalars(float(gyro_value)))

    def _log_imu_style(self, name: str) -> None:
        for kind in ("accel", "gyro"):
            for axis, color in _AXIS_COLORS.items():
                rr.log(
                    f"imu/{name}/{kind}/{axis}",
                    rr.SeriesLines(colors=color, names=f"{kind} {axis}"),
                    static=True,
                )

    def _set_times(self, timestamp_ns: Optional[int]) -> None:
        if self._frame is not None:
            rr.set_time("frame", sequence=self._frame)
        if timestamp_ns is not None:
            rr.set_time("sensor_time", timestamp=np.datetime64(timestamp_ns, "ns"))
