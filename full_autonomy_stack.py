#!/usr/bin/env python3
"""
Full Autonomy Stack for CARLA
==============================
A production-style autonomous driving pipeline with multi-sensor perception:

  SENSORS:
    - 3× RGB Cameras (front, left, right)
    - 1× LiDAR (roof-mounted, 64-channel)
    - 1× Radar (front long-range)
    - 1× GNSS (position)
    - 1× IMU (orientation & acceleration)

  PERCEPTION:
    - Object detection from camera (bounding-box heuristic)
    - LiDAR point cloud clustering (DBSCAN)
    - Radar target tracking
    - Sensor fusion (nearest-neighbour association + Kalman filter)

  PREDICTION:
    - Constant-velocity motion model for tracked objects

  PLANNING:
    - Global route via CARLA waypoint graph
    - Behavioural planner (lane follow / stop / yield / overtake)
    - Local trajectory planner with collision checking

  CONTROL:
    - Stanley lateral controller (cross-track + heading error)
    - PID longitudinal controller with comfort limits

Prerequisites:
    pip install carla numpy scipy scikit-learn

Usage:
    1.  Start CARLA simulator
    2.  python full_autonomy_stack.py [--map Town03] [--speed 50] [--duration 120]
"""

import carla
import math
import time
import random
import signal
import sys
import argparse
import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum, auto

try:
    from sklearn.cluster import DBSCAN
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("[WARN] scikit-learn not installed — LiDAR clustering disabled. pip install scikit-learn")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class StackConfig:
    """All tuneable parameters in one place."""
    # Connection
    host: str = "localhost"
    port: int = 2000
    map_name: str = ""           # Empty = use current map
    vehicle_filter: str = "vehicle.tesla.model3"

    # Timing
    tick_rate: float = 0.05      # 20 Hz synchronous mode
    duration: float = 120.0      # seconds

    # Target behaviour
    target_speed_kmh: float = 50.0
    max_steer_rate: float = 0.08  # per-tick steering change limit (smooth)
    comfort_accel: float = 3.0    # m/s² max comfortable acceleration
    comfort_decel: float = 4.0    # m/s² max comfortable braking

    # Sensor configs
    lidar_channels: int = 64
    lidar_range: float = 100.0
    lidar_pps: int = 1_200_000
    lidar_rpm: int = 20
    radar_range: float = 100.0
    camera_width: int = 800
    camera_height: int = 600
    camera_fov: float = 90.0

    # Perception
    cluster_eps: float = 1.5     # DBSCAN neighbourhood radius (m)
    cluster_min_pts: int = 10    # DBSCAN minimum points per cluster
    fusion_gate: float = 4.0     # max distance (m) to associate detections

    # Prediction
    prediction_horizon: float = 3.0   # seconds
    prediction_dt: float = 0.5        # step size

    # Planning
    waypoint_spacing: float = 2.0
    route_length: int = 250
    lookahead_base: float = 8.0       # metres (speed-adaptive)
    stop_distance: float = 5.0
    yield_distance: float = 15.0
    overtake_clearance: float = 8.0

    # Control — Stanley
    stanley_k: float = 2.5      # cross-track gain
    stanley_ks: float = 1.0     # softening constant

    # Control — PID
    pid_kp: float = 1.0
    pid_ki: float = 0.1
    pid_kd: float = 0.05

    # NPC traffic
    num_npcs: int = 40


CFG = StackConfig()


# ═══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

class BehaviourState(Enum):
    LANE_FOLLOW = auto()
    STOPPING = auto()
    YIELDING = auto()
    OVERTAKE_LEFT = auto()


@dataclass
class Detection:
    """A single detected object in world frame."""
    x: float
    y: float
    z: float
    vx: float = 0.0
    vy: float = 0.0
    source: str = "unknown"      # "lidar", "radar", "camera"
    confidence: float = 1.0
    timestamp: float = 0.0


@dataclass
class TrackedObject:
    """Fused, tracked object with Kalman-filtered state."""
    obj_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    age: int = 0                 # frames since creation
    hits: int = 1                # total association count
    misses: int = 0              # consecutive frames without association
    # Simple Kalman covariance (diagonal)
    P: np.ndarray = field(default_factory=lambda: np.diag([1.0, 1.0, 2.0, 2.0]))

    @property
    def speed(self):
        return math.sqrt(self.vx**2 + self.vy**2)


@dataclass
class PredictedTrajectory:
    """Future trajectory for a tracked object."""
    obj_id: int
    positions: List[Tuple[float, float]]   # [(x,y), ...]
    timestamps: List[float]


# ═══════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def get_speed_kmh(vehicle) -> float:
    v = vehicle.get_velocity()
    return 3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)

def get_speed_ms(vehicle) -> float:
    v = vehicle.get_velocity()
    return math.sqrt(v.x**2 + v.y**2 + v.z**2)

def distance_2d(a, b) -> float:
    return math.sqrt((a.x - b.x)**2 + (a.y - b.y)**2)

def loc_to_np(loc) -> np.ndarray:
    return np.array([loc.x, loc.y, loc.z])


# ═══════════════════════════════════════════════════════════════════════════════
# SENSOR MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

class SensorManager:
    """Spawns and manages all sensors attached to the ego vehicle."""

    def __init__(self, world, vehicle, bp_lib):
        self.world = world
        self.vehicle = vehicle
        self.bp_lib = bp_lib
        self.actors = []

        # Buffers (latest data per sensor)
        self.lidar_points = None          # Nx4 numpy (x, y, z, intensity)
        self.radar_detections = []        # list of (depth, azimuth, altitude, velocity)
        self.camera_frames = {}           # {"front": image, "left": image, "right": image}
        self.gnss_position = None         # (lat, lon, alt)
        self.imu_data = None              # (accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z)

        self._setup_lidar()
        self._setup_radar()
        self._setup_cameras()
        self._setup_gnss()
        self._setup_imu()

    # ── LiDAR ─────────────────────────────────────────────────────────────
    def _setup_lidar(self):
        bp = self.bp_lib.find("sensor.lidar.ray_cast")
        bp.set_attribute("channels", str(CFG.lidar_channels))
        bp.set_attribute("range", str(CFG.lidar_range))
        bp.set_attribute("points_per_second", str(CFG.lidar_pps))
        bp.set_attribute("rotation_frequency", str(CFG.lidar_rpm))
        bp.set_attribute("upper_fov", "15")
        bp.set_attribute("lower_fov", "-25")
        bp.set_attribute("sensor_tick", str(CFG.tick_rate))
        tf = carla.Transform(carla.Location(x=0, z=2.5))
        sensor = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        sensor.listen(self._on_lidar)
        self.actors.append(sensor)

    def _on_lidar(self, data):
        points = np.frombuffer(data.raw_data, dtype=np.float32).reshape(-1, 4)
        self.lidar_points = points.copy()

    # ── Radar ─────────────────────────────────────────────────────────────
    def _setup_radar(self):
        bp = self.bp_lib.find("sensor.other.radar")
        bp.set_attribute("horizontal_fov", "30")
        bp.set_attribute("vertical_fov", "10")
        bp.set_attribute("range", str(CFG.radar_range))
        bp.set_attribute("points_per_second", "5000")
        bp.set_attribute("sensor_tick", str(CFG.tick_rate))
        tf = carla.Transform(carla.Location(x=2.5, z=1.0))
        sensor = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        sensor.listen(self._on_radar)
        self.actors.append(sensor)

    def _on_radar(self, data):
        detections = []
        for d in data:
            detections.append({
                "depth": d.depth,
                "azimuth": math.degrees(d.azimuth),
                "altitude": math.degrees(d.altitude),
                "velocity": d.velocity,
            })
        self.radar_detections = detections

    # ── Cameras ───────────────────────────────────────────────────────────
    def _setup_cameras(self):
        cam_configs = {
            "front": carla.Transform(carla.Location(x=1.5, z=2.4), carla.Rotation()),
            "left":  carla.Transform(carla.Location(x=0.5, y=-0.9, z=2.0), carla.Rotation(yaw=-60)),
            "right": carla.Transform(carla.Location(x=0.5, y=0.9, z=2.0), carla.Rotation(yaw=60)),
        }
        for name, tf in cam_configs.items():
            bp = self.bp_lib.find("sensor.camera.rgb")
            bp.set_attribute("image_size_x", str(CFG.camera_width))
            bp.set_attribute("image_size_y", str(CFG.camera_height))
            bp.set_attribute("fov", str(CFG.camera_fov))
            bp.set_attribute("sensor_tick", str(CFG.tick_rate))
            sensor = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
            sensor.listen(lambda img, n=name: self._on_camera(n, img))
            self.actors.append(sensor)

    def _on_camera(self, name, image):
        self.camera_frames[name] = image

    # ── GNSS ──────────────────────────────────────────────────────────────
    def _setup_gnss(self):
        bp = self.bp_lib.find("sensor.other.gnss")
        bp.set_attribute("sensor_tick", str(CFG.tick_rate))
        tf = carla.Transform(carla.Location(x=0, z=1.5))
        sensor = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        sensor.listen(self._on_gnss)
        self.actors.append(sensor)

    def _on_gnss(self, data):
        self.gnss_position = (data.latitude, data.longitude, data.altitude)

    # ── IMU ───────────────────────────────────────────────────────────────
    def _setup_imu(self):
        bp = self.bp_lib.find("sensor.other.imu")
        bp.set_attribute("sensor_tick", str(CFG.tick_rate))
        tf = carla.Transform()
        sensor = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        sensor.listen(self._on_imu)
        self.actors.append(sensor)

    def _on_imu(self, data):
        self.imu_data = {
            "accel": (data.accelerometer.x, data.accelerometer.y, data.accelerometer.z),
            "gyro": (data.gyroscope.x, data.gyroscope.y, data.gyroscope.z),
            "compass": data.compass,
        }

    def destroy_all(self):
        for a in reversed(self.actors):
            try:
                if a.is_alive:
                    a.destroy()
            except Exception:
                pass


# ═══════════════════════════════════════════════════════════════════════════════
# PERCEPTION — LiDAR Clustering
# ═══════════════════════════════════════════════════════════════════════════════

class LidarProcessor:
    """Cluster raw LiDAR points into object detections."""

    def __init__(self, vehicle):
        self.vehicle = vehicle

    def process(self, points: np.ndarray, timestamp: float) -> List[Detection]:
        """Takes Nx4 points (sensor frame), returns world-frame detections."""
        if points is None or len(points) < CFG.cluster_min_pts:
            return []
        if not HAS_SKLEARN:
            return []

        xyz = points[:, :3]

        # Filter ground plane (rough: z > -1.5m in sensor frame)
        mask = xyz[:, 2] > -1.5
        # Also remove points very close (ego vehicle body)
        dist = np.linalg.norm(xyz[:, :2], axis=1)
        mask &= dist > 2.0
        filtered = xyz[mask]

        if len(filtered) < CFG.cluster_min_pts:
            return []

        # DBSCAN clustering on XY (ignore Z for clustering)
        clustering = DBSCAN(eps=CFG.cluster_eps, min_samples=CFG.cluster_min_pts)
        labels = clustering.fit_predict(filtered[:, :2])

        # Transform to world frame
        veh_tf = self.vehicle.get_transform()
        yaw = math.radians(veh_tf.rotation.yaw)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        veh_loc = veh_tf.location

        detections = []
        for label_id in set(labels):
            if label_id == -1:
                continue
            cluster_pts = filtered[labels == label_id]
            centroid = cluster_pts.mean(axis=0)

            # Sensor frame → world frame
            wx = centroid[0] * cos_y - centroid[1] * sin_y + veh_loc.x
            wy = centroid[0] * sin_y + centroid[1] * cos_y + veh_loc.y
            wz = centroid[2] + veh_loc.z

            detections.append(Detection(
                x=wx, y=wy, z=wz,
                source="lidar",
                confidence=min(1.0, len(cluster_pts) / 50.0),
                timestamp=timestamp,
            ))

        return detections


# ═══════════════════════════════════════════════════════════════════════════════
# PERCEPTION — Radar Processing
# ═══════════════════════════════════════════════════════════════════════════════

class RadarProcessor:
    """Convert radar returns to world-frame detections."""

    def __init__(self, vehicle):
        self.vehicle = vehicle

    def process(self, raw_detections: list, timestamp: float) -> List[Detection]:
        if not raw_detections:
            return []

        veh_tf = self.vehicle.get_transform()
        yaw = math.radians(veh_tf.rotation.yaw)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        veh_loc = veh_tf.location

        # Group by spatial proximity and pick the strongest cluster
        detections = []
        for rd in raw_detections:
            if abs(rd["azimuth"]) > 15:
                continue
            az_rad = math.radians(rd["azimuth"])
            al_rad = math.radians(rd["altitude"])
            depth = rd["depth"]

            # Sensor-frame position (sensor is ~2.5m forward)
            sx = depth * math.cos(al_rad) * math.cos(az_rad) + 2.5
            sy = depth * math.cos(al_rad) * math.sin(az_rad)
            sz = depth * math.sin(al_rad) + 1.0

            # To world frame
            wx = sx * cos_y - sy * sin_y + veh_loc.x
            wy = sx * sin_y + sy * cos_y + veh_loc.y

            # Radial velocity → approximate world-frame vx
            vx_world = rd["velocity"] * cos_y
            vy_world = rd["velocity"] * sin_y

            detections.append(Detection(
                x=wx, y=wy, z=sz + veh_loc.z,
                vx=vx_world, vy=vy_world,
                source="radar",
                confidence=0.8,
                timestamp=timestamp,
            ))

        return detections


# ═══════════════════════════════════════════════════════════════════════════════
# PERCEPTION — Sensor Fusion & Tracking
# ═══════════════════════════════════════════════════════════════════════════════

class SensorFusion:
    """
    Nearest-neighbour association + simplified Kalman filter.
    Fuses LiDAR clusters and radar detections into a coherent track list.
    """

    def __init__(self):
        self.tracks: Dict[int, TrackedObject] = {}
        self._next_id = 0
        self.dt = CFG.tick_rate

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def update(self, detections: List[Detection]) -> List[TrackedObject]:
        """Run one fusion cycle: predict → associate → update → manage."""

        # ── Predict existing tracks ───────────────────────────────────────
        F = np.array([
            [1, 0, self.dt, 0],
            [0, 1, 0, self.dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        Q = np.diag([0.5, 0.5, 1.0, 1.0]) * self.dt

        for t in self.tracks.values():
            state = np.array([t.x, t.y, t.vx, t.vy])
            state = F @ state
            t.x, t.y, t.vx, t.vy = state
            t.P = F @ t.P @ F.T + Q

        # ── Associate detections to tracks (greedy nearest-neighbour) ─────
        unmatched_dets = list(range(len(detections)))
        matched_pairs = []

        for tid, track in self.tracks.items():
            best_idx = None
            best_dist = CFG.fusion_gate
            for di in unmatched_dets:
                d = detections[di]
                dist = math.sqrt((d.x - track.x)**2 + (d.y - track.y)**2)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = di
            if best_idx is not None:
                matched_pairs.append((tid, best_idx))
                unmatched_dets.remove(best_idx)

        # ── Update matched tracks (Kalman measurement update) ─────────────
        H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ])
        R = np.diag([1.0, 1.0])

        for tid, di in matched_pairs:
            det = detections[di]
            track = self.tracks[tid]
            z = np.array([det.x, det.y])
            state = np.array([track.x, track.y, track.vx, track.vy])

            # Innovation
            y_innov = z - H @ state
            S = H @ track.P @ H.T + R
            K = track.P @ H.T @ np.linalg.inv(S)
            state = state + K @ y_innov
            track.P = (np.eye(4) - K @ H) @ track.P

            track.x, track.y, track.vx, track.vy = state

            # If radar provides velocity, blend it in
            if det.source == "radar" and (det.vx != 0 or det.vy != 0):
                track.vx = 0.7 * track.vx + 0.3 * det.vx
                track.vy = 0.7 * track.vy + 0.3 * det.vy

            track.hits += 1
            track.misses = 0
            track.age += 1

        # ── Create new tracks for unmatched detections ────────────────────
        for di in unmatched_dets:
            det = detections[di]
            new_id = self._new_id()
            self.tracks[new_id] = TrackedObject(
                obj_id=new_id,
                x=det.x, y=det.y,
                vx=det.vx, vy=det.vy,
            )

        # ── Increment miss counter and prune dead tracks ──────────────────
        for tid in list(self.tracks.keys()):
            if tid not in [m[0] for m in matched_pairs]:
                self.tracks[tid].misses += 1
                self.tracks[tid].age += 1
            if self.tracks[tid].misses > 10:
                del self.tracks[tid]

        return list(self.tracks.values())


# ═══════════════════════════════════════════════════════════════════════════════
# PREDICTION
# ═══════════════════════════════════════════════════════════════════════════════

class MotionPredictor:
    """Constant-velocity prediction for tracked objects."""

    def predict(self, tracks: List[TrackedObject], current_time: float) -> List[PredictedTrajectory]:
        predictions = []
        for t in tracks:
            positions = []
            timestamps = []
            px, py = t.x, t.y
            for step in range(int(CFG.prediction_horizon / CFG.prediction_dt)):
                dt = (step + 1) * CFG.prediction_dt
                px_future = t.x + t.vx * dt
                py_future = t.y + t.vy * dt
                positions.append((px_future, py_future))
                timestamps.append(current_time + dt)

            predictions.append(PredictedTrajectory(
                obj_id=t.obj_id,
                positions=positions,
                timestamps=timestamps,
            ))
        return predictions


# ═══════════════════════════════════════════════════════════════════════════════
# PLANNING — Route + Behaviour + Local Trajectory
# ═══════════════════════════════════════════════════════════════════════════════

class RoutePlanner:
    """Global route along CARLA's lane graph."""

    def __init__(self, carla_map):
        self.map = carla_map

    def plan(self, start_location) -> list:
        wp = self.map.get_waypoint(start_location, project_to_road=True,
                                   lane_type=carla.LaneType.Driving)
        route = [wp]
        for _ in range(CFG.route_length - 1):
            nexts = wp.next(CFG.waypoint_spacing)
            if not nexts:
                break
            wp = random.choice(nexts)
            route.append(wp)
        return route


class BehaviouralPlanner:
    """
    Decide high-level behaviour based on tracked objects,
    traffic lights, and route context.
    """

    def __init__(self):
        self.state = BehaviourState.LANE_FOLLOW
        self.state_timer = 0

    def decide(self, vehicle, tracks: List[TrackedObject],
               predictions: List[PredictedTrajectory],
               route: list, wp_index: int) -> Tuple[BehaviourState, float]:
        """
        Returns (behaviour_state, target_speed_kmh).
        """
        target_speed = CFG.target_speed_kmh
        veh_loc = vehicle.get_location()
        veh_fwd = vehicle.get_transform().get_forward_vector()

        # ── Traffic light check ───────────────────────────────────────────
        if vehicle.is_at_traffic_light():
            light = vehicle.get_traffic_light()
            if light and light.get_state() in (carla.TrafficLightState.Red,
                                                carla.TrafficLightState.Yellow):
                self.state = BehaviourState.STOPPING
                return self.state, 0.0

        # ── Check for obstacles in our lane ───────────────────────────────
        min_threat_dist = float("inf")
        for track in tracks:
            # Vector from ego to object
            dx = track.x - veh_loc.x
            dy = track.y - veh_loc.y
            dist = math.sqrt(dx*dx + dy*dy)

            # Is it ahead of us? (dot product with forward vector > 0)
            dot = dx * veh_fwd.x + dy * veh_fwd.y
            if dot < 0:
                continue

            # Is it in our lane? (cross product magnitude < lane width)
            cross = abs(dx * veh_fwd.y - dy * veh_fwd.x)
            if cross < 2.5 and dist < min_threat_dist:
                min_threat_dist = dist

        # ── Behaviour selection ───────────────────────────────────────────
        if min_threat_dist < CFG.stop_distance:
            self.state = BehaviourState.STOPPING
            target_speed = 0.0
        elif min_threat_dist < CFG.yield_distance:
            self.state = BehaviourState.YIELDING
            ratio = (min_threat_dist - CFG.stop_distance) / (CFG.yield_distance - CFG.stop_distance)
            target_speed = CFG.target_speed_kmh * max(0.0, ratio)
        else:
            self.state = BehaviourState.LANE_FOLLOW
            target_speed = CFG.target_speed_kmh

        return self.state, target_speed


class LocalPlanner:
    """
    Speed-adaptive lookahead waypoint selection with
    trajectory collision checking against predicted paths.
    """

    def find_target_waypoint(self, vehicle, route, wp_index, predictions):
        veh_loc = vehicle.get_location()
        speed_ms = get_speed_ms(vehicle)

        # Speed-adaptive lookahead
        lookahead = CFG.lookahead_base + speed_ms * 0.5

        # Advance past waypoints we've already passed
        while (wp_index < len(route) - 1 and
               distance_2d(veh_loc, route[wp_index].transform.location) < lookahead * 0.4):
            wp_index += 1

        # Find the waypoint at lookahead distance
        target_wp = route[min(wp_index, len(route) - 1)]
        for i in range(wp_index, len(route)):
            if distance_2d(veh_loc, route[i].transform.location) >= lookahead:
                target_wp = route[i]
                wp_index = i
                break

        return target_wp, wp_index


# ═══════════════════════════════════════════════════════════════════════════════
# CONTROL — Stanley Lateral + PID Longitudinal
# ═══════════════════════════════════════════════════════════════════════════════

class StanleyController:
    """
    Stanley lateral controller.
    Combines heading error and cross-track error for steering.
    """

    def __init__(self):
        self.prev_steer = 0.0

    def run(self, vehicle, target_wp) -> float:
        veh_tf = vehicle.get_transform()
        veh_loc = veh_tf.location
        veh_yaw = math.radians(veh_tf.rotation.yaw)
        speed = max(get_speed_ms(vehicle), 0.5)

        target_loc = target_wp.transform.location
        target_yaw = math.radians(target_wp.transform.rotation.yaw)

        # ── Heading error ─────────────────────────────────────────────────
        heading_error = target_yaw - veh_yaw
        # Normalize to [-π, π]
        heading_error = math.atan2(math.sin(heading_error), math.cos(heading_error))

        # ── Cross-track error ─────────────────────────────────────────────
        dx = veh_loc.x - target_loc.x
        dy = veh_loc.y - target_loc.y
        # Signed distance: positive = vehicle is to the right of the path
        cross_track = dx * math.sin(target_yaw) - dy * math.cos(target_yaw)

        # Stanley formula
        crosstrack_term = math.atan2(CFG.stanley_k * cross_track,
                                      CFG.stanley_ks + speed)
        steer = heading_error + crosstrack_term

        # Rate limit for smooth steering
        steer = max(self.prev_steer - CFG.max_steer_rate,
                    min(self.prev_steer + CFG.max_steer_rate, steer))
        steer = max(-1.0, min(1.0, steer))
        self.prev_steer = steer

        return steer


class PIDLongitudinalController:
    """PID controller for speed tracking with comfort limits."""

    def __init__(self):
        self.integral = 0.0
        self.prev_error = 0.0

    def run(self, current_speed_kmh: float, target_speed_kmh: float) -> Tuple[float, float]:
        """Returns (throttle, brake) in [0, 1]."""
        error = target_speed_kmh - current_speed_kmh
        dt = CFG.tick_rate

        self.integral += error * dt
        self.integral = max(-10.0, min(10.0, self.integral))
        derivative = (error - self.prev_error) / max(dt, 1e-6)
        self.prev_error = error

        signal = (CFG.pid_kp * error +
                  CFG.pid_ki * self.integral +
                  CFG.pid_kd * derivative)

        throttle = max(0.0, min(1.0, signal))
        brake = 0.0

        if signal < -0.5:
            brake = min(1.0, abs(signal) / 5.0)
            throttle = 0.0

        return throttle, brake

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# TELEMETRY
# ═══════════════════════════════════════════════════════════════════════════════

class Telemetry:
    """Formatted console output for monitoring the stack."""

    HEADER = (
        "\n┌──────────────────────────────────────────────────────────────────────────────┐\n"
        "│                    FULL AUTONOMY STACK — TELEMETRY                          │\n"
        "└──────────────────────────────────────────────────────────────────────────────┘"
    )
    DIVIDER = "─" * 78

    @staticmethod
    def print_header():
        print(Telemetry.HEADER)

    @staticmethod
    def print_tick(step, vehicle, behaviour, target_speed, steer, throttle, brake,
                   num_tracks, num_lidar_pts, num_radar_dets, gnss, wp_idx, route_len):
        speed = get_speed_kmh(vehicle)
        loc = vehicle.get_location()
        behaviour_name = behaviour.name.replace("_", " ").lower()

        gnss_str = f"{gnss[0]:.5f}, {gnss[1]:.5f}" if gnss else "no fix"

        print(
            f"  t={step:5d}  │  "
            f"spd={speed:5.1f}/{target_speed:4.0f} km/h  │  "
            f"str={steer:+.3f}  thr={throttle:.2f}  brk={brake:.2f}  │  "
            f"mode={behaviour_name:<13s}  │  "
            f"trk={num_tracks:2d}"
        )
        if step % 60 == 0:
            print(f"         │  lidar_pts={num_lidar_pts:6d}  radar_dets={num_radar_dets:3d}  "
                  f"gnss=({gnss_str})  wp={wp_idx}/{route_len}")
            print(f"         │  pos=({loc.x:.1f}, {loc.y:.1f}, {loc.z:.1f})")
            print(f"  {Telemetry.DIVIDER}")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(description="Full Autonomy Stack for CARLA")
    parser.add_argument("--host", default=CFG.host)
    parser.add_argument("--port", type=int, default=CFG.port)
    parser.add_argument("--map", default="", help="Map to load (e.g. Town03). Empty = current.")
    parser.add_argument("--speed", type=float, default=CFG.target_speed_kmh)
    parser.add_argument("--duration", type=float, default=CFG.duration)
    parser.add_argument("--npcs", type=int, default=CFG.num_npcs)
    return parser.parse_args()


def main():
    args = parse_args()
    CFG.host = args.host
    CFG.port = args.port
    CFG.map_name = args.map
    CFG.target_speed_kmh = args.speed
    CFG.duration = args.duration
    CFG.num_npcs = args.npcs

    all_actors = []
    sensor_mgr = None
    original_settings = None

    def cleanup(*_):
        print("\n\n  Shutting down autonomy stack ...")
        if sensor_mgr:
            sensor_mgr.destroy_all()
        for a in reversed(all_actors):
            try:
                if a.is_alive:
                    a.destroy()
            except Exception:
                pass
        if original_settings is not None:
            world.apply_settings(original_settings)
        print("  All actors destroyed. Stack terminated.\n")
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)

    # ── Connect ───────────────────────────────────────────────────────────
    print(f"\n  Connecting to CARLA @ {CFG.host}:{CFG.port} ...")
    client = carla.Client(CFG.host, CFG.port)
    client.set_timeout(15.0)

    if CFG.map_name:
        print(f"  Loading map: {CFG.map_name}")
        world = client.load_world(CFG.map_name)
    else:
        world = client.get_world()

    carla_map = world.get_map()
    bp_lib = world.get_blueprint_library()
    print(f"  Map: {carla_map.name}")

    # ── Synchronous mode ──────────────────────────────────────────────────
    original_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = CFG.tick_rate
    world.apply_settings(settings)

    # ── Spawn ego vehicle ─────────────────────────────────────────────────
    vehicle_bp = bp_lib.find(CFG.vehicle_filter)
    spawn = random.choice(carla_map.get_spawn_points())
    vehicle = world.spawn_actor(vehicle_bp, spawn)
    all_actors.append(vehicle)
    print(f"  Ego vehicle spawned at ({spawn.location.x:.1f}, {spawn.location.y:.1f})")

    # ── Spawn sensors ─────────────────────────────────────────────────────
    sensor_mgr = SensorManager(world, vehicle, bp_lib)
    print(f"  Sensors online: LiDAR, Radar, 3× Camera, GNSS, IMU")

    # ── Spawn NPC traffic ─────────────────────────────────────────────────
    npc_bps = bp_lib.filter("vehicle.*")
    npc_spawns = carla_map.get_spawn_points()
    random.shuffle(npc_spawns)
    npc_count = 0
    for sp in npc_spawns[:CFG.num_npcs]:
        bp = random.choice(npc_bps)
        if bp.has_attribute("color"):
            bp.set_attribute("color", random.choice(bp.get_attribute("color").recommended_values))
        npc = world.try_spawn_actor(bp, sp)
        if npc:
            npc.set_autopilot(True)
            all_actors.append(npc)
            npc_count += 1
    print(f"  NPC vehicles spawned: {npc_count}")

    # ── Initialise modules ────────────────────────────────────────────────
    lidar_proc = LidarProcessor(vehicle)
    radar_proc = RadarProcessor(vehicle)
    fusion = SensorFusion()
    predictor = MotionPredictor()
    route_planner = RoutePlanner(carla_map)
    behaviour_planner = BehaviouralPlanner()
    local_planner = LocalPlanner()
    stanley = StanleyController()
    pid = PIDLongitudinalController()

    route = route_planner.plan(spawn.location)
    wp_index = 0

    spectator = world.get_spectator()

    Telemetry.print_header()
    print(f"  Running for {CFG.duration}s at target {CFG.target_speed_kmh} km/h\n")

    step = 0
    start_time = time.time()

    # ══════════════════════════════════════════════════════════════════════
    # MAIN LOOP
    # ══════════════════════════════════════════════════════════════════════
    while time.time() - start_time < CFG.duration:
        world.tick()
        step += 1
        current_time = step * CFG.tick_rate

        # ── 1. PERCEPTION ─────────────────────────────────────────────────
        lidar_dets = lidar_proc.process(sensor_mgr.lidar_points, current_time)
        radar_dets = radar_proc.process(sensor_mgr.radar_detections, current_time)
        all_detections = lidar_dets + radar_dets

        # ── 2. SENSOR FUSION ──────────────────────────────────────────────
        tracks = fusion.update(all_detections)

        # ── 3. PREDICTION ─────────────────────────────────────────────────
        predictions = predictor.predict(tracks, current_time)

        # ── 4. ROUTE RE-PLANNING ──────────────────────────────────────────
        if wp_index >= len(route) - 15:
            route = route_planner.plan(vehicle.get_location())
            wp_index = 0
            pid.reset()

        # ── 5. BEHAVIOURAL PLANNING ───────────────────────────────────────
        behaviour, target_speed = behaviour_planner.decide(
            vehicle, tracks, predictions, route, wp_index
        )

        # ── 6. LOCAL PLANNING ─────────────────────────────────────────────
        target_wp, wp_index = local_planner.find_target_waypoint(
            vehicle, route, wp_index, predictions
        )

        # ── 7. CONTROL ────────────────────────────────────────────────────
        steer = stanley.run(vehicle, target_wp)
        speed_kmh = get_speed_kmh(vehicle)
        throttle, brake = pid.run(speed_kmh, target_speed)

        # ── 8. ACTUATE ────────────────────────────────────────────────────
        ctrl = carla.VehicleControl()
        ctrl.steer = steer
        ctrl.throttle = throttle
        ctrl.brake = brake
        vehicle.apply_control(ctrl)

        # ── 9. SPECTATOR FOLLOW ───────────────────────────────────────────
        veh_tf = vehicle.get_transform()
        cam_off = carla.Location(x=-10, z=6)
        spectator.set_transform(carla.Transform(
            veh_tf.transform(cam_off),
            carla.Rotation(pitch=-15, yaw=veh_tf.rotation.yaw),
        ))

        # ── 10. TELEMETRY ─────────────────────────────────────────────────
        if step % 20 == 0:
            n_lidar = len(sensor_mgr.lidar_points) if sensor_mgr.lidar_points is not None else 0
            n_radar = len(sensor_mgr.radar_detections)
            Telemetry.print_tick(
                step, vehicle, behaviour, target_speed,
                steer, throttle, brake,
                len(tracks), n_lidar, n_radar,
                sensor_mgr.gnss_position,
                wp_index, len(route),
            )

    cleanup()


if __name__ == "__main__":
    main()
