"""Biomechanical 3D Rig and Cylindrical Tracker Mounting Layer.

Separates anatomical skeleton reconstruction (Joints & Bones) from the
virtual tracker attachment layer (Trackers mounted onto bones via cylindrical
coordinates: longitudinal position t, radius r, azimuth angle phi, twist psi).

Coordinate frame: Unity left-handed (X right, Y up, Z forward in camera space).
"""

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from mlbodytracking.solve.skeleton import TrackerPose


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, 1.0, 0.0], dtype=float)


@dataclass
class Bone:
    """A directional bone segment with an orthonormal coordinate basis.

    axis_y: normalized vector from start to end (longitudinal axis, +Y up-chain/forward).
    axis_z: anterior vector (+Z facing front of body).
    axis_x: lateral vector (+X pointing to anatomical right, axis_y x axis_z).
    """
    name: str
    start: np.ndarray       # (3,) float
    end: np.ndarray         # (3,) float
    axis_x: np.ndarray     # (3,) float lateral right
    axis_y: np.ndarray     # (3,) float longitudinal
    axis_z: np.ndarray     # (3,) float anterior front
    length: float

    @classmethod
    def from_endpoints(cls, name: str, start: np.ndarray, end: np.ndarray,
                       preferred_forward: Optional[np.ndarray] = None,
                       lateral_hint: Optional[np.ndarray] = None,
                       horizontal: Optional[bool] = None,
                       keep_direction: bool = False,
                       reverse_direction: bool = False) -> "Bone":
        start = np.asarray(start, dtype=float)
        end = np.asarray(end, dtype=float)
        delta = end - start
        length = float(np.linalg.norm(delta))

        # Check if limb is primarily vertical (spine, thigh, shin) or horizontal (foot).
        # Anatomical foot bones pass horizontal=True so lifting the foot >45 deg never
        # triggers a 90 deg basis swap.
        if horizontal is not None:
            is_vertical = not horizontal
        else:
            is_vertical = abs(delta[1]) >= max(abs(delta[0]), abs(delta[2]))
        if is_vertical:
            # Longitudinal bone axis (cranial: pointing up along the body)
            if length < 1e-4:
                y = np.array([0.0, 1.0, 0.0])
            elif reverse_direction:
                y = -delta / length
            else:
                y = delta / length if (keep_direction or delta[1] >= 0) else -delta / length
            y = _unit(y)

            # Forward axis (z): Gram-Schmidt projection of preferred_forward
            if preferred_forward is not None and np.linalg.norm(preferred_forward) > 1e-6:
                fwd = _unit(np.asarray(preferred_forward, dtype=float))
                z = fwd - (fwd @ y) * y
                if np.linalg.norm(z) < 1e-4:
                    z = np.array([0.0, 0.0, -1.0]) - (np.array([0.0, 0.0, -1.0]) @ y) * y
                z = _unit(z)
            else:
                ref = np.array([0.0, 0.0, -1.0])
                z = ref - (ref @ y) * y
                z = _unit(z)

            # Lateral right axis (x): y x z
            x = _unit(np.cross(y, z))
            if lateral_hint is not None and np.linalg.norm(lateral_hint) > 1e-6:
                lat = _unit(np.asarray(lateral_hint, dtype=float))
                if x @ lat < 0:
                    x = -x
                    z = -z
            y = _unit(np.cross(z, x))
        else:
            # Horizontal bone (foot ankle -> toe):
            # axis_y is always along foot towards toes, axis_z is instep normal (up),
            # axis_x is axis_y x axis_z.
            # Prefer an explicit up/instep reference (preferred_forward) when provided
            # so crossing legs or turning the foot sideways never hits a singularity
            # against pelvis lateral_right.
            fwd_foot = _unit(delta) if length > 1e-4 else np.array([0.0, 0.0, -1.0])
            if preferred_forward is not None and np.linalg.norm(preferred_forward) > 1e-6:
                up_ref = _unit(np.asarray(preferred_forward, dtype=float))
                instep_up = up_ref - (up_ref @ fwd_foot) * fwd_foot
            else:
                lat = _unit(np.asarray(lateral_hint, dtype=float)) if lateral_hint is not None else np.array([-1.0, 0.0, 0.0])
                instep_up = np.cross(fwd_foot, lat)
            if float(np.linalg.norm(instep_up)) < 1e-4:
                instep_up = np.array([0.0, 1.0, 0.0])
                instep_up = instep_up - (instep_up @ fwd_foot) * fwd_foot
                if float(np.linalg.norm(instep_up)) < 1e-4:
                    instep_up = np.array([0.0, 0.0, -1.0]) - (np.array([0.0, 0.0, -1.0]) @ fwd_foot) * fwd_foot
            z = _unit(instep_up)
            y = fwd_foot
            x = _unit(np.cross(y, z))

        return cls(name=name, start=start, end=end, axis_x=x, axis_y=y, axis_z=z, length=length)


@dataclass
class Skeleton3D:
    """Anatomical 3D skeleton containing named joints and derived bones."""
    joints: Dict[str, np.ndarray]           # joint_name -> (3,) world position
    bones: Dict[str, Bone] = field(default_factory=dict)

    def get_joint(self, name: str) -> Optional[np.ndarray]:
        return self.joints.get(name)

    def to_dict(self) -> dict:
        """JSON-serializable representation for visualization in web UI."""
        j_out = {k: [round(float(c), 4) for c in v] for k, v in self.joints.items()}
        b_out = []
        for b in self.bones.values():
            b_out.append({
                "name": b.name,
                "start": [round(float(c), 4) for c in b.start],
                "end": [round(float(c), 4) for c in b.end],
                "axis_x": [round(float(c), 4) for c in b.axis_x],
                "axis_y": [round(float(c), 4) for c in b.axis_y],
                "axis_z": [round(float(c), 4) for c in b.axis_z],
                "length": round(b.length, 4)
            })
        return {"joints": j_out, "bones": b_out}


@dataclass
class MountSlot:
    """Cylindrical attachment parameters for a single tracker onto a bone.

    bone: Name of the host bone (e.g. 'spine', 'r_thigh', 'r_shin', 'r_foot').
    t: Position along the bone (0.0 = start joint, 0.5 = midpoint, 1.0 = end joint).
    radius_cm: Radial distance from the bone axis in centimeters (limb thickness).
    azimuth_deg: Angle around the bone axis in degrees:
        0 deg   = anterior (front of body)
        90 deg  = lateral right
        180 deg = posterior (back of body)
        270 deg = medial left (-90 deg)
    twist_deg: Local rotation around the tracker's surface normal.
    pitch_deg: Additional tilt offset.
    yaw_deg: Additional heading offset.
    """
    bone: str
    t: float = 0.5
    radius_cm: float = 0.0
    azimuth_deg: float = 0.0
    twist_deg: float = 0.0
    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    enabled: bool = True

    def to_dict(self) -> dict:
        return {
            "bone": self.bone,
            "t": round(float(self.t), 3),
            "radius_cm": round(float(self.radius_cm), 1),
            "azimuth_deg": round(float(self.azimuth_deg), 1),
            "twist_deg": round(float(self.twist_deg), 1),
            "pitch_deg": round(float(self.pitch_deg), 1),
            "yaw_deg": round(float(self.yaw_deg), 1),
            "enabled": bool(self.enabled),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MountSlot":
        return cls(
            bone=str(d.get("bone", "spine")),
            t=float(d.get("t", 0.5)),
            radius_cm=float(d.get("radius_cm", 0.0)),
            azimuth_deg=float(d.get("azimuth_deg", 0.0)),
            twist_deg=float(d.get("twist_deg", 0.0)),
            pitch_deg=float(d.get("pitch_deg", 0.0)),
            yaw_deg=float(d.get("yaw_deg", 0.0)),
            enabled=bool(d.get("enabled", True)),
        )

    def compute_pose(self, bone_obj: Bone) -> Tuple[np.ndarray, np.ndarray]:
        """Compute the world (pos, quat_xyzw) of this tracker on the bone."""
        # 1. Base position along the bone line
        t_clamped = float(np.clip(self.t, -0.3, 1.3))
        base_pos = bone_obj.start + t_clamped * (bone_obj.end - bone_obj.start)

        # 2. Radial displacement around the bone axis
        phi_rad = math.radians(self.azimuth_deg)
        r_m = float(self.radius_cm) / 100.0

        # Radial direction in the bone transverse plane (Z anterior, X lateral)
        radial_dir = math.cos(phi_rad) * bone_obj.axis_z + math.sin(phi_rad) * bone_obj.axis_x
        world_pos = base_pos + r_m * radial_dir

        # 3. Orientation: construct tracker frame
        # Standard tracker frame:
        # col 0 (tr_x): lateral right
        # col 1 (tr_y): up-chain (cranial / shin up)
        # col 2 (tr_z): forward (outward normal / towards toes)
        if bone_obj.name.endswith("_foot") or bone_obj.name.endswith("_foot_sole"):
            # Foot tracker:
            # col 2 (fwd): along foot towards toes
            # col 1 (up): out of instep (radial_dir / axis_z)
            # col 0 (lat): lateral right
            tr_z = bone_obj.axis_y  # along foot towards toes
            tr_y = _unit(radial_dir) if r_m > 1e-4 else bone_obj.axis_z
            tr_x = _unit(np.cross(tr_y, tr_z))
            tr_y = _unit(np.cross(tr_z, tr_x))
        else:
            norm_dir = _unit(radial_dir) if r_m > 1e-4 else bone_obj.axis_z
            tr_z = norm_dir
            tr_y = bone_obj.axis_y
            tr_x = _unit(np.cross(tr_y, tr_z))
            tr_y = _unit(np.cross(tr_z, tr_x))  # ensure exact orthogonality

        base_mat = np.column_stack((tr_x, tr_y, tr_z))
        base_rot = Rot.from_matrix(base_mat)

        # Apply user offsets (twist, pitch, yaw)
        if self.twist_deg or self.pitch_deg or self.yaw_deg:
            offset_rot = Rot.from_euler("zyx", [self.twist_deg, self.pitch_deg, self.yaw_deg],
                                        degrees=True)
            final_rot = base_rot * offset_rot
        else:
            final_rot = base_rot

        return world_pos, final_rot.as_quat()


@dataclass
class RigConfig:
    """Global configuration for the rig mounting system."""
    preset: str = "vrchat"  # "vrchat" | "slimevr" | "joints" | "custom"
    slots: Dict[str, MountSlot] = field(default_factory=dict)

    @classmethod
    def default(cls) -> "RigConfig":
        cfg = cls()
        cfg.apply_preset("vrchat")
        return cfg

    def to_dict(self) -> dict:
        return {
            "preset": self.preset,
            "slots": {k: s.to_dict() for k, s in self.slots.items()}
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RigConfig":
        cfg = cls()
        preset = str(data.get("preset", "vrchat"))
        cfg.apply_preset(preset)
        if "slots" in data and isinstance(data["slots"], dict):
            for k, v in data["slots"].items():
                if isinstance(v, dict):
                    cfg.slots[k] = MountSlot.from_dict(v)
                elif isinstance(v, MountSlot):
                    cfg.slots[k] = v
        cfg.preset = preset
        return cfg

    def apply_preset(self, preset_name: str) -> None:
        r_elb_on = bool(getattr(self.slots.get("r_elbow"), "enabled", False))
        l_elb_on = bool(getattr(self.slots.get("l_elbow"), "enabled", False))
        self.preset = preset_name
        if preset_name == "vrchat":
            # Optimized for VRChat Humanoid IK:
            # - Chest lowered to 42% of spine (lower ribcage / sternum) to match avatar spine length
            # - Feet lowered onto instep/shoelaces (t=0.45 of foot bone)
            # - Knees placed at knee joint, pushed forward by +6cm as pole targets
            # - Hip placed at pelvis/belt level
            self.slots = {
                "hip": MountSlot(bone="spine", t=0.08, radius_cm=7.0, azimuth_deg=0.0),
                "chest": MountSlot(bone="spine", t=0.42, radius_cm=6.0, azimuth_deg=0.0),
                "r_foot": MountSlot(bone="r_foot", t=0.45, radius_cm=4.0, azimuth_deg=0.0),
                "l_foot": MountSlot(bone="l_foot", t=0.45, radius_cm=4.0, azimuth_deg=0.0),
                "r_knee": MountSlot(bone="r_thigh", t=1.0, radius_cm=6.0, azimuth_deg=0.0),
                "l_knee": MountSlot(bone="l_thigh", t=1.0, radius_cm=6.0, azimuth_deg=0.0),
                "r_ankle": MountSlot(bone="r_shin", t=1.0, radius_cm=4.0, azimuth_deg=0.0),
                "l_ankle": MountSlot(bone="l_shin", t=1.0, radius_cm=4.0, azimuth_deg=0.0),
                "r_elbow": MountSlot(bone="r_upper_arm", t=1.0, radius_cm=3.0, azimuth_deg=180.0, enabled=r_elb_on),
                "l_elbow": MountSlot(bone="l_upper_arm", t=1.0, radius_cm=3.0, azimuth_deg=180.0, enabled=l_elb_on),
            }
        elif preset_name == "slimevr":
            # Optimized for SlimeVR physical strap locations:
            # - Chest at mid-torso (t=0.5)
            # - Hip at pelvis/waistband (t=0.0)
            # - Upper leg at mid-thigh (t=0.5)
            # - Lower leg at mid-shin (t=0.5)
            # - Foot on top of foot instep
            self.slots = {
                "hip": MountSlot(bone="spine", t=0.0, radius_cm=8.0, azimuth_deg=0.0),
                "chest": MountSlot(bone="spine", t=0.50, radius_cm=7.0, azimuth_deg=0.0),
                "r_foot": MountSlot(bone="r_foot", t=0.40, radius_cm=3.0, azimuth_deg=0.0),
                "l_foot": MountSlot(bone="l_foot", t=0.40, radius_cm=3.0, azimuth_deg=0.0),
                "r_knee": MountSlot(bone="r_thigh", t=0.50, radius_cm=7.0, azimuth_deg=0.0),
                "l_knee": MountSlot(bone="l_thigh", t=0.50, radius_cm=7.0, azimuth_deg=0.0),
                "r_ankle": MountSlot(bone="r_shin", t=0.50, radius_cm=5.0, azimuth_deg=0.0),
                "l_ankle": MountSlot(bone="l_shin", t=0.50, radius_cm=5.0, azimuth_deg=0.0),
                "r_elbow": MountSlot(bone="r_upper_arm", t=0.50, radius_cm=5.0, azimuth_deg=180.0, enabled=r_elb_on),
                "l_elbow": MountSlot(bone="l_upper_arm", t=0.50, radius_cm=5.0, azimuth_deg=180.0, enabled=l_elb_on),
            }
        elif preset_name == "joints":
            # Pure anatomical joints: zero radius, exact joint positions
            self.slots = {
                "hip": MountSlot(bone="spine", t=0.0, radius_cm=0.0, azimuth_deg=0.0),
                "chest": MountSlot(bone="spine", t=0.65, radius_cm=0.0, azimuth_deg=0.0),
                "r_foot": MountSlot(bone="r_foot", t=0.0, radius_cm=0.0, azimuth_deg=0.0),
                "l_foot": MountSlot(bone="l_foot", t=0.0, radius_cm=0.0, azimuth_deg=0.0),
                "r_knee": MountSlot(bone="r_thigh", t=1.0, radius_cm=0.0, azimuth_deg=0.0),
                "l_knee": MountSlot(bone="l_thigh", t=1.0, radius_cm=0.0, azimuth_deg=0.0),
                "r_ankle": MountSlot(bone="r_shin", t=1.0, radius_cm=0.0, azimuth_deg=0.0),
                "l_ankle": MountSlot(bone="l_shin", t=1.0, radius_cm=0.0, azimuth_deg=0.0),
                "r_elbow": MountSlot(bone="r_upper_arm", t=1.0, radius_cm=0.0, azimuth_deg=0.0, enabled=r_elb_on),
                "l_elbow": MountSlot(bone="l_upper_arm", t=1.0, radius_cm=0.0, azimuth_deg=0.0, enabled=l_elb_on),
            }


class TrackerMounter:
    """Evaluates a Skeleton3D through a RigConfig to generate final TrackerPoses."""

    @staticmethod
    def mount(skeleton: Skeleton3D, config: RigConfig) -> List[TrackerPose]:
        trackers = []
        # Standard tracker slot ordering (matches OSC and test contracts)
        order = ["hip", "chest", "r_foot", "r_ankle", "r_knee", "l_foot", "l_ankle", "l_knee", "r_elbow", "l_elbow"]
        ordered_keys = [k for k in order if k in config.slots]
        for k in config.slots:
            if k not in ordered_keys:
                ordered_keys.append(k)

        for name in ordered_keys:
            slot = config.slots[name]
            if not getattr(slot, "enabled", True):
                continue
            if name == "chest" and slot.bone == "spine" and "upper_spine" in skeleton.bones:
                bone_key = "upper_spine"
            elif name in ("r_foot", "l_foot") and slot.bone == name and f"{name}_sole" in skeleton.bones:
                bone_key = f"{name}_sole"
            else:
                bone_key = slot.bone
            bone = skeleton.bones.get(bone_key)
            if bone is None:
                # Fallback to direct joint position if available
                joint_pt = skeleton.joints.get(name) or skeleton.joints.get(slot.bone)
                if joint_pt is not None:
                    trackers.append(TrackerPose(name=name, position=joint_pt.copy(),
                                                quat_xyzw=np.array([0.0, 0.0, 0.0, 1.0])))
                continue
            pos, quat = slot.compute_pose(bone)
            trackers.append(TrackerPose(name=name, position=pos, quat_xyzw=quat))
        return trackers


def build_skeleton_from_world(world: np.ndarray, knee_blend_m: float = 0.10) -> Skeleton3D:
    """Build a complete Skeleton3D with orthonormal Bone frames from 133 world points.

    world: (133, 3) in floor-anchored space (+X right, +Y up, +Z into scene/forward).
    """
    pts = {
        "l_shoulder": world[5], "r_shoulder": world[6],
        "l_elbow": world[7], "r_elbow": world[8],
        "l_wrist": world[9], "r_wrist": world[10],
        "l_hip": world[11], "r_hip": world[12],
        "l_knee": world[13], "r_knee": world[14],
        "l_ankle": world[15], "r_ankle": world[16],
        "r_toe": world[17], "r_heel": world[19],
        "l_toe": world[20], "l_heel": world[22],
    }

    # Pelvis and neck midpoints
    pelvis = (pts["l_hip"] + pts["r_hip"]) / 2.0
    neck = (pts["l_shoulder"] + pts["r_shoulder"]) / 2.0
    pts["pelvis"] = pelvis
    pts["neck"] = neck

    # Reference lateral and forward vectors
    # Reference lateral and forward vectors
    torso_up = _unit(neck - pelvis)
    # Anatomical left (from right hip to left hip)
    to_left = pts["l_hip"] - pts["r_hip"]
    if np.linalg.norm(to_left) < 1e-4:
        to_left = pts["l_shoulder"] - pts["r_shoulder"]
    if np.linalg.norm(to_left) < 1e-4:
        to_left = np.array([1.0, 0.0, 0.0])
    to_left = _unit(to_left)

    # Anterior (body forward): cross(torso_up, to_left)
    # In camera frame (+X right, +Y up, +Z into scene):
    # When facing camera: l_hip is on image-right (+X), to_left is [+1, 0, 0].
    # cross([0,1,0], [1,0,0]) = [0, 0, -1] (towards camera = anterior).
    # When facing away: l_hip is on image-left (-X), to_left is [-1, 0, 0].
    # cross([0,1,0], [-1,0,0]) = [0, 0, 1] (away from camera = anterior).
    body_fwd = _unit(np.cross(torso_up, to_left))
    lateral_right = -to_left

    # Synthesize toes if model doesn't provide them or triangulation threw an outlier
    for side in ("r", "l"):
        ankle = pts[f"{side}_ankle"]
        toe = pts[f"{side}_toe"]
        heel = pts[f"{side}_heel"]
        toe_d = float(np.linalg.norm(toe - ankle))
        heel_d = float(np.linalg.norm(heel - ankle))
        if np.linalg.norm(toe) < 0.05 or toe_d < 0.05 or toe_d > 0.35:
            # Synthetic toe: 18cm forward (anterior) from ankle, slightly down
            pts[f"{side}_toe"] = ankle + body_fwd * 0.18 + np.array([0.0, -0.06, 0.0])
        if np.linalg.norm(heel) < 0.05 or heel_d < 0.03 or heel_d > 0.22:
            # Synthetic heel: 6cm backward (posterior) from ankle, at sole height (-6cm)
            pts[f"{side}_heel"] = ankle - body_fwd * 0.06 + np.array([0.0, -0.06, 0.0])

    bones: Dict[str, Bone] = {}

    # 1. Spine: Pelvis -> Neck (horizontal=False, keep_direction=True prevents 90/180 deg flips when lying down / on all fours)
    bones["spine"] = Bone.from_endpoints("spine", pelvis, neck, preferred_forward=body_fwd,
                                         lateral_hint=lateral_right, horizontal=False, keep_direction=True)

    # Upper spine (for chest tracker): derive forward/yaw from shoulders so upper-torso
    # turns match the HMD instead of staying locked to occluded/flat hips.
    to_left_sh = pts["l_shoulder"] - pts["r_shoulder"]
    if np.linalg.norm(to_left_sh) > 1e-4:
        to_left_sh = _unit(to_left_sh)
        chest_fwd = _unit(np.cross(torso_up, to_left_sh))
        bones["upper_spine"] = Bone.from_endpoints(
            "upper_spine", pelvis, neck, preferred_forward=chest_fwd,
            lateral_hint=-to_left_sh, horizontal=False, keep_direction=True)

    # 2. Legs
    for side in ("r", "l"):
        hip_pt = pts[f"{side}_hip"]
        knee_pt = pts[f"{side}_knee"]
        ankle_pt = pts[f"{side}_ankle"]
        toe_pt = pts[f"{side}_toe"]

        # Knee forward direction from leg bend plane with smooth blend near straight leg
        # so small tracking noise around 2-3 cm never snaps knee_fwd sideways.
        v_leg = _unit(hip_pt - ankle_pt)
        bend_vec = knee_pt - (ankle_pt + (v_leg @ (knee_pt - ankle_pt)) * v_leg)
        bend_dist = float(np.linalg.norm(bend_vec))
        if bend_dist > 1e-4:
            raw_knee_fwd = _unit(bend_vec)
            if raw_knee_fwd @ body_fwd < 0:
                raw_knee_fwd = -raw_knee_fwd
            w_bend = min(1.0, bend_dist / knee_blend_m) if knee_blend_m > 1e-4 else 1.0
            knee_fwd = _unit(w_bend * raw_knee_fwd + (1.0 - w_bend) * body_fwd)
        else:
            knee_fwd = body_fwd

        # Thigh: Hip -> Knee (cranial up is always knee -> hip = -delta)
        # Do not pass lateral_hint=lateral_right: when sitting with crossed legs or
        # wide stance, x @ lateral_right can flip sign and invert knee_fwd 180 deg.
        bones[f"{side}_thigh"] = Bone.from_endpoints(
            f"{side}_thigh", hip_pt, knee_pt, preferred_forward=knee_fwd,
            lateral_hint=None, horizontal=False, reverse_direction=True)

        # Shin: Knee -> Ankle (cranial up is always ankle -> knee = -delta)
        bones[f"{side}_shin"] = Bone.from_endpoints(
            f"{side}_shin", knee_pt, ankle_pt, preferred_forward=knee_fwd,
            lateral_hint=None, horizontal=False, reverse_direction=True)

        # Foot: Ankle -> Toe (always horizontal anatomical basis)
        # Use world-up + shin axis_y as instep-up reference instead of cross(fwd, pelvis_right),
        # which has a singularity and flips 180 deg whenever the foot points sideways (e.g. crossed legs).
        shin_up = bones[f"{side}_shin"].axis_y
        foot_up_ref = _unit(np.array([0.0, 1.0, 0.0]) + 0.35 * shin_up)
        bones[f"{side}_foot"] = Bone.from_endpoints(
            f"{side}_foot", ankle_pt, toe_pt, preferred_forward=foot_up_ref,
            lateral_hint=None, horizontal=True)
        # Sole-aligned orientation bone (heel -> toe) for foot tracker rotation so
        # a flat foot on the floor reads ~0 deg pitch instead of ~22 deg downward.
        heel_pt = pts[f"{side}_heel"]
        if float(np.linalg.norm(toe_pt - heel_pt)) > 0.08:
            sole_bone = Bone.from_endpoints(
                f"{side}_foot_sole", heel_pt, toe_pt, preferred_forward=foot_up_ref,
                lateral_hint=None, horizontal=True)
            # Keep ankle->toe start/end so t=0.45 still places the tracker on the instep
            bones[f"{side}_foot_sole"] = Bone(
                name=f"{side}_foot_sole",
                start=ankle_pt,
                end=toe_pt,
                axis_x=sole_bone.axis_x,
                axis_y=sole_bone.axis_y,
                axis_z=sole_bone.axis_z,
                length=bones[f"{side}_foot"].length,
            )

    # 3. Arms
    arm_blend_m = max(knee_blend_m, 0.06)
    for side in ("r", "l"):
        sh_pt = pts[f"{side}_shoulder"]
        elb_pt = pts[f"{side}_elbow"]
        wri_pt = pts[f"{side}_wrist"]
        # Elbow bend plane: olecranon (back of elbow) points along bend_vec away from sh->wri,
        # so anterior/inner-bend direction is -bend_vec (matching azimuth_deg=180 for elbow tracker).
        elbow_fwd = body_fwd
        if np.linalg.norm(sh_pt - wri_pt) > 0.05:
            v_arm = _unit(sh_pt - wri_pt)
            bend_vec = elb_pt - (wri_pt + (v_arm @ (elb_pt - wri_pt)) * v_arm)
            bend_dist = float(np.linalg.norm(bend_vec))
            if bend_dist > 1e-4:
                raw_elbow_fwd = _unit(-bend_vec)
                w_bend = min(1.0, bend_dist / arm_blend_m)
                blended = w_bend * raw_elbow_fwd + (1.0 - w_bend) * body_fwd
                if float(np.linalg.norm(blended)) > 1e-4:
                    elbow_fwd = _unit(blended)
                else:
                    elbow_fwd = raw_elbow_fwd
        if np.linalg.norm(elb_pt - sh_pt) > 0.05:
            # Do not pass lateral_hint=lateral_right for arms: arms move sideways/overhead
            # where x @ lateral_right changes sign and would flip axis_z 180 deg.
            bones[f"{side}_upper_arm"] = Bone.from_endpoints(
                f"{side}_upper_arm", sh_pt, elb_pt, preferred_forward=elbow_fwd,
                lateral_hint=None, horizontal=False, reverse_direction=True)
        if np.linalg.norm(wri_pt - elb_pt) > 0.05:
            bones[f"{side}_forearm"] = Bone.from_endpoints(
                f"{side}_forearm", elb_pt, wri_pt, preferred_forward=elbow_fwd,
                lateral_hint=None, horizontal=False, reverse_direction=True)

    return Skeleton3D(joints=pts, bones=bones)
