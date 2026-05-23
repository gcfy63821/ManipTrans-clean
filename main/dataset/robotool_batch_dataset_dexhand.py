"""
Dataset loader for batch-processed RoboTool data (ported from sharpa_tac_rl).

Data index format: "rt/{task}/{exp}" e.g. "rt/blue_cup/blue_cup_1"
Supports glob patterns: "rt/blue_cup/*" expands to all experiments under blue_cup/
Legacy format "rt_{exp}" (e.g. "rt_blue_cup_1") is also accepted.
Augmented variants: "rt/{task}/{exp}@{aug_tag}" (looked up in retargeting dir).

Default paths:
    data_dir         (read):  ManipTrans/data/robotool_batch
    retargeting_dir  (write): ManipTrans/data/retargeting/robotool_batch

Layout expected under data_dir:
  data/robotool_batch/
    models/{object_id}/cleaned_mesh_10000.obj   # centralized object meshes
    {task}/{exp}/mano_joints.pkl                # demo per (task, exp)
    {task}/{exp}/meta.json                      #   (or *_corrected.pkl /
                                                #    *_optimized.pkl variants)
"""

import glob
import json
import os
import pickle
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import trimesh
from pytorch3d.structures import Meshes
from termcolor import cprint

from main.dataset.transform import (
    aa_to_rotmat,
    quat_to_rotmat,
    rotmat_to_aa,
)

from .base import ManipData
from .decorators import register_manipdata
from .robotool_dataset_dexhand import generate_urdf_from_obj


# Defaults: read processed demos + models from ManipTrans/data, write retargeting
# outputs alongside under data/retargeting.
DEFAULT_SHARPA_BATCH_DIR = "/home/ruoqu/crq_ws/dexx/ManipTrans/data/robotool_batch"
DEFAULT_MANIPTRANS_RETARGET_DIR = (
    "/home/ruoqu/crq_ws/dexx/ManipTrans/data/retargeting/robotool_batch"
)


def _parse_rt_index(index: str):
    """Parse robotool_batch index -> (task, exp).

    Formats:
        "rt/blue_cup/blue_cup_1"  -> ("blue_cup", "blue_cup_1")
        "rt_blue_cup_1"           -> ("blue_cup", "blue_cup_1")  [legacy]
    """
    if index.startswith("rt/"):
        parts = index[3:].split("/", 1)
        if len(parts) == 2:
            return parts[0], parts[1]
        raise ValueError(
            f"Invalid rt index '{index}'. Expected 'rt/{{task}}/{{exp}}', "
            f"e.g. 'rt/blue_cup/blue_cup_1'"
        )
    elif index.startswith("rt_"):
        name = index[3:]
        parts = name.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return parts[0], name
        return name, name
    else:
        raise ValueError(f"Invalid rt index '{index}'. Must start with 'rt/' or 'rt_'")


def expand_rt_indices(
    indices: list,
    data_dir: str = DEFAULT_SHARPA_BATCH_DIR,
    dataset=None,
) -> list:
    """Expand rt-style indices, optionally fanning out to all aug entries.

    If `dataset` is provided, also expands base keys to all known augmented
    keys via dataset.expand_with_all_aug.
    """
    expanded = []
    for idx in indices:
        if not (idx.startswith("rt/") or idx.startswith("rt_")):
            expanded.append(idx)
            continue
        if "*" not in idx:
            if idx.startswith("rt_"):
                task, exp = _parse_rt_index(idx)
                expanded.append(f"rt/{task}/{exp}")
            elif idx.startswith("rt/") and idx.count("/") == 1:
                task = idx[3:]
                task_dir = os.path.join(data_dir, task)
                if os.path.isdir(task_dir):
                    for exp in sorted(os.listdir(task_dir)):
                        exp_dir = os.path.join(task_dir, exp)
                        if os.path.isdir(exp_dir) and os.path.exists(
                            os.path.join(exp_dir, "mano_joints.pkl")
                        ):
                            expanded.append(f"rt/{task}/{exp}")
                else:
                    cprint(f"[WARN] Task dir not found: {task_dir}", "yellow")
            else:
                expanded.append(idx)
            continue

        if idx.startswith("rt/"):
            task = idx[3:].split("/")[0]
        else:
            task = idx[3:].rsplit("_", 1)[0]

        task_dir = os.path.join(data_dir, task)
        if os.path.isdir(task_dir):
            for exp in sorted(os.listdir(task_dir)):
                exp_dir = os.path.join(task_dir, exp)
                if os.path.isdir(exp_dir) and os.path.exists(
                    os.path.join(exp_dir, "mano_joints.pkl")
                ):
                    expanded.append(f"rt/{task}/{exp}")
        else:
            cprint(f"[WARN] Task dir not found: {task_dir}", "yellow")

    if dataset is not None:
        expanded = dataset.expand_with_all_aug(expanded)
    return expanded


@register_manipdata("robotool_batch_rh")
class RobotoolBatchDatasetRH(ManipData):
    """Right-hand dataset loader for batch-processed RoboTool data."""

    def __init__(
        self,
        *,
        data_dir: str = DEFAULT_SHARPA_BATCH_DIR,
        retargeting_dir: str = DEFAULT_MANIPTRANS_RETARGET_DIR,
        split: str = "all",
        skip: int = 1,
        device="cuda:0",
        mujoco2gym_transf=None,
        max_seq_len=int(1e10),
        dexhand=None,
        source_fps: float = 30.0,
        verbose=True,
        use_bimanual_retarget: bool = False,
        prefer_usd: bool = False,
        **kwargs,
    ):
        super().__init__(
            data_dir=data_dir,
            split=split,
            skip=skip,
            device=device,
            mujoco2gym_transf=mujoco2gym_transf,
            max_seq_len=max_seq_len,
            dexhand=dexhand,
            verbose=verbose,
            **kwargs,
        )
        self.hand_side = "right"
        self.source_fps = source_fps
        self.retargeting_dir = retargeting_dir
        self.use_bimanual_retarget = use_bimanual_retarget
        self.prefer_usd = prefer_usd
        self._cache = {}

        # Discover sequences under data_dir
        self.data_pathes = []
        self._seq_map = {}  # "rt/{task}/{exp}" -> (task, exp, dir_path)

        if not os.path.isdir(data_dir):
            raise FileNotFoundError(
                f"RobotoolBatch data_dir not found: {data_dir}. "
                f"Override via `data_dir=...` if data lives elsewhere."
            )

        for task in sorted(os.listdir(data_dir)):
            task_dir = os.path.join(data_dir, task)
            if not os.path.isdir(task_dir) or task in ("models", "TODO.md", "batch_process.py"):
                continue
            for exp in sorted(os.listdir(task_dir)):
                exp_dir = os.path.join(task_dir, exp)
                mano_path = os.path.join(exp_dir, "mano_joints.pkl")
                if os.path.isdir(exp_dir) and os.path.exists(mano_path):
                    key = f"rt/{task}/{exp}"
                    self.data_pathes.append(mano_path)
                    self._seq_map[key] = (task, exp, exp_dir)

        # Augmented retarget entries: "rt/{task}/{exp}@{aug_tag}"
        self._aug_map = {}
        self._base_to_aug_map = {}
        if self.dexhand is not None:
            retarget_base = os.path.join(
                self.retargeting_dir,
                f"mano2{str(self.dexhand)}",
            )
            if os.path.isdir(retarget_base):
                for task in sorted(os.listdir(retarget_base)):
                    task_retarget_dir = os.path.join(retarget_base, task)
                    if not os.path.isdir(task_retarget_dir):
                        continue
                    for pkl_file in sorted(glob.glob(os.path.join(task_retarget_dir, "*.pkl"))):
                        if pkl_file.endswith("_hand.pkl"):
                            continue
                        basename = os.path.basename(pkl_file)
                        name_no_ext = basename[:-4]
                        if "@" not in name_no_ext:
                            continue
                        at_idx = name_no_ext.index("@")
                        exp = name_no_ext[:at_idx]
                        aug_tag = name_no_ext[at_idx + 1:]

                        base_key = f"rt/{task}/{exp}"
                        if base_key not in self._seq_map:
                            continue

                        _, _, exp_dir = self._seq_map[base_key]
                        aug_key = f"rt/{task}/{exp}@{aug_tag}"
                        self._aug_map[aug_key] = (task, exp, exp_dir, pkl_file)
                        self._base_to_aug_map.setdefault(base_key, []).append(aug_key)

                        if aug_key not in self.data_pathes:
                            self.data_pathes.append(aug_key)

        if self.verbose:
            cprint(
                f"[INFO] RobotoolBatch: {len(self._seq_map)} sequences, "
                f"{len(self._aug_map)} augmented entries from {data_dir}",
                "green",
            )
            cprint(f"[INFO] Retargeting dir: {self.retargeting_dir}", "green")

    def __len__(self):
        return len(self.data_pathes)

    def expand_with_all_aug(self, indices):
        expanded = []
        for idx in indices:
            if isinstance(idx, str) and idx.startswith("rt_"):
                task, exp = _parse_rt_index(idx)
                idx = f"rt/{task}/{exp}"

            if isinstance(idx, str) and idx in self._aug_map:
                expanded.append(idx)
                continue

            if isinstance(idx, str) and idx in self._base_to_aug_map:
                expanded.extend(sorted(self._base_to_aug_map[idx]))
                continue

            expanded.append(idx)
        return expanded

    @lru_cache(maxsize=None)
    def __getitem__(self, index):
        """Load data by index string like 'rt/blue_cup/blue_cup_1'."""
        assert self.mujoco2gym_transf is not None, "mujoco2gym_transf must be provided"
        aug_pkl_path = None
        if isinstance(index, str) and "@" in index and index in self._aug_map:
            task, exp, seq_dir, aug_pkl_path = self._aug_map[index]
        elif isinstance(index, str) and (index.startswith("rt/") or index.startswith("rt_")):
            if index.startswith("rt_"):
                task, exp = _parse_rt_index(index)
                index = f"rt/{task}/{exp}"
            if index not in self._seq_map:
                raise KeyError(
                    f"Sequence '{index}' not found. Available: {list(self._seq_map.keys())[:10]}..."
                )
            task, exp, seq_dir = self._seq_map[index]
        elif isinstance(index, int):
            seq_dir = os.path.dirname(self.data_pathes[index])
            exp = os.path.basename(seq_dir)
            task = os.path.basename(os.path.dirname(seq_dir))
            index = f"rt/{task}/{exp}"
        else:
            raise ValueError(f"Invalid index type: {type(index)}, value: {index}")

        # Prefer corrected > optimized > original
        mano_path = os.path.join(seq_dir, "mano_joints.pkl")
        for candidate in ("mano_joints_corrected.pkl", "mano_joints_optimized.pkl"):
            candidate_path = os.path.join(seq_dir, candidate)
            if os.path.exists(candidate_path):
                mano_path = candidate_path
                if self.verbose:
                    cprint(f"[INFO] Using {candidate}: {mano_path}", "cyan")
                break
        with open(mano_path, "rb") as f:
            mano_data = pickle.load(f)

        meta_path = os.path.join(seq_dir, "meta.json")
        with open(meta_path, "r") as f:
            meta = json.load(f)

        hand_data = mano_data[self.hand_side]
        original_data = mano_data["original_data"]

        num_frames = len(hand_data["wrist"])

        tool_object_pose = original_data.get("tool_object_pose")
        if tool_object_pose is None:
            raise KeyError(f"tool_object_pose not found in {mano_path}")
        if not isinstance(tool_object_pose, np.ndarray):
            tool_object_pose = np.array(tool_object_pose)

        max_valid_frame = min(num_frames, tool_object_pose.shape[0]) - 1
        frame_indices = list(range(0, max_valid_frame + 1))[:: self.skip]
        if len(frame_indices) == 0:
            raise ValueError(f"No valid frames for {index}")

        joint_keys = [
            "index_proximal", "index_intermediate", "index_distal", "index_tip",
            "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip",
            "pinky_proximal", "pinky_intermediate", "pinky_distal", "pinky_tip",
            "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip",
            "thumb_proximal", "thumb_intermediate", "thumb_distal", "thumb_tip",
        ]

        mano_joints = {}
        for key in joint_keys:
            if key in hand_data:
                mano_joints[key] = torch.tensor(
                    np.array(hand_data[key])[frame_indices],
                    device=self.device,
                    dtype=torch.float32,
                )
            else:
                mano_joints[key] = torch.zeros(
                    (len(frame_indices), 3), device=self.device, dtype=torch.float32,
                )

        wrist_translation = torch.tensor(
            np.array(hand_data["wrist_translation"])[frame_indices],
            device=self.device,
            dtype=torch.float32,
        )

        wrist_orientation_quat = np.array(hand_data["wrist_orientation"])[frame_indices]
        wrist_orientation_quat_wxyz = np.zeros_like(wrist_orientation_quat)
        wrist_orientation_quat_wxyz[:, 0] = wrist_orientation_quat[:, 3]
        wrist_orientation_quat_wxyz[:, 1:] = wrist_orientation_quat[:, :3]

        wrist_rot = quat_to_rotmat(
            torch.tensor(wrist_orientation_quat_wxyz, device=self.device, dtype=torch.float32)
        )

        wrist_pos = wrist_translation.clone()
        if "middle_proximal" in mano_joints:
            middle_pos = mano_joints["middle_proximal"]
            wrist_pos = wrist_pos - (middle_pos - wrist_pos) * 0.25

        if self.dexhand is not None:
            wrist_pos += torch.tensor(self.dexhand.relative_translation, device=self.device)
            mano_rot_offset = self.dexhand.relative_rotation
            wrist_rot = wrist_rot @ torch.tensor(
                np.repeat(mano_rot_offset[None], len(frame_indices), axis=0),
                device=self.device,
                dtype=torch.float32,
            )

        # Object trajectory
        if (
            tool_object_pose.ndim == 3
            and tool_object_pose.shape[1] == 4
            and tool_object_pose.shape[2] == 4
        ):
            obj_trajectory = torch.tensor(
                tool_object_pose[frame_indices],
                device=self.device,
                dtype=torch.float32,
            )
        elif tool_object_pose.ndim == 2 and tool_object_pose.shape[1] == 7:
            tool_pos = tool_object_pose[frame_indices, 4:7]
            tool_quat = tool_object_pose[frame_indices, :4]
            quat_norm = np.linalg.norm(tool_quat, axis=1, keepdims=True)
            tool_quat = tool_quat / (quat_norm + 1e-8)

            tool_quat_wxyz = np.zeros_like(tool_quat)
            tool_quat_wxyz[:, 0] = tool_quat[:, 3]
            tool_quat_wxyz[:, 1:] = tool_quat[:, :3]

            tool_rot = quat_to_rotmat(
                torch.tensor(tool_quat_wxyz, device=self.device, dtype=torch.float32)
            )
            obj_trajectory = torch.zeros(
                (len(frame_indices), 4, 4), device=self.device, dtype=torch.float32,
            )
            obj_trajectory[:, :3, :3] = tool_rot
            obj_trajectory[:, :3, 3] = torch.tensor(
                tool_pos, device=self.device, dtype=torch.float32,
            )
            obj_trajectory[:, 3, 3] = 1.0
        else:
            raise ValueError(f"Unexpected tool_object_pose shape: {tool_object_pose.shape}")

        # Coord rotation: camera frame -> z-up frame.
        offset_z = obj_trajectory[0, 2, 3].item()
        z_bottom_offset = original_data.get("z_bottom_offset", 0.0)
        offset_z += z_bottom_offset
        trans = torch.tensor([0.0, offset_z, 0.0], device=self.device, dtype=torch.float32)
        rot_x_pos90 = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
            device=self.device, dtype=torch.float32,
        )
        rot_z_90 = torch.tensor(
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            device=self.device, dtype=torch.float32,
        )
        rot = rot_x_pos90 @ rot_z_90

        obj_trajectory[:, :3, :3] = rot @ obj_trajectory[:, :3, :3]
        obj_trajectory[:, :3, 3] = (rot @ obj_trajectory[:, :3, 3].T).T + trans
        wrist_pos = (rot @ wrist_pos.T).T + trans
        wrist_rot = rot @ wrist_rot
        if self.hand_side == "left":
            fix = torch.tensor(
                [[0.0,  0.0, 1.0],
                 [0.0, -1.0, 0.0],
                 [1.0,  0.0, 0.0]],
                device=self.device, dtype=torch.float32,
            )
            wrist_rot = wrist_rot @ fix.unsqueeze(0)
        for k in mano_joints.keys():
            mano_joints[k] = (rot @ mano_joints[k].T).T + trans

        # Object mesh from centralized models dir (data_dir/models/{object_id})
        object_id = meta["object_ids"][0] if meta.get("object_ids") else None
        models_dir = os.path.join(self.data_dir, "models")
        obj_mesh_path = (
            os.path.join(models_dir, object_id, "cleaned_mesh_10000.obj") if object_id else None
        )

        if obj_mesh_path and os.path.exists(obj_mesh_path):
            obj_mesh = trimesh.load(obj_mesh_path, process=False)
            mesh = Meshes(
                verts=torch.from_numpy(obj_mesh.vertices[None, ...].astype(np.float32)),
                faces=torch.from_numpy(obj_mesh.faces[None, ...].astype(np.float32)),
            )
            rs_verts_obj = self.random_sampling_pc(mesh)
        else:
            cprint(f"[WARN] Object mesh not found: {obj_mesh_path}", "yellow")
            rs_verts_obj = torch.zeros((1000, 3), device=self.device, dtype=torch.float32)

        # Asset path. If `prefer_usd`, use hand-authored tool.usd when present
        # (requires Omniverse USD plugin in the consumer). Otherwise use the
        # .urdf wrapper around the .obj, generating it on the fly if missing.
        if obj_mesh_path:
            usd_candidate = os.path.join(os.path.dirname(obj_mesh_path), "tool.usd")
            urdf_candidate = obj_mesh_path.replace(".obj", ".urdf")
            if self.prefer_usd and os.path.exists(usd_candidate):
                obj_urdf_path = usd_candidate
            else:
                if not os.path.exists(urdf_candidate):
                    urdf_candidate = generate_urdf_from_obj(obj_mesh_path, urdf_candidate)
                obj_urdf_path = urdf_candidate
        else:
            obj_urdf_path = ""

        data = {
            "data_path": mano_path,
            "obj_id": object_id or "-1",
            "obj_mesh_path": obj_mesh_path or "",
            "obj_verts": rs_verts_obj,
            "obj_trajectory": obj_trajectory,
            "obj_urdf_path": obj_urdf_path,
            "scene_objs": [],
            "wrist_pos": wrist_pos,
            "wrist_rot": wrist_rot,
            "mano_joints": mano_joints,
        }

        self._process_data_with_fps(data, 0, rs_verts_obj)
        self._load_retargeted(data, index, frame_indices, aug_pkl_path=aug_pkl_path)
        return data

    def _process_data_with_fps(self, data, idx, rs_verts_obj):
        """Compute velocities, distances; apply mujoco2gym_transf at source_fps."""
        data["obj_trajectory"] = self.mujoco2gym_transf @ data["obj_trajectory"]
        data["wrist_pos"] = (
            self.mujoco2gym_transf[:3, :3] @ data["wrist_pos"].T
        ).T + self.mujoco2gym_transf[:3, 3]
        data["wrist_rot"] = rotmat_to_aa(self.mujoco2gym_transf[:3, :3] @ data["wrist_rot"])
        for k in data["mano_joints"].keys():
            data["mano_joints"][k] = (
                self.mujoco2gym_transf[:3, :3] @ data["mano_joints"][k].T
            ).T + self.mujoco2gym_transf[:3, 3]

        obj_verts_transf = (
            data["obj_trajectory"][:, :3, :3] @ rs_verts_obj.T[None]
        ).transpose(-1, -2) + data["obj_trajectory"][:, :3, 3][:, None]

        tip_list = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]
        tips = torch.cat([data["mano_joints"][t_k][:, None] for t_k in tip_list], dim=1)
        tips_near, _, _, _ = self.ch_dist(tips, obj_verts_transf)
        data["tips_distance"] = torch.sqrt(tips_near)

        time_delta = 1 / (self.source_fps / self.skip)

        data["obj_velocity"] = self.compute_velocity(
            data["obj_trajectory"][:, None, :3, 3], time_delta, guassian_filter=True
        ).squeeze(1)
        data["obj_angular_velocity"] = self.compute_angular_velocity(
            data["obj_trajectory"][:, None, :3, :3], time_delta, guassian_filter=True
        ).squeeze(1)
        data["wrist_velocity"] = self.compute_velocity(
            data["wrist_pos"][:, None], time_delta, guassian_filter=True
        ).squeeze(1)
        data["wrist_angular_velocity"] = self.compute_angular_velocity(
            aa_to_rotmat(data["wrist_rot"][:, None]), time_delta, guassian_filter=True
        ).squeeze(1)
        data["mano_joints_velocity"] = {}
        for k in data["mano_joints"].keys():
            data["mano_joints_velocity"][k] = self.compute_velocity(
                data["mano_joints"][k], time_delta, guassian_filter=True
            )

        if len(data["obj_trajectory"]) > self.max_seq_len:
            for key in [
                "obj_trajectory", "obj_velocity", "obj_angular_velocity",
                "wrist_pos", "wrist_rot", "wrist_velocity", "wrist_angular_velocity",
                "tips_distance",
            ]:
                data[key] = data[key][: self.max_seq_len]
            for k in data["mano_joints"].keys():
                data["mano_joints"][k] = data["mano_joints"][k][: self.max_seq_len]
            for k in data["mano_joints_velocity"].keys():
                data["mano_joints_velocity"][k] = data["mano_joints_velocity"][k][: self.max_seq_len]

    def _load_retargeted(self, data, index, frame_indices, aug_pkl_path=None):
        if self.dexhand is None:
            return

        base_index = index.split("@")[0] if "@" in index else index
        task, exp = _parse_rt_index(base_index)

        if self.use_bimanual_retarget:
            dexhand_base = str(self.dexhand).replace("_rh", "").replace("_lh", "")
            retargeted_dir = os.path.join(
                self.retargeting_dir, f"mano2{dexhand_base}_bm", task,
            )
        else:
            retargeted_dir = os.path.join(
                self.retargeting_dir, f"mano2{str(self.dexhand)}", task,
            )

        if aug_pkl_path and os.path.exists(aug_pkl_path):
            retargeted_path = aug_pkl_path
            hand_retargeted_path = aug_pkl_path.replace(".pkl", "_hand.pkl")
        else:
            retargeted_path = os.path.join(retargeted_dir, f"{exp}@0.pkl")
            if not os.path.exists(retargeted_path):
                candidates = sorted(glob.glob(os.path.join(retargeted_dir, f"{exp}@0*.pkl")))
                candidates = [c for c in candidates if not c.endswith("_hand.pkl")]
                retargeted_path = candidates[0] if candidates else retargeted_path
            hand_retargeted_path = retargeted_path.replace(".pkl", "_hand.pkl")

        if self.verbose:
            cprint(
                f"[RT LOAD][{self.hand_side}] index={index} -> {retargeted_path} "
                f"(exists={os.path.exists(retargeted_path)})",
                "cyan",
            )

        if os.path.exists(retargeted_path):
            opt_params = pickle.load(open(retargeted_path, "rb"))
            if (
                self.use_bimanual_retarget
                and isinstance(opt_params, dict)
                and "meta" in opt_params
                and ("right" in opt_params or "left" in opt_params)
            ):
                side_key = "right" if self.hand_side == "right" else "left"
                side_params = opt_params.get(side_key, None)
                if side_params is None:
                    raise KeyError(
                        f"Bimanual retarget pkl missing side '{side_key}': {retargeted_path}"
                    )
                if (not side_params.get("reachable", True)) and (
                    "opt_arm_joint_pos" not in side_params
                ):
                    raise KeyError(
                        f"Bimanual retarget side '{side_key}' unreachable and no "
                        f"opt_arm_joint_pos: {retargeted_path}"
                    )
                opt_params = side_params

            data.update({
                "opt_wrist_pos": torch.tensor(opt_params["opt_wrist_pos"], device=self.device),
                "opt_wrist_rot": torch.tensor(opt_params["opt_wrist_rot"], device=self.device),
                "opt_dof_pos": torch.tensor(opt_params["opt_dof_pos"], device=self.device),
            })
            if "opt_arm_joint_pos" in opt_params:
                data["opt_arm_joint_pos"] = torch.tensor(
                    opt_params["opt_arm_joint_pos"], device=self.device
                )
            if "xy_offset" in opt_params:
                data["xy_offset"] = torch.tensor(opt_params["xy_offset"], device=self.device)
            if "z_offset" in opt_params:
                data["z_offset"] = torch.tensor(opt_params["z_offset"], device=self.device)
            if "obj_scale" in opt_params:
                data["obj_scale"] = float(opt_params["obj_scale"])
            if "aug_yaw_deg" in opt_params:
                data["aug_yaw_deg"] = torch.tensor(opt_params["aug_yaw_deg"], device=self.device)
        else:
            if self.verbose:
                cprint(f"[WARN] Retargeted data not found: {retargeted_path}", "yellow")
            T = data["wrist_pos"].shape[0]
            data.update({
                "opt_wrist_pos": data["wrist_pos"],
                "opt_wrist_rot": data["wrist_rot"],
                "opt_dof_pos": torch.zeros(
                    [T, self.dexhand.n_dofs], device=self.device,
                ),
                "opt_arm_joint_pos": torch.zeros([T, 7], device=self.device),
                "xy_offset": torch.zeros(2, device=self.device),
                "z_offset": torch.tensor(0.0, device=self.device),
            })

            # Optional: hand-only retarget side-car (gym DOF order -> sim DOF order)
            if os.path.exists(hand_retargeted_path):
                hand_params = pickle.load(open(hand_retargeted_path, "rb"))
                gym_dofs = [
                    'right_index_MCP_FE', 'right_index_MCP_AA', 'right_index_PIP', 'right_index_DIP',
                    'right_middle_MCP_FE', 'right_middle_MCP_AA', 'right_middle_PIP', 'right_middle_DIP',
                    'right_pinky_CMC', 'right_pinky_MCP_FE', 'right_pinky_MCP_AA', 'right_pinky_PIP', 'right_pinky_DIP',
                    'right_ring_MCP_FE', 'right_ring_MCP_AA', 'right_ring_PIP', 'right_ring_DIP',
                    'right_thumb_CMC_FE', 'right_thumb_CMC_AA', 'right_thumb_MCP_FE', 'right_thumb_MCP_AA', 'right_thumb_IP',
                ]
                sim_dofs = [
                    'right_index_MCP_FE', 'right_middle_MCP_FE', 'right_pinky_CMC', 'right_ring_MCP_FE', 'right_thumb_CMC_FE',
                    'right_index_MCP_AA', 'right_middle_MCP_AA', 'right_pinky_MCP_FE', 'right_ring_MCP_AA', 'right_thumb_CMC_AA',
                    'right_index_PIP', 'right_middle_PIP', 'right_pinky_MCP_AA', 'right_ring_PIP', 'right_thumb_MCP_FE',
                    'right_index_DIP', 'right_middle_DIP', 'right_pinky_PIP', 'right_ring_DIP', 'right_thumb_MCP_AA',
                    'right_pinky_DIP', 'right_thumb_IP',
                ]
                gym_to_sim_idx = [gym_dofs.index(name) for name in sim_dofs]
                opt_dofs_gym = torch.tensor(hand_params["opt_dof_pos"], device=self.device)
                data["opt_dof_pos"] = opt_dofs_gym[:, gym_to_sim_idx]
                if "opt_wrist_pos" in hand_params:
                    data["opt_wrist_pos"] = torch.tensor(hand_params["opt_wrist_pos"], device=self.device)
                    data["opt_wrist_rot"] = torch.tensor(hand_params["opt_wrist_rot"], device=self.device)

        time_delta = 1 / (self.source_fps / self.skip)
        data["opt_wrist_velocity"] = self.compute_velocity(
            data["opt_wrist_pos"][:, None], time_delta, guassian_filter=True,
        ).squeeze(1)
        data["opt_wrist_angular_velocity"] = self.compute_angular_velocity(
            aa_to_rotmat(data["opt_wrist_rot"][:, None]), time_delta, guassian_filter=True,
        ).squeeze(1)
        data["opt_dof_velocity"] = self.compute_dof_velocity(
            data["opt_dof_pos"], time_delta, guassian_filter=True,
        )

        if len(data["opt_wrist_pos"]) > self.max_seq_len:
            for key in [
                "opt_wrist_pos", "opt_wrist_rot", "opt_wrist_velocity",
                "opt_wrist_angular_velocity", "opt_dof_pos", "opt_dof_velocity",
            ]:
                data[key] = data[key][: self.max_seq_len]
            if "opt_arm_joint_pos" in data:
                data["opt_arm_joint_pos"] = data["opt_arm_joint_pos"][: self.max_seq_len]

        assert len(data["opt_wrist_pos"]) == len(data["obj_trajectory"])


@register_manipdata("robotool_batch_lh")
class RobotoolBatchDatasetLH(RobotoolBatchDatasetRH):
    """Left-hand version."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.hand_side = "left"
