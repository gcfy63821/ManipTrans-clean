import os
import pickle
from functools import lru_cache
from typing import Optional

import numpy as np
import torch
import trimesh
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.structures import Meshes
from termcolor import cprint

from main.dataset.transform import quat_to_rotmat, rotmat_to_aa, aa_to_rotmat
from .base import ManipData
from .decorators import register_manipdata


def generate_urdf_from_obj(obj_file_path: str, urdf_file_path: str = None) -> str:
    """Generate a URDF file from an OBJ file.
    
    Args:
        obj_file_path: Path to the OBJ file
        urdf_file_path: Path to save the URDF file. If None, uses same directory as obj_file_path
    
    Returns:
        Path to the generated URDF file
    """
    if urdf_file_path is None:
        urdf_file_path = obj_file_path.replace(".obj", ".urdf").replace(".ply", ".urdf")
    
    # If URDF already exists, return it
    if os.path.exists(urdf_file_path):
        return urdf_file_path
    
    # Get the obj filename (relative to the directory containing the URDF)
    obj_dir = os.path.dirname(urdf_file_path)
    obj_filename = os.path.basename(obj_file_path)
    
    # Generate URDF content
    urdf_content = f"""<?xml version="1.0"?>
<robot name="robotool_object">
  <material name="obj_color">
      <color rgba="1.0 0.423529411765 0.0392156862745 1.0"/>
  </material>
  <link name="base">
    <visual>
      <origin xyz="0.0 0.0 0.0"/>
      <geometry>
        <mesh filename="{obj_filename}" scale="1 1 1"/>
      </geometry>
      <material name="obj_color"/>
    </visual>
    <collision>
      <origin xyz="0.0 0.0 0.0"/>
      <geometry>
        <mesh filename="{obj_filename}" scale="1 1 1"/>
      </geometry>
    </collision>
    <inertial>
      <mass value="0.1"/>
      <inertia ixx="0.001" ixy="0.0" ixz="0.0" iyy="0.001" iyz="0.0" izz="0.001"/>
    </inertial>
  </link>
</robot>
"""
    
    # Create directory if it doesn't exist
    os.makedirs(obj_dir, exist_ok=True)
    
    # Write URDF file
    with open(urdf_file_path, 'w') as f:
        f.write(urdf_content)
    
    if os.path.exists(urdf_file_path):
        return urdf_file_path
    else:
        raise RuntimeError(f"Failed to create URDF file at {urdf_file_path}")

MANIPTRANS_BASE_PATH = "/home/ruoqu/crq_ws/dexx/ManipTrans"

@register_manipdata("robotool_rh")
class RobotoolDatasetDexHandRH(ManipData):
    def __init__(
        self,
        *,
        data_dir: str = os.path.join(MANIPTRANS_BASE_PATH, "data/robotool"),
        split: str = "all",
        skip: int = 1,
        device="cuda:0",
        mujoco2gym_transf=None,
        max_seq_len=int(1e10),
        dexhand=None,
        tool_obj_file_path: Optional[str] = None,
        mano_joints_file: str = "mano_joints.pkl",
        hand_side: str = "right",
        source_fps: float = 30.0,
        verbose=True,
        **kwargs,
    ):
        """
        Robotool dataset loader for ManipTrans framework.
        
        Note: This codebase is designed for 60 FPS data. Robotool data is 25 FPS.
        The dataset will automatically adjust time_delta calculations based on source_fps.
        For best results, consider upsampling 25 FPS data to 60 FPS before using.
        
        Args:
            data_dir: Directory containing robotool data
            tool_obj_file_path: Path to the tool object mesh file (.obj). Required.
            mano_joints_file: Name of the mano joints pkl file (default: "mano_joints.pkl")
            hand_side: Which hand to use, "left" or "right" (default: "right")
            skip: Frame skip rate. Default is 1 (no skipping).
            source_fps: Source FPS of the robotool data (default: 25.0)
        """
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

        assert hand_side in ["left", "right"], f"hand_side must be 'left' or 'right', got {hand_side}"
        self.hand_side = hand_side
        if tool_obj_file_path is not None:
            self.tool_obj_file_path = tool_obj_file_path
        else:
            self.tool_obj_file_path = "/home/ruoqu/crq_ws/dexx/ManipTrans/data/robotool/models/squeegee/cleaned_mesh_10000.obj"
        self.source_fps = source_fps
        
        if self.verbose:
            cprint(f"[INFO] Robotool data source FPS: {source_fps}", "green")
            cprint(f"[INFO] Target FPS: 60 (ManipTrans standard)", "green")
            if source_fps < 60:
                cprint(
                    f"[WARNING] Source FPS ({source_fps}) is lower than target FPS (60). "
                    f"Consider upsampling data for better transfer results.",
                    "yellow"
                )

        # Load mano joints data
        mano_joints_path = os.path.join(data_dir, mano_joints_file)
        if not os.path.exists(mano_joints_path):
            raise FileNotFoundError(f"mano_joints.pkl not found at {mano_joints_path}")
        
        with open(mano_joints_path, 'rb') as f:
            self.mano_data = pickle.load(f)
        
        if self.verbose:
            cprint(f"[INFO] Loaded mano joints data from {mano_joints_path}", "green")
            cprint(f"[INFO] Using {hand_side} hand data", "green")
        
        # Check if hand data exists
        if hand_side not in self.mano_data:
            raise KeyError(f"{hand_side} hand data not found in mano_joints.pkl")
        
        # Check if original_data exists
        if "original_data" not in self.mano_data:
            raise KeyError("original_data not found in mano_joints.pkl")
        
        # Get number of frames
        hand_data = self.mano_data[hand_side]
        if "wrist" not in hand_data:
            raise KeyError(f"wrist data not found in {hand_side} hand data")
        
        self.num_frames = len(hand_data["wrist"])
        if self.verbose:
            cprint(f"[INFO] Number of frames: {self.num_frames}", "green")
        
        # Create data path list (single entry for now, can be extended)
        self.data_pathes = [mano_joints_path]

    def __len__(self):
        return len(self.data_pathes)
    
    def process_data_with_fps(self, data, idx, rs_verts_obj, source_fps):
        """Process data with correct FPS for time_delta calculation.
        
        This method is similar to base.process_data but uses source_fps instead
        of hardcoded 120 FPS for time_delta calculations.
        """
        
        data["obj_trajectory"] = self.mujoco2gym_transf @ data["obj_trajectory"]
        data["wrist_pos"] = (self.mujoco2gym_transf[:3, :3] @ data["wrist_pos"].T).T + self.mujoco2gym_transf[:3, 3]
        data["wrist_rot"] = rotmat_to_aa(self.mujoco2gym_transf[:3, :3] @ data["wrist_rot"])
        for k in data["mano_joints"].keys():
            data["mano_joints"][k] = (
                self.mujoco2gym_transf[:3, :3] @ data["mano_joints"][k].T
            ).T + self.mujoco2gym_transf[:3, 3]

        # Calculate distance
        obj_verts_transf = (data["obj_trajectory"][:, :3, :3] @ rs_verts_obj.T[None]).transpose(-1, -2) + data[
            "obj_trajectory"
        ][:, :3, 3][:, None]

        tip_list = ["thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip"]

        tips = torch.cat(
            [data["mano_joints"][t_k][:, None] for t_k in (tip_list)],
            dim=1,
        )
        tips_near, _, _, _ = self.ch_dist(tips, obj_verts_transf)
        data["tips_distance"] = torch.sqrt(tips_near)

        # Use source_fps instead of hardcoded 120 FPS
        # time_delta = 1 / (source_fps / skip)
        time_delta = 1 / (source_fps / self.skip)
        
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
            cprint(
                f"WARN: {self.data_pathes[idx]} is too long : {len(data['obj_trajectory'])}, cut to {self.max_seq_len}",
                "yellow",
            )
            data["obj_trajectory"] = data["obj_trajectory"][: self.max_seq_len]
            data["obj_velocity"] = data["obj_velocity"][: self.max_seq_len]
            data["obj_angular_velocity"] = data["obj_angular_velocity"][: self.max_seq_len]
            data["wrist_pos"] = data["wrist_pos"][: self.max_seq_len]
            data["wrist_rot"] = data["wrist_rot"][: self.max_seq_len]
            for k in data["mano_joints"].keys():
                data["mano_joints"][k] = data["mano_joints"][k][: self.max_seq_len]
            data["wrist_velocity"] = data["wrist_velocity"][: self.max_seq_len]
            data["wrist_angular_velocity"] = data["wrist_angular_velocity"][: self.max_seq_len]
            for k in data["mano_joints_velocity"].keys():
                data["mano_joints_velocity"][k] = data["mano_joints_velocity"][k][: self.max_seq_len]
            data["tips_distance"] = data["tips_distance"][: self.max_seq_len]

    @lru_cache(maxsize=None)
    def __getitem__(self, idx):
        """
        Load hand data and tool object pose from robotool dataset.
        
        Args:
            idx: Index of the data (currently only supports 0)
        
        Returns:
            Dictionary containing:
                - data_path: Path to the data file
                - obj_id: Object ID (placeholder)
                - obj_verts: Sampled point cloud of the tool object
                - obj_trajectory: Tool object pose trajectory (T, 4, 4)
                - obj_urdf_path: Path to URDF file (if available)
                - wrist_pos: Wrist position (T, 3)
                - wrist_rot: Wrist rotation (T, 3, 3) or (T, 3) axis-angle
                - mano_joints: Dictionary of mano joint positions
        """
        assert self.mujoco2gym_transf is not None, "mujoco2gym_transf must be provided"
        
        if self.tool_obj_file_path is None:
            raise ValueError("tool_obj_file_path must be provided. Set it in __init__ or via kwargs.")
        
        if not os.path.exists(self.tool_obj_file_path):
            raise FileNotFoundError(f"Tool object file not found at {self.tool_obj_file_path}")
        
        # Load hand data
        hand_data = self.mano_data[self.hand_side]
        original_data = self.mano_data["original_data"]
        
        # Get frame range if available
        # start_frame = original_data.get("start_frame", 0)
        # end_frame = original_data.get("end_frame", self.num_frames - 1)
        
        # Check tool_object_pose length first to determine valid frame range
        tool_object_pose = original_data.get("tool_object_pose")
        if tool_object_pose is None:
            raise KeyError("tool_object_pose not found in original_data")
        
        if not isinstance(tool_object_pose, np.ndarray):
            tool_object_pose = np.array(tool_object_pose)
        
        tool_pose_len = tool_object_pose.shape[0] if tool_object_pose.ndim >= 1 else len(tool_object_pose)
       
        # Use the minimum length to ensure consistency
        max_valid_frame = min(self.num_frames, tool_pose_len) - 1
        end_frame = max_valid_frame
        start_frame = 0 # TO EDIT
        
        # Apply skip and frame range
        frame_indices = list(range(start_frame, min(end_frame + 1, max_valid_frame + 1)))[::self.skip]
        
        if len(frame_indices) == 0:
            raise ValueError(f"No valid frame indices after filtering. start_frame={start_frame}, end_frame={end_frame}, skip={self.skip}")
        
        # Extract mano joints
        mano_joints = {}
        joint_keys = [
            "index_proximal", "index_intermediate", "index_distal", "index_tip",
            "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip",
            "pinky_proximal", "pinky_intermediate", "pinky_distal", "pinky_tip",
            "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip",
            "thumb_proximal", "thumb_intermediate", "thumb_distal", "thumb_tip",
        ]
        
        for key in joint_keys:
            if key in hand_data:
                mano_joints[key] = torch.tensor(
                    np.array(hand_data[key])[frame_indices], 
                    device=self.device, 
                    dtype=torch.float32
                )
            else:
                if self.verbose:
                    cprint(f"[WARNING] {key} not found in hand data, filling with zeros", "yellow")
                mano_joints[key] = torch.zeros((len(frame_indices), 3), device=self.device, dtype=torch.float32)
        
        # Extract wrist position and orientation
        wrist_translation = torch.tensor(
            np.array(hand_data["wrist_translation"])[frame_indices],
            device=self.device,
            dtype=torch.float32
        )
        
        wrist_orientation_quat = np.array(hand_data["wrist_orientation"])[frame_indices]  # (T, 4) xyzw format
        
        # Convert quaternion (xyzw) to rotation matrix
        # Note: pytorch3d uses wxyz format, so we need to reorder
        wrist_orientation_quat_wxyz = np.zeros_like(wrist_orientation_quat)
        wrist_orientation_quat_wxyz[:, 0] = wrist_orientation_quat[:, 3]  # w
        wrist_orientation_quat_wxyz[:, 1:] = wrist_orientation_quat[:, :3]  # xyz
        
        wrist_rot = quat_to_rotmat(torch.tensor(wrist_orientation_quat_wxyz, device=self.device, dtype=torch.float32))
        
        # Adjust wrist position (similar to other datasets)
        wrist_pos = wrist_translation.clone()
        if "middle_proximal" in mano_joints:
            middle_pos = mano_joints["middle_proximal"]
            wrist_pos = wrist_pos - (middle_pos - wrist_pos) * 0.25
        
        # Add relative translation if dexhand is provided
        if self.dexhand is not None:
            wrist_pos += torch.tensor(self.dexhand.relative_translation, device=self.device)
            mano_rot_offset = self.dexhand.relative_rotation
            wrist_rot = wrist_rot @ torch.tensor(
                np.repeat(mano_rot_offset[None], len(frame_indices), axis=0),
                device=self.device,
                dtype=torch.float32
            )
        
        # # Apply initial rotation around y-axis by π for robotool dataset
        # # This is needed to align the hand orientation with other datasets
        # # to_rot = aa_to_rotmat(torch.tensor([0.0, np.pi/2, -np.pi/2], device=self.device, dtype=torch.float32)) # good
        # to_rot = aa_to_rotmat(torch.tensor([0.0, 0.0, np.pi], device=self.device, dtype=torch.float32)) # good
        # wrist_rot = wrist_rot @ to_rot[None, :, :]  # (T, 3, 3) @ (1, 3, 3) -> (T, 3, 3)

        # apply a z axis offset to wrist translation:
        # X_OFFSET = 0.05
        # Y_OFFSET = -0.1
        # Z_OFFSET = -0.05
        # X_OFFSET = 0.05
        # Y_OFFSET = -0.05
        

        # wrist_pos[:,0] += X_OFFSET
        # wrist_pos[:,1] += Y_OFFSET
        # wrist_pos[:,2] += Z_OFFSET
        
        # Convert tool_object_pose to transformation matrix
        # tool_object_pose format: (T, 7) where:
        #   - First 3 dimensions: position [x, y, z]
        #   - Last 4 dimensions: quaternion orientation [x, y, z, w] (xyzw format)
        # Or: (T, 4, 4) transformation matrix
        
        if tool_object_pose.ndim == 3:
            # Format: (T, 4, 4) transformation matrix
            if tool_object_pose.shape[1] == 4 and tool_object_pose.shape[2] == 4:
                obj_trajectory = torch.tensor(
                    tool_object_pose[frame_indices],
                    device=self.device,
                    dtype=torch.float32
                )
            else:
                raise ValueError(f"Unexpected tool_object_pose shape: {tool_object_pose.shape}")
        elif tool_object_pose.ndim == 2:
            if tool_object_pose.shape[1] == 7:
                # Format: (T, 7) = [pos_x, pos_y, pos_z, quat_x, quat_y, quat_z, quat_w]
                # Extract position (first 3 dimensions)
                tool_pos = tool_object_pose[frame_indices, 4:7]  # (T, 3)
                
                # Extract quaternion (last 4 dimensions) in xyzw format
                tool_quat = tool_object_pose[frame_indices, :4]  # (T, 4) [x, y, z, w]
                
                # Normalize quaternion to ensure it's a valid unit quaternion
                quat_norm = np.linalg.norm(tool_quat, axis=1, keepdims=True)
                tool_quat = tool_quat / (quat_norm + 1e-8)
                
                # Convert quaternion from xyzw to wxyz format (required by pytorch3d)
                tool_quat_wxyz = np.zeros_like(tool_quat)
                tool_quat_wxyz[:, 0] = tool_quat[:, 3]  # w
                tool_quat_wxyz[:, 1:] = tool_quat[:, :3]  # xyz
                
                # Convert quaternion to rotation matrix
                tool_rot = quat_to_rotmat(torch.tensor(tool_quat_wxyz, device=self.device, dtype=torch.float32))
                
                # Build transformation matrix (T, 4, 4)
                obj_trajectory = torch.zeros((len(frame_indices), 4, 4), device=self.device, dtype=torch.float32)
                obj_trajectory[:, :3, :3] = tool_rot  # Rotation part
                obj_trajectory[:, :3, 3] = torch.tensor(tool_pos, device=self.device, dtype=torch.float32)  # Translation part
                obj_trajectory[:, 3, 3] = 1.0  # Homogeneous coordinate
            else:
                raise ValueError(
                    f"Unexpected tool_object_pose shape: {tool_object_pose.shape}. "
                    f"Expected (T, 7) for [pos(3), quat(4)] or (T, 4, 4) for transformation matrix."
                )
        else:
            raise ValueError(
                f"Unexpected tool_object_pose ndim: {tool_object_pose.ndim}, shape: {tool_object_pose.shape}. "
                f"Expected 2D array (T, 7) or 3D array (T, 4, 4)."
            )
        # target_start_z = 0.43
        # offset_z = - obj_trajectory[0, 1, 3]
        offset_z = -obj_trajectory[0, 2, 3]
        print(f"obj_trajectory[0]: {obj_trajectory[0]}")
        print(f"offset_z: {offset_z}")
        trans = torch.tensor(
            [0.0, offset_z, 0.0],
            # [0.0, 0.0, offset_z],
            device=self.device,
            dtype=torch.float32,
        )
        rot_x_90 = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
            device=self.device,
            dtype=torch.float32,
        )
        rot_z_90 = torch.tensor(
            [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            device=self.device,
            dtype=torch.float32,
        )
        rot =  rot_x_90 @ rot_z_90
        # Object: obj_trajectory (T, 4, 4) -> R_y @ T per frame
        obj_trajectory[:, :3, :3] = rot @ obj_trajectory[:, :3, :3]
        obj_trajectory[:, :3, 3] = (rot @ obj_trajectory[:, :3, 3].T).T + trans
        print(f"obj_trajectory[0] after rotation: {obj_trajectory[0]}")
        # offset_z = - obj_trajectory[0, 1, 3] # this y is actually z
        # Hand: wrist position and rotation
        wrist_pos = (rot @ wrist_pos.T).T + trans
        wrist_rot = rot @ wrist_rot
        # Hand: all mano joint positions
        for k in mano_joints.keys():
            mano_joints[k] = (rot @ mano_joints[k].T).T + trans

        
        # Load tool object mesh
        obj_mesh = trimesh.load(self.tool_obj_file_path, process=False)
        mesh = Meshes(
            verts=torch.from_numpy(obj_mesh.vertices[None, ...].astype(np.float32)),
            faces=torch.from_numpy(obj_mesh.faces[None, ...].astype(np.float32)),
        )
        rs_verts_obj = self.random_sampling_pc(mesh)
        

        data = {
            "data_path": self.data_pathes[0],
            "obj_id": "-1",  # placeholder
            "obj_mesh_path": self.tool_obj_file_path,
            "obj_verts": rs_verts_obj,
            "obj_trajectory": obj_trajectory,
            "scene_objs": [],  # placeholder
            "wrist_pos": wrist_pos,
            "wrist_rot": wrist_rot,
            "mano_joints": mano_joints,
        }
        
        # Try to find URDF path (replace .obj with .urdf)
        obj_urdf_path = self.tool_obj_file_path.replace(".obj", ".urdf").replace(".ply", ".urdf")
        if os.path.exists(obj_urdf_path):
            data["obj_urdf_path"] = obj_urdf_path
        else:
            # Generate URDF file automatically if it doesn't exist
            if self.verbose:
                cprint(
                    f"[INFO] URDF file not found at {obj_urdf_path}. Generating URDF from OBJ file...",
                    "yellow"
                )
            try:
                obj_urdf_path = generate_urdf_from_obj(self.tool_obj_file_path, obj_urdf_path)
                data["obj_urdf_path"] = obj_urdf_path
                if self.verbose:
                    cprint(f"[INFO] Generated URDF file at {obj_urdf_path}", "green")
            except Exception as e:
                if self.verbose:
                    cprint(
                        f"[ERROR] Failed to generate URDF file: {e}. "
                        f"Please create URDF file manually or provide tool_urdf_file_path parameter.",
                        "red"
                    )
                # Fallback: use obj file path (may cause issues with Isaac Gym)
                data["obj_urdf_path"] = self.tool_obj_file_path
                if self.verbose:
                    cprint(
                        f"[WARNING] Using OBJ file path as fallback. "
                        f"This may cause errors in Isaac Gym. Please create URDF file.",
                        "yellow"
                    )
        
        # Process data (compute velocities, distances, etc.)
        # Override process_data to use correct FPS for time_delta calculation
        self.process_data_with_fps(data, idx, rs_verts_obj, self.source_fps)
        
        # Load retargeted data if available
        if self.dexhand is not None:
            retargeted_path = os.path.join(
                self.data_dir,
                "../retargeting/robotool",
                f"mano2{str(self.dexhand)}",
                os.path.basename(self.data_pathes[0]).replace(".pkl", "@0.pkl")
            )
        else:
            retargeted_path = None
        
        # Override load_retargeted_data to use correct FPS for velocity calculations
        if not os.path.exists(retargeted_path) if retargeted_path else True:
            if self.verbose:
                cprint(f"\nWARNING: {retargeted_path} does not exist.", "red")
                cprint(f"WARNING: This may lead to a slower transfer process or even failure to converge.", "red")
                cprint(
                    f"WARNING: It is recommended to first execute the retargeting code to obtain initial values.\n",
                    "red",
                )
            data.update(
                {
                    "opt_wrist_pos": data["wrist_pos"],
                    "opt_wrist_rot": data["wrist_rot"],
                    "opt_dof_pos": torch.zeros([data["wrist_pos"].shape[0], self.dexhand.n_dofs], device=self.device),
                }
            )
        else:
            import pickle
            opt_params = pickle.load(open(retargeted_path, "rb"))
            data.update(
                {
                    "opt_wrist_pos": torch.tensor(opt_params["opt_wrist_pos"], device=self.device),
                    "opt_wrist_rot": torch.tensor(opt_params["opt_wrist_rot"], device=self.device),
                    "opt_dof_pos": torch.tensor(opt_params["opt_dof_pos"], device=self.device),
                }
            )
        
        # Calculate velocities with correct FPS
        time_delta = 1 / (self.source_fps / self.skip)
        data["opt_wrist_velocity"] = self.compute_velocity(
            data["opt_wrist_pos"][:, None], time_delta, guassian_filter=True
        ).squeeze(1)
        data["opt_wrist_angular_velocity"] = self.compute_angular_velocity(
            aa_to_rotmat(data["opt_wrist_rot"][:, None]), time_delta, guassian_filter=True
        ).squeeze(1)
        data["opt_dof_velocity"] = self.compute_dof_velocity(
            data["opt_dof_pos"], time_delta, guassian_filter=True
        )
        
        if len(data["opt_wrist_pos"]) > self.max_seq_len:
            data["opt_wrist_pos"] = data["opt_wrist_pos"][: self.max_seq_len]
            data["opt_wrist_rot"] = data["opt_wrist_rot"][: self.max_seq_len]
            data["opt_wrist_velocity"] = data["opt_wrist_velocity"][: self.max_seq_len]
            data["opt_wrist_angular_velocity"] = data["opt_wrist_angular_velocity"][: self.max_seq_len]
            data["opt_dof_pos"] = data["opt_dof_pos"][: self.max_seq_len]
            data["opt_dof_velocity"] = data["opt_dof_velocity"][: self.max_seq_len]
        print(data["opt_wrist_pos"].shape, data["obj_trajectory"].shape)
        assert len(data["opt_wrist_pos"]) == len(data["obj_trajectory"])
        
        return data


@register_manipdata("robotool_lh")
class RobotoolDatasetDexHandLH(RobotoolDatasetDexHandRH):
    """Left hand version of RobotoolDatasetDexHand"""
    def __init__(
        self,
        *,
        data_dir: str = "data/robotool",
        split: str = "all",
        skip: int = 1,
        device="cuda:0",
        mujoco2gym_transf=None,
        max_seq_len=int(1e10),
        dexhand=None,
        tool_obj_file_path: Optional[str] = None,
        mano_joints_file: str = "brush_mano_joints.pkl",
        source_fps: float = 25.0,
        verbose=True,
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
            tool_obj_file_path=tool_obj_file_path,
            mano_joints_file=mano_joints_file,
            hand_side="left",
            source_fps=source_fps,
            verbose=verbose,
            **kwargs,
        )


if __name__ == "__main__":
    import torch
    from main.dataset.factory import ManipDataFactory
    
    # Test 1: Direct instantiation
    print("=" * 50)
    print("Test 1: Direct instantiation")
    print("=" * 50)
    mujoco2gym_transf = torch.eye(4, device="cuda:0")
    tool_obj_path = "/home/ruoqu/crq_ws/dexx/ManipTrans/data/robotool/models/wooden_brush/cleaned_mesh_10000.obj"
    
    dataset = RobotoolDatasetDexHandRH(
        data_dir="data/robotool",
        mujoco2gym_transf=mujoco2gym_transf,
        tool_obj_file_path=tool_obj_path,
        device="cuda:0",
    )
    
    if len(dataset) > 0:
        data = dataset[0]
        print(f"Loaded data with {len(data['obj_trajectory'])} frames")
        print(f"Keys: {data.keys()}")
        print(f"Object trajectory shape: {data['obj_trajectory'].shape}")
        print(f"Wrist pos shape: {data['wrist_pos'].shape}")
        print(f"Wrist rot shape: {data['wrist_rot'].shape}")
    
    # Test 2: Using factory.create_data
    print("\n" + "=" * 50)
    print("Test 2: Using factory.create_data")
    print("=" * 50)
    dataset2 = ManipDataFactory.create_data(
        manipdata_type="robotool",
        side="right",
        data_dir="data/robotool",
        mujoco2gym_transf=mujoco2gym_transf,
        tool_obj_file_path=tool_obj_path,
        device="cuda:0",
    )
    print(f"Created dataset via factory: {type(dataset2).__name__}")
    
    # Test 3: Using factory.create_robotool_data (convenience method)
    print("\n" + "=" * 50)
    print("Test 3: Using factory.create_robotool_data")
    print("=" * 50)
    dataset3 = ManipDataFactory.create_robotool_data(
        side="right",
        tool_obj_file_path=tool_obj_path,
        data_dir="data/robotool",
        mujoco2gym_transf=mujoco2gym_transf,
        device="cuda:0",
    )
    print(f"Created dataset via convenience method: {type(dataset3).__name__}")
    
    # Test 4: Check dataset_type
    print("\n" + "=" * 50)
    print("Test 4: Check dataset_type")
    print("=" * 50)
    test_indices = ["r0", "r1", "robotool_test"]
    for idx in test_indices:
        dtype = ManipDataFactory.dataset_type(idx)
        print(f"Index '{idx}' -> dataset_type: '{dtype}'")
    
    print("\n" + "=" * 50)
    print("All tests completed!")
    print("=" * 50)

