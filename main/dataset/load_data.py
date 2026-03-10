import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
import torch
import pickle
from manopth.manolayer import ManoLayer


# MANO joint and vertex indices for export
MANO_TO_EXPORT = {
    # index
    "index_proximal": 5,         # index1 joint
    "index_intermediate": 6,     # index2 joint
    "index_distal": 7,           # index3 joint
    "index_tip": 745,            # MANO vertex index

    # middle
    "middle_proximal": 2,        # middle1 joint
    "middle_intermediate": 3,    # middle2 joint
    "middle_distal": 4,          # middle3 joint
    "middle_tip": 317,           # MANO vertex index

    # pinky
    "pinky_proximal": 14,
    "pinky_intermediate": 15,
    "pinky_distal": 16,
    "pinky_tip": 673,

    # ring
    "ring_proximal": 11,
    "ring_intermediate": 12,
    "ring_distal": 13,
    "ring_tip": 602,

    # thumb
    "thumb_proximal": 8,
    "thumb_intermediate": 9,
    "thumb_distal": 10,
    "thumb_tip": 339,
}

WRIST_INDEX = 0  # MANO joint 0

# Keys that use joints (not vertices)
JOINT_KEYS = ["index_proximal", "index_intermediate", "index_distal",
              "middle_proximal", "middle_intermediate", "middle_distal",
              "pinky_proximal", "pinky_intermediate", "pinky_distal",
              "ring_proximal", "ring_intermediate", "ring_distal",
              "thumb_proximal", "thumb_intermediate", "thumb_distal"]

# Keys that use vertices (tips)
VERTEX_KEYS = ["index_tip", "middle_tip", "pinky_tip", "ring_tip", "thumb_tip"]

# All keys to export
EXPORT_KEYS = list(MANO_TO_EXPORT.keys()) + ["wrist"]


def load_pkl_and_get_hand_data(pkl_file):
    # 加载 .pkl 文件
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    if 'hand_pose' not in data:
        raise ValueError("No 'hand_pose' found in the .pkl file.")
    hand_pose = data['hand_pose']
    # Extract all relevant fields, using None if not present
    left_hand_pose = np.array(hand_pose.get('left_hand_pose', []))
    left_hand_beta = np.array(hand_pose.get('left_hand_beta', []))
    left_hand_translation = np.array(hand_pose.get('left_hand_translation', []))
    left_hand_base_rot = np.array(hand_pose.get('left_hand_base_rot', []))
    right_hand_pose = np.array(hand_pose.get('right_hand_pose', []))
    right_hand_beta = np.array(hand_pose.get('right_hand_beta', []))
    right_hand_translation = np.array(hand_pose.get('right_hand_translation', []))
    # right_hand_base_rot is not always present
    right_hand_base_rot = np.array(hand_pose.get('right_hand_base_rot', []))
    return {
        'left_hand_pose': left_hand_pose,
        'left_hand_beta': left_hand_beta,
        'left_hand_translation': left_hand_translation,
        'left_hand_base_rot': left_hand_base_rot,
        'right_hand_pose': right_hand_pose,
        'right_hand_beta': right_hand_beta,
        'right_hand_translation': right_hand_translation,
        'right_hand_base_rot': right_hand_base_rot,
    }

def get_betas(b):
    b = np.array(b)
    if b.ndim == 2 and b.shape[0] == 1:
        return b[0]
    return b.squeeze()

def init_mano_layers(hand_data):
    mano_betas_left = get_betas(hand_data['left_hand_beta'])
    mano_betas_right = get_betas(hand_data['right_hand_beta'])
    mano_layer_right = ManoLayer(side="right",
                                mano_root="/home/ruoqu/crq_ws/data/manopth/mano/models", 
                                use_pca=False, 
                                ncomps=45).to('cuda')
    mano_layer_left = ManoLayer(side="left",
                                mano_root="/home/ruoqu/crq_ws/data/manopth/mano/models", 
                                use_pca=False, 
                                ncomps=45).to('cuda')
    return mano_layer_left, mano_layer_right

def reconstruct_left_hand(hand_data, frame_idx, mano_layer_left):
    """Extract left hand joint and vertex positions for a single frame."""
    try:
        pose = torch.tensor(hand_data['left_hand_pose'][frame_idx]).to('cuda').unsqueeze(0)
        translation = torch.tensor(hand_data['left_hand_translation'][frame_idx]).to('cuda')
        base_rot_array = hand_data['left_hand_base_rot']
        if base_rot_array.ndim == 3:
            base_rot = torch.tensor(base_rot_array[frame_idx]).to('cuda')
        else:
            base_rot = torch.eye(3).to('cuda')
        hand_beta = torch.tensor(hand_data['left_hand_beta']).to('cuda')
        
        verts, joints = mano_layer_left(pose, hand_beta.float())
        verts = verts[0] / 1000  # Convert from mm to m
        joints = joints[0] / 1000  # Convert from mm to m
        
        if verts.size(0) == 1:
            verts = verts.squeeze(0)
        if joints.size(0) == 1:
            joints = joints.squeeze(0)
        
        # Apply transforms: subtract root, flip x, apply base_rot, add translation
        root_trans = joints[WRIST_INDEX].clone().detach()
        joints = joints - root_trans
        verts = verts - root_trans
        joints[:, 0] *= -1  # Flip x-axis for left hand
        verts[:, 0] *= -1  # Flip x-axis for left hand
        joints = joints @ base_rot.T
        verts = verts @ base_rot.T
        joints = joints + translation
        verts = verts + translation
        
        joints_np = joints.detach().cpu().numpy()
        verts_np = verts.detach().cpu().numpy()
        
        # Extract wrist translation and orientation
        wrist_translation = joints_np[WRIST_INDEX].copy()
        wrist_orientation = R.from_matrix(base_rot.detach().cpu().numpy()).as_quat()  # xyzw format
        
        # Create dictionary with joint and vertex positions
        joint_dict = {}
        
        # Extract wrist
        joint_dict['wrist'] = joints_np[WRIST_INDEX]
        
        # Extract joints (proximal, intermediate, distal)
        for key in JOINT_KEYS:
            joint_idx = MANO_TO_EXPORT[key]
            joint_dict[key] = joints_np[joint_idx]
        
        # Extract vertex tips
        for key in VERTEX_KEYS:
            vertex_idx = MANO_TO_EXPORT[key]
            joint_dict[key] = verts_np[vertex_idx]
        
        joint_dict['wrist_translation'] = wrist_translation
        joint_dict['wrist_orientation'] = wrist_orientation
        
        return joint_dict
    except Exception as e:
        print(f"Error in reconstruct_left_hand for frame {frame_idx}: {e}")
        return None

def reconstruct_right_hand(hand_data, frame_idx, mano_layer_right):
    """Extract right hand joint and vertex positions for a single frame."""
    try:
        pose = torch.tensor(hand_data['right_hand_pose'][frame_idx]).to('cuda').unsqueeze(0)
        translation = torch.tensor(hand_data['right_hand_translation'][frame_idx]).to('cuda')
        hand_beta = torch.tensor(hand_data['right_hand_beta']).to('cuda')
        
        verts, joints = mano_layer_right(pose, hand_beta.float())
        verts = verts[0] / 1000  # Convert from mm to m
        joints = joints[0] / 1000  # Convert from mm to m
        
        if verts.size(0) == 1:
            verts = verts.squeeze(0)
        if joints.size(0) == 1:
            joints = joints.squeeze(0)
        
        # Apply transforms: subtract root, add translation
        root_trans = joints[WRIST_INDEX].clone().detach()
        joints = joints - root_trans
        verts = verts - root_trans
        joints = joints + translation
        verts = verts + translation
        
        joints_np = joints.detach().cpu().numpy()
        verts_np = verts.detach().cpu().numpy()
        
        # Extract wrist translation and orientation
        wrist_translation = joints_np[WRIST_INDEX].copy()
        # For right hand, get base_rot if available
        base_rot_array = hand_data['right_hand_base_rot']
        if base_rot_array.ndim == 3:
            base_rot = torch.tensor(base_rot_array[frame_idx]).to('cuda')
        else:
            base_rot = torch.eye(3).to('cuda')
        wrist_orientation = R.from_matrix(base_rot.detach().cpu().numpy()).as_quat()  # xyzw format
        
        # Create dictionary with joint and vertex positions
        joint_dict = {}
        
        # Extract wrist
        joint_dict['wrist'] = joints_np[WRIST_INDEX]
        
        # Extract joints (proximal, intermediate, distal)
        for key in JOINT_KEYS:
            joint_idx = MANO_TO_EXPORT[key]
            joint_dict[key] = joints_np[joint_idx]
        
        # Extract vertex tips
        for key in VERTEX_KEYS:
            vertex_idx = MANO_TO_EXPORT[key]
            joint_dict[key] = verts_np[vertex_idx]
        
        joint_dict['wrist_translation'] = wrist_translation
        joint_dict['wrist_orientation'] = wrist_orientation
        
        return joint_dict
    except Exception as e:
        print(f"Error in reconstruct_right_hand for frame {frame_idx}: {e}")
        return None

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl_file", type=str, default="/home/ruoqu/crq_ws/data/result_hand_optimized.pkl", 
                        help="Path to the pkl file containing hand data")
    parser.add_argument("--output_path", type=str, default="", 
                        help="Output path for the joints pkl file, default: mano_joints.pkl")
    parser.add_argument("--uuid", type=str, default="", 
                        help="Unique identifier to append to output filename")
    parser.add_argument("--start_frame", type=int, default=None, 
                        help="Start frame index (inclusive) for export. If None, start from 0.")
    parser.add_argument("--end_frame", type=int, default=None, 
                        help="End frame index (exclusive) for export. If None, export until the end.")
    args = parser.parse_args()

    # Load pkl hand data
    pkl_file_path = args.pkl_file
    try:
        hand_data = load_pkl_and_get_hand_data(pkl_file_path)
        print(f"[INFO] Loaded hand data from {pkl_file_path}")
        mano_layer_left, mano_layer_right = init_mano_layers(hand_data)
        print(f"[INFO] Initialized MANO layers")
    except Exception as e:
        print(f"Error: Failed to load hand data: {e}")
        raise

    num_frames = len(hand_data['left_hand_pose'])
    print(f"[INFO] Number of frames: {num_frames}")

    # Initialize dictionaries to store joint positions for all frames
    left_hand_joints = {name: [] for name in EXPORT_KEYS}
    left_hand_joints['wrist_translation'] = []
    left_hand_joints['wrist_orientation'] = []
    
    right_hand_joints = {name: [] for name in EXPORT_KEYS}
    right_hand_joints['wrist_translation'] = []
    right_hand_joints['wrist_orientation'] = []

    # Extract joints for each frame
    print(f"[INFO] Extracting joint and vertex positions for {num_frames} frames...")
    for frame_idx in tqdm(range(num_frames)):
        # Extract left hand joints
        # left_joint_dict = reconstruct_left_hand(hand_data, frame_idx, mano_layer_left)
        left_joint_dict = reconstruct_left_hand(hand_data, frame_idx, mano_layer_right)
        if left_joint_dict is not None:
            for key in EXPORT_KEYS:
                left_hand_joints[key].append(left_joint_dict[key])
            left_hand_joints['wrist_translation'].append(left_joint_dict['wrist_translation'])
            left_hand_joints['wrist_orientation'].append(left_joint_dict['wrist_orientation'])
        else:
            # Fill with zeros if extraction failed
            for key in EXPORT_KEYS:
                left_hand_joints[key].append(np.zeros(3))
            left_hand_joints['wrist_translation'].append(np.zeros(3))
            left_hand_joints['wrist_orientation'].append(np.array([0, 0, 0, 1]))  # identity quaternion
        
        # Extract right hand joints
        right_joint_dict = reconstruct_right_hand(hand_data, frame_idx, mano_layer_right)
        if right_joint_dict is not None:
            for key in EXPORT_KEYS:
                right_hand_joints[key].append(right_joint_dict[key])
            right_hand_joints['wrist_translation'].append(right_joint_dict['wrist_translation'])
            right_hand_joints['wrist_orientation'].append(right_joint_dict['wrist_orientation'])
        else:
            # Fill with zeros if extraction failed
            for key in EXPORT_KEYS:
                right_hand_joints[key].append(np.zeros(3))
            right_hand_joints['wrist_translation'].append(np.zeros(3))
            right_hand_joints['wrist_orientation'].append(np.array([0, 0, 0, 1]))  # identity quaternion

    # Convert lists to numpy arrays (N, 3) for each joint/vertex
    output_dict = {
        'left': {},
        'right': {}
    }
    
    for key in EXPORT_KEYS:
        output_dict['left'][key] = np.array(left_hand_joints[key])  # (N, 3)
        output_dict['right'][key] = np.array(right_hand_joints[key])  # (N, 3)
    
    output_dict['left']['wrist_translation'] = np.array(left_hand_joints['wrist_translation'])  # (N, 3)
    output_dict['left']['wrist_orientation'] = np.array(left_hand_joints['wrist_orientation'])  # (N, 4) quaternion xyzw
    output_dict['right']['wrist_translation'] = np.array(right_hand_joints['wrist_translation'])  # (N, 3)
    output_dict['right']['wrist_orientation'] = np.array(right_hand_joints['wrist_orientation'])  # (N, 4) quaternion xyzw

    # Determine frame range for export
    start_frame = args.start_frame if args.start_frame is not None else 0
    end_frame = args.end_frame if args.end_frame is not None else num_frames
    
    # Validate frame range
    if start_frame < 0:
        start_frame = 0
    if end_frame > num_frames:
        end_frame = num_frames
    if start_frame >= end_frame:
        raise ValueError(f"Invalid frame range: start_frame ({start_frame}) >= end_frame ({end_frame})")
    
    print(f"[INFO] Exporting frames from {start_frame} to {end_frame} (total {end_frame - start_frame} frames)")
    
    # Slice all arrays to the specified frame range
    for key in EXPORT_KEYS:
        output_dict['left'][key] = output_dict['left'][key][start_frame:end_frame]
        output_dict['right'][key] = output_dict['right'][key][start_frame:end_frame]
    
    output_dict['left']['wrist_translation'] = output_dict['left']['wrist_translation'][start_frame:end_frame]
    output_dict['left']['wrist_orientation'] = output_dict['left']['wrist_orientation'][start_frame:end_frame]
    output_dict['right']['wrist_translation'] = output_dict['right']['wrist_translation'][start_frame:end_frame]
    output_dict['right']['wrist_orientation'] = output_dict['right']['wrist_orientation'][start_frame:end_frame]

    with open(pkl_file_path, 'rb') as f:
        original_hand_data = pickle.load(f)

    output_dict["original_data"] = original_hand_data  # Keep everything from the input pkl

    pose_npy_path = "/home/ruoqu/crq_ws/robotool/HO-Cap-Annotation/data/videos_0121_annotated/squeegee_collect_sand/20260122_squeegee_collect_sand_from_table_20/processed/joint_pose_solver/poses_o.npy"
    pose_data = np.load(pose_npy_path)
    
    # Slice pose_data to match the frame range
    output_dict["original_data"]["tool_object_pose"] = pose_data[start_frame:end_frame]

    # pose_m_path = "/home/ruoqu/crq_ws/data/poses_m.npy"
    # pose_m_data = np.load(pose_m_path)

    # Save to pkl file
    if args.output_path:
        output_path = Path(args.output_path)
    else:
        output_path = Path("mano_joints.pkl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    output_filename = output_path
    if args.uuid:
        output_filename = output_path.parent / f"{output_path.stem}_{args.uuid}.pkl"
    
    with open(output_filename, 'wb') as f:
        pickle.dump(output_dict, f)
    # breakpoint()
    
    print(f"[INFO] Saved joint and vertex positions to {output_filename}")
    print(f"[INFO] Left hand wrist shape: {output_dict['left']['wrist'].shape}")
    print(f"[INFO] Right hand wrist shape: {output_dict['right']['wrist'].shape}")
    print(f"[INFO] Exported keys: {EXPORT_KEYS}")
    print(f"[INFO] Total frames processed: {num_frames}")
    print(f"[INFO] Frames exported: {end_frame - start_frame} (from frame {start_frame} to {end_frame})")
