"""Sharpa-aligned recorder v2 — patches:
  1. _reset_default → earlyreach50 init using per-demo t_grasp from stage_json
  2. step → accumulate error_buf
  3. reset_idx → capture per-ep records with REAL init_frame

env→demo mapping: round-robin by env idx mod len(dataIndices).
init_upper per env = min(EARLY_MAX, t_grasp[env_demo]).
"""
import os, json, atexit, sys, traceback, math, threading, time
from collections import defaultdict

OUT_DIR = os.environ.get("EVAL_OUT_DIR", "/tmp/eval_inspire_out")
TARGET  = int(os.environ.get("EVAL_EPS_PER_DEMO", 100))
EARLY_MAX = int(os.environ.get("EVAL_EARLY_MAX", 50))
STAGE_JSON = os.environ.get("EVAL_STAGE_JSON",
                            "/root/sharpa_tac_rl/data/trajectory_stages.json")
os.makedirs(OUT_DIR, exist_ok=True)

DRIFT_DIST = 0.05
DRIFT_ROT  = math.radians(30)
SUCC_DIST  = 0.05

_RECORDS = {"early": []}
_PER_DEMO_COUNT = defaultdict(int)
_PATCH_DONE = False
_PER_ENV_ERR = None
_PER_ENV_INIT = None   # current init_frame per env (set on reset, read on done)
print(f"[recorder] init OUT={OUT_DIR} TARGET={TARGET} EARLY_MAX={EARLY_MAX}", flush=True)

# load stage_json early
try:
    _STAGE = json.load(open(STAGE_JSON))
    print(f"[recorder] stage_json loaded ({len(_STAGE)} demos)", flush=True)
except Exception as e:
    print(f"[recorder] FATAL no stage_json at {STAGE_JSON}: {e}", flush=True)
    _STAGE = {}

def _save():
    p = os.path.join(OUT_DIR, "records.json")
    json.dump(_RECORDS, open(p, "w"))
    print(f"[recorder] SAVED {len(_RECORDS['early'])} eps -> {p}", flush=True)
atexit.register(_save)

def _apply_patch(EnvCls):
    global _PATCH_DONE, _PER_ENV_ERR, _PER_ENV_INIT
    if _PATCH_DONE: return
    _PATCH_DONE = True
    import torch as _t
    orig_reset_idx = EnvCls.reset_idx
    orig_step      = EnvCls.step
    orig_reset_def = EnvCls._reset_default

    def _quat_angle(qa, qb):
        dot = (qa * qb).sum(dim=-1).abs().clamp(0, 1)
        return 2.0 * _t.acos(dot)

    def patched_reset_default(self, env_ids):
        global _PER_ENV_INIT
        # init storage on first call
        if _PER_ENV_INIT is None or _PER_ENV_INIT.shape[0] != self.num_envs:
            _PER_ENV_INIT = _t.zeros(self.num_envs, dtype=_t.long, device=self.device)
            # also pre-compute per-env init_upper from dataIndices + stage_json
            self._eval_init_upper = _t.zeros(self.num_envs, dtype=_t.long, device=self.device)
            for i in range(self.num_envs):
                demo = self.dataIndices[i % len(self.dataIndices)]
                tg = _STAGE.get(demo, {}).get("t_grasp", 0)
                self._eval_init_upper[i] = min(EARLY_MAX, tg)
            print(f"[recorder] init_upper distrib: min={int(self._eval_init_upper.min())} "
                  f"max={int(self._eval_init_upper.max())} mean={float(self._eval_init_upper.float().mean()):.1f}",
                  flush=True)

        # ---- earlyreach50 seq_idx sampling ----
        if self.random_state_init:
            seq_len_env = self.demo_data["seq_len"][env_ids]
            init_upper_env = self._eval_init_upper[env_ids]
            # cap upper by 98% seq_len to be safe
            cap = (seq_len_env.float() * 0.98).long()
            init_upper_env = _t.minimum(init_upper_env, cap)
            # sample [0, init_upper] inclusive
            rand = _t.rand(len(env_ids), device=self.device)
            seq_idx = (init_upper_env.float() * rand).floor().long()
            seq_idx = _t.clamp(seq_idx, min=0)
        else:
            seq_idx = _t.zeros_like(self.demo_data["seq_len"][env_ids].long())

        # store actual init frame per env
        _PER_ENV_INIT[env_ids] = seq_idx

        # ---- copy of orig _reset_default body using our seq_idx ----
        # imports needed from env module
        from isaacgym import gymtorch
        from main.dataset.transform import aa_to_quat, rotmat_to_quat
        from maniptrans_envs.lib.utils import torch_jit_utils

        dof_pos = self.demo_data["opt_dof_pos"][env_ids, seq_idx]
        dof_pos = torch_jit_utils.tensor_clamp(
            dof_pos,
            self.dexhand_dof_lower_limits.unsqueeze(0),
            self.dexhand_dof_upper_limits.unsqueeze(0),
        )
        dof_vel = self.demo_data["opt_dof_velocity"][env_ids, seq_idx]
        dof_vel = torch_jit_utils.tensor_clamp(
            dof_vel,
            -1 * self._dexhand_dof_speed_limits.unsqueeze(0),
            self._dexhand_dof_speed_limits.unsqueeze(0),
        )
        opt_wrist_pos = self.demo_data["opt_wrist_pos"][env_ids, seq_idx]
        opt_wrist_rot = aa_to_quat(self.demo_data["opt_wrist_rot"][env_ids, seq_idx])
        opt_wrist_rot = opt_wrist_rot[:, [1, 2, 3, 0]]
        opt_wrist_vel = self.demo_data["opt_wrist_velocity"][env_ids, seq_idx]
        opt_wrist_ang_vel = self.demo_data["opt_wrist_angular_velocity"][env_ids, seq_idx]
        opt_hand_pose_vel = _t.cat([opt_wrist_pos, opt_wrist_rot, opt_wrist_vel, opt_wrist_ang_vel], dim=-1)
        self._base_state[env_ids, :] = opt_hand_pose_vel
        self._q[env_ids, :] = dof_pos
        self._qd[env_ids, :] = dof_vel
        self._pos_control[env_ids, :] = dof_pos
        obj_pos_init = self.demo_data["obj_trajectory"][env_ids, seq_idx, :3, 3]
        obj_rot_init = self.demo_data["obj_trajectory"][env_ids, seq_idx, :3, :3]
        obj_rot_init = rotmat_to_quat(obj_rot_init)
        obj_rot_init = obj_rot_init[:, [1, 2, 3, 0]]
        obj_vel = self.demo_data["obj_velocity"][env_ids, seq_idx]
        obj_ang_vel = self.demo_data["obj_angular_velocity"][env_ids, seq_idx]
        self._manip_obj_root_state[env_ids, :3] = obj_pos_init
        self._manip_obj_root_state[env_ids, 3:7] = obj_rot_init
        self._manip_obj_root_state[env_ids, 7:10] = obj_vel
        self._manip_obj_root_state[env_ids, 10:13] = obj_ang_vel
        dexhand_multi_env_ids_int32 = self._global_dexhand_indices[env_ids].flatten()
        manip_obj_multi_env_ids_int32 = self._global_manip_obj_indices[env_ids].flatten()
        self.gym.set_dof_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._dof_state),
            gymtorch.unwrap_tensor(dexhand_multi_env_ids_int32),
            len(dexhand_multi_env_ids_int32),
        )
        self.gym.set_actor_root_state_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._root_state),
            gymtorch.unwrap_tensor(_t.cat([dexhand_multi_env_ids_int32, manip_obj_multi_env_ids_int32])),
            len(_t.cat([dexhand_multi_env_ids_int32, manip_obj_multi_env_ids_int32])),
        )
        self.gym.set_dof_position_target_tensor_indexed(
            self.sim, gymtorch.unwrap_tensor(self._pos_control),
            gymtorch.unwrap_tensor(dexhand_multi_env_ids_int32),
            len(dexhand_multi_env_ids_int32),
        )
        self.progress_buf[env_ids] = seq_idx
        self.running_progress_buf[env_ids] = 0

    def patched_step(self, actions):
        global _PER_ENV_ERR
        out = orig_step(self, actions)
        try:
            if _PER_ENV_ERR is None or _PER_ENV_ERR.shape[0] != self.num_envs:
                _PER_ENV_ERR = _t.zeros(self.num_envs, dtype=_t.bool, device=self.error_buf.device)
            _PER_ENV_ERR |= self.error_buf.bool()
        except Exception as e:
            print(f"[recorder] step err: {e}", flush=True)
        return out

    def patched_reset_idx(self, env_ids):
        global _PER_ENV_ERR, _PER_ENV_INIT
        try:
            ids = env_ids.detach().cpu().tolist()
            for eid in ids:
                surv = int(self.running_progress_buf[eid].item())
                demo = self.dataIndices[eid % len(self.dataIndices)]
                init_f = int(_PER_ENV_INIT[eid].item()) if _PER_ENV_INIT is not None else 0
                end_dist = -1.0
                end_rot  = -1.0
                try:
                    obj_cur = self.states["manip_obj_pos"][eid]
                    obj_quat = self.states["manip_obj_quat"][eid]
                    last_t = int(self.demo_data["seq_len"][eid].item()) - 1
                    obj_target = self.demo_data["obj_trajectory"][eid, last_t, :3, 3]
                    end_dist = float((obj_cur - obj_target).norm().item())
                    R = self.demo_data["obj_trajectory"][eid, last_t, :3, :3]
                    tr = R[0,0]+R[1,1]+R[2,2]
                    if tr > 0:
                        S = _t.sqrt(tr+1.0) * 2
                        w = 0.25 * S
                        x = (R[2,1]-R[1,2])/S; y = (R[0,2]-R[2,0])/S; z = (R[1,0]-R[0,1])/S
                    elif R[0,0] > R[1,1] and R[0,0] > R[2,2]:
                        S = _t.sqrt(1.0+R[0,0]-R[1,1]-R[2,2]) * 2
                        w = (R[2,1]-R[1,2])/S; x = 0.25*S
                        y = (R[0,1]+R[1,0])/S; z = (R[0,2]+R[2,0])/S
                    elif R[1,1] > R[2,2]:
                        S = _t.sqrt(1.0+R[1,1]-R[0,0]-R[2,2]) * 2
                        w = (R[0,2]-R[2,0])/S; x = (R[0,1]+R[1,0])/S
                        y = 0.25*S; z = (R[1,2]+R[2,1])/S
                    else:
                        S = _t.sqrt(1.0+R[2,2]-R[0,0]-R[1,1]) * 2
                        w = (R[1,0]-R[0,1])/S; x = (R[0,2]+R[2,0])/S
                        y = (R[1,2]+R[2,1])/S; z = 0.25*S
                    obj_target_quat = _t.stack([x, y, z, w])
                    end_rot = float(_quat_angle(obj_quat.unsqueeze(0), obj_target_quat.unsqueeze(0)).item())
                except Exception:
                    pass
                err = bool(_PER_ENV_ERR[eid].item()) if _PER_ENV_ERR is not None else False
                fc = []
                if err: fc.append("error_buf_velocity_explosion")
                if end_dist >= 0 and end_dist > DRIFT_DIST: fc.append("obj_pos_drift")
                if end_rot  >= 0 and end_rot  > DRIFT_ROT:  fc.append("obj_rot_drift")
                if surv <= 5: fc.append("bad_init")
                succ = (end_dist >= 0) and (end_dist < SUCC_DIST) and (not err)
                _RECORDS["early"].append({
                    "init_frame": init_f,
                    "survival_len": surv,
                    "succeeded": bool(succ),
                    "end_final_dist": end_dist,
                    "min_final_dist": end_dist,
                    "obj_rot_diff_rad": end_rot,
                    "fail_causes": fc,
                    "demo_idx": demo,
                    "mode": "early",
                })
                _PER_DEMO_COUNT[demo] += 1
                if _PER_ENV_ERR is not None: _PER_ENV_ERR[eid] = False
        except Exception as e:
            print(f"[recorder] capture fail: {e}", flush=True)
            traceback.print_exc()
        out = orig_reset_idx(self, env_ids)
        if len(_PER_DEMO_COUNT) >= len(self.dataIndices) and \
           min(_PER_DEMO_COUNT.values()) >= TARGET:
            _save()
            print(f"[recorder] DONE — all demos {TARGET}+ eps", flush=True)
            os._exit(0)
        n_total = sum(_PER_DEMO_COUNT.values())
        if n_total > 0 and n_total % 200 < len(env_ids):
            mn = min(_PER_DEMO_COUNT.values()) if _PER_DEMO_COUNT else 0
            ok = sum(1 for r in _RECORDS["early"] if r["succeeded"])
            print(f"[recorder] eps={n_total} demos={len(_PER_DEMO_COUNT)}/{len(self.dataIndices)} "
                  f"min_per_demo={mn} succ={100*ok/max(1,n_total):.1f}%", flush=True)
        return out

    EnvCls.step = patched_step
    EnvCls.reset_idx = patched_reset_idx
    EnvCls._reset_default = patched_reset_default
    print(f"[recorder] PATCHED {EnvCls.__name__} step+reset_idx+_reset_default (earlyreach50 init)", flush=True)

def _poller():
    for _ in range(300):
        time.sleep(0.5)
        mod = sys.modules.get("maniptrans_envs.lib.envs.tasks.dexhandmanip_sh")
        if mod is not None and hasattr(mod, "DexHandManipRHEnv"):
            try:
                _apply_patch(mod.DexHandManipRHEnv)
            except Exception as e:
                print(f"[recorder] patch err: {e}", flush=True)
                traceback.print_exc()
            return
    print("[recorder] timeout waiting for env import", flush=True)
threading.Thread(target=_poller, daemon=True).start()
