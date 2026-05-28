"""Uniform-init eval recorder — dumps per-task JSON in plot_eval format:
  { task, traj_len: [...], start_frame: [...], terminal_frame: [...],
    running_steps: [...], success: [...] }

Init mode = MT env's native randomStateInit=True uniform sampling
(seq_idx ~ U[0, 0.98 * seq_len)). We do NOT patch _reset_default.

We patch reset_idx:
  BEFORE: capture terminal info for env_ids that just terminated
  AFTER:  capture start_frame = progress_buf (env writes seq_idx there)

Activate via env UNIFORM_OUT_DIR. UNIFORM_EPS_PER_DEMO sets target episode count
per demo (default 200). Exits when min_per_demo reaches target.
"""
import os, json, atexit, threading, time, sys
from collections import defaultdict

OUT_DIR = os.environ["UNIFORM_OUT_DIR"]
TARGET = int(os.environ.get("UNIFORM_EPS_PER_DEMO", 200))
os.makedirs(os.path.join(OUT_DIR, "per_task"), exist_ok=True)

# per-task accumulators
_REC = defaultdict(lambda: {"traj_len": [], "start_frame": [], "terminal_frame": [],
                             "running_steps": [], "success": [], "end_final_dist": [], "end_final_rot_deg": [], "min_final_rot_deg": []})
_PER_ENV_DEMO = None
_PER_ENV_START = None
_PER_ENV_TRAJ = None
_HAS_STARTED = None
_PATCH_DONE = False

print(f"[uniform-rec] inject loaded OUT={OUT_DIR} TARGET={TARGET}", flush=True)

def _save():
    for task, rec in _REC.items():
        safe = task.replace("/", "__").replace("\\", "__").replace(" ", "_").replace(":", "_")
        out = {"task": task, **rec}
        path = os.path.join(OUT_DIR, "per_task", f"{safe}.json")
        with open(path, "w") as f:
            json.dump(out, f)
    print(f"[uniform-rec] SAVED {sum(len(r['success']) for r in _REC.values())} eps "
          f"across {len(_REC)} tasks -> {OUT_DIR}/per_task/", flush=True)
atexit.register(_save)


def _apply_patch():
    global _PATCH_DONE, _PER_ENV_DEMO, _PER_ENV_START, _PER_ENV_TRAJ, _HAS_STARTED
    if _PATCH_DONE:
        return
    if "isaacgym" not in sys.modules:
        return
    try:
        import torch as _t
        from maniptrans_envs.lib.envs.tasks.dexhandmanip_sh import DexHandManipRHEnv as EnvCls
    except Exception:
        return

    orig_reset_idx = EnvCls.reset_idx

    def patched_reset_idx(self, env_ids):
        global _PER_ENV_DEMO, _PER_ENV_START, _PER_ENV_TRAJ, _HAS_STARTED
        if _PER_ENV_DEMO is None or _PER_ENV_DEMO is None or len(_PER_ENV_DEMO) != self.num_envs:
            _PER_ENV_DEMO = [self.dataIndices[i % len(self.dataIndices)] for i in range(self.num_envs)]
            _PER_ENV_START = _t.zeros(self.num_envs, dtype=_t.long, device=self.device)
            _PER_ENV_TRAJ = _t.zeros(self.num_envs, dtype=_t.long, device=self.device)
            _HAS_STARTED = _t.zeros(self.num_envs, dtype=_t.bool, device=self.device)
            print(f"[uniform-rec] N={self.num_envs} demos={len(self.dataIndices)}", flush=True)

        # ---- BEFORE: capture terminal info for env_ids that have a running episode ----
        # progress_buf at this moment = terminal absolute frame
        # running_progress_buf at this moment = episode length in steps
        try:
            done_with_prior = env_ids[_HAS_STARTED[env_ids]]
            if len(done_with_prior) > 0:
                term = self.progress_buf[done_with_prior].cpu().numpy().tolist()
                run  = self.running_progress_buf[done_with_prior].cpu().numpy().tolist()
                succ = self.success_buf[done_with_prior].cpu().numpy().astype(bool).tolist() \
                       if hasattr(self, "success_buf") else [False] * len(done_with_prior)
                # ---- end_final_dist = ||current obj_pos - demo final obj_pos|| ----
                # Read current obj position from env's state buf
                try:
                    cur_obj_pos = self.states["manip_obj_pos"][done_with_prior]
                    seq_lens = self.demo_data["seq_len"][done_with_prior].long()
                    # demo final obj_pos = obj_trajectory[env_id, seq_len-1, :3, 3]
                    final_idx = (seq_lens - 1).clamp(min=0)
                    final_obj_pos = self.demo_data["obj_trajectory"][done_with_prior, final_idx, :3, 3]
                    edist = _t.norm(cur_obj_pos - final_obj_pos, dim=-1).cpu().numpy().tolist()
                    # Also compute rotation diff to demo final
                    try:
                        cur_obj_quat = self.states["manip_obj_quat"][done_with_prior]
                        from isaacgym.torch_utils import quat_mul, quat_conjugate
                        final_obj_rotmat = self.demo_data["obj_trajectory"][done_with_prior, final_idx, :3, :3]
                        from main.utils.torch_jit_utils import rotmat_to_quat
                        final_obj_quat = rotmat_to_quat(final_obj_rotmat)
                        final_obj_quat = final_obj_quat[:, [1, 2, 3, 0]]  # xyzw
                        diff = quat_mul(final_obj_quat, quat_conjugate(cur_obj_quat))
                        w = diff[:, 3].abs().clamp(max=1.0)
                        rot_rad = 2.0 * _t.acos(w)
                        rot_deg = (rot_rad * 180.0 / 3.141592653589793).cpu().numpy().tolist()
                        edeg = rot_deg
                    except Exception as e2:
                        print(f"[uniform-rec] rot err: {e2}", flush=True)
                        edeg = [-1.0] * len(done_with_prior)
                except Exception as e:
                    print(f"[uniform-rec] end_dist err: {e}", flush=True)
                    edist = [-1.0] * len(done_with_prior)
                # pull pre-stored start/traj
                start = _PER_ENV_START[done_with_prior].cpu().numpy().tolist()
                traj  = _PER_ENV_TRAJ[done_with_prior].cpu().numpy().tolist()
                eids  = done_with_prior.cpu().numpy().tolist()
                for k, ei in enumerate(eids):
                    demo = _PER_ENV_DEMO[ei]
                    r = _REC[demo]
                    r["traj_len"].append(int(traj[k]))
                    r["start_frame"].append(int(start[k]))
                    r["terminal_frame"].append(int(term[k]))
                    r["running_steps"].append(int(run[k]))
                    r["success"].append(bool(succ[k]))
                    r["end_final_dist"].append(float(edist[k]))
                    r["end_final_rot_deg"].append(float(edeg[k]) if k < len(edeg) else -1.0)
                    r["min_final_rot_deg"].append(-1.0)  # not tracked, placeholder
        except Exception as e:
            print(f"[uniform-rec] capture-before err: {e}", flush=True)

        # ---- call orig reset (which sets progress_buf = new seq_idx) ----
        orig_reset_idx(self, env_ids)

        # ---- AFTER: read new start = progress_buf for those envs ----
        try:
            _PER_ENV_START[env_ids] = self.progress_buf[env_ids].clone()
            _PER_ENV_TRAJ[env_ids] = self.demo_data["seq_len"][env_ids].long().clone()
            _HAS_STARTED[env_ids] = True
        except Exception as e:
            print(f"[uniform-rec] capture-after err: {e}", flush=True)

        # ---- progress + exit check ----
        per_demo_count = defaultdict(int)
        for d, rec in _REC.items():
            per_demo_count[d] = len(rec["success"])
        if per_demo_count:
            min_n = min(per_demo_count.values()) if len(per_demo_count) == len(self.dataIndices) else 0
            tot = sum(per_demo_count.values())
            if tot % 256 == 0 or min_n >= TARGET:
                print(f"[uniform-rec] eps={tot} min_per_demo={min_n}/{TARGET}", flush=True)
            if min_n >= TARGET:
                print(f"[uniform-rec] DONE — all demos {TARGET}+ eps", flush=True)
                _save()
                sys.exit(0)

    EnvCls.reset_idx = patched_reset_idx
    _PATCH_DONE = True
    print(f"[uniform-rec] patched DexHandManipRHEnv.reset_idx", flush=True)


def _poll():
    for _ in range(1200):
        _apply_patch()
        if _PATCH_DONE:
            return
        time.sleep(0.5)

threading.Thread(target=_poll, daemon=True).start()
