"""Local mp4 video recorder — monkey-patches WandbVideoCaptureWrapper to:
  - Save mp4 files locally (no wandb dependency)
  - Cap by total videos (env VIDEO_MAX_EPS), not by successful videos
Activate via env VIDEO_OUT_DIR. Defers torch / wandb_utils import (must NOT
import torch before isaacgym). Uses a background poller that retries the
patch every 0.5s until it succeeds.
"""
import os, sys, threading, time

VIDEO_OUT = os.environ["VIDEO_OUT_DIR"]
MAX_EPS = int(os.environ.get("VIDEO_MAX_EPS", 30))
FPS = int(os.environ.get("VIDEO_FPS", 10))
os.makedirs(VIDEO_OUT, exist_ok=True)
_LOG = os.path.join(VIDEO_OUT, "video_log.csv")
open(_LOG, "w").write("video_idx,env_idx,status,n_frames\n")

print(f"[video-rec] inject loaded OUT={VIDEO_OUT} MAX={MAX_EPS}", flush=True)

_counter = {"n": 0}
_patched = {"done": False}


def _apply_patch():
    if _patched["done"]:
        return
    # do NOT import torch before isaacgym
    if "isaacgym" not in sys.modules:
        return
    try:
        import torch  # noqa: F401
        import imageio  # noqa: F401
        import importlib
        wu = importlib.import_module("lib.utils.wandb_utils")
    except Exception:
        return
    Wrap = wu.WandbVideoCaptureWrapper

    def patched_step(self, action):
        import gym, torch, imageio
        obs, reward, done, info = gym.Wrapper.step(self, action)
        for i, idx in enumerate(self._rcd_idxs):
            self._videos[i].append(self.env.camera_obs[idx].clone())
        if torch.any(done):
            for i, idx in enumerate(self._rcd_idxs):
                if done[idx]:
                    if _counter["n"] >= MAX_EPS:
                        print(f"[video-rec] reached MAX_EPS={MAX_EPS}, exit", flush=True)
                        sys.exit(0)
                    vid = torch.stack(self._videos[i])[..., :-1].to(torch.uint8).detach().cpu().numpy()
                    succ = bool(self.env.success_buf[idx].item()) if hasattr(self.env, "success_buf") else False
                    fail = bool(self.env.failure_buf[idx].item()) if hasattr(self.env, "failure_buf") else False
                    status = "success" if succ else ("failure" if fail else "timeout")
                    fn = os.path.join(VIDEO_OUT, f"video_{_counter['n']:03d}_env{idx}_{status}.mp4")
                    imageio.mimsave(fn, vid, fps=FPS, codec="libx264", quality=8)
                    with open(_LOG, "a") as f:
                        f.write(f"{_counter['n']},{idx},{status},{len(vid)}\n")
                    print(f"[video-rec] saved {fn} T={len(vid)} status={status}", flush=True)
                    _counter["n"] += 1
                    self._videos[i] = []
        return obs, reward, done, info

    Wrap.step = patched_step
    _patched["done"] = True
    print(f"[video-rec] patched WandbVideoCaptureWrapper.step -> local mp4", flush=True)


def _poll():
    for _ in range(1200):  # 10 min max
        _apply_patch()
        if _patched["done"]:
            return
        time.sleep(0.5)
    print("[video-rec] FATAL: failed to patch after 10min", flush=True)

threading.Thread(target=_poll, daemon=True).start()
