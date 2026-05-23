# Running ManipTrans on RoboTool-Batch Data (Sharpa / Inspire)

Pipeline for training ManipTrans imitation + residual policies on the
`robotool_batch` dataset for either the **Sharpa** or **Inspire** dexterous
hand. Sequences are indexed as `rt/{task}/{exp}` (e.g. `rt/blue_cup/blue_cup_1`)
with optional augmentation tags `rt/{task}/{exp}@{aug}`.

## 1. Data layout

The loader (`main/dataset/robotool_batch_dataset_dexhand.py`) now reads
everything from inside this repo's `data/` directory:

```
ManipTrans/data/robotool_batch/
├── models/
│   └── {object_id}/cleaned_mesh_10000.obj      # (and optional tool.usd / .urdf)
└── {task}/
    └── {exp}/
        ├── mano_joints.pkl                     # required (corrected/optimized variants also accepted)
        └── meta.json                           # contains `object_ids`, `z_bottom_offset`, etc.
```

Defaults (`DEFAULT_SHARPA_BATCH_DIR`, `DEFAULT_MANIPTRANS_RETARGET_DIR`):

- read demos + meshes from `ManipTrans/data/robotool_batch/`
- write retargeting outputs to `ManipTrans/data/retargeting/robotool_batch/mano2{dexhand}/{task}/{exp}@{aug}.pkl`

Override via the loader kwargs `data_dir=...` / `retargeting_dir=...` if your
data lives elsewhere.

## 2. Retargeting MANO → dex hand

Per-sequence retargeting uses the smart optimizer; output goes into
`data/retargeting/robotool_batch/mano2{dexhand}/...` automatically.

```bash
# Sharpa, right hand
python main/dataset/mano2dexhand_smart.py \
    --data_idx rt/blue_cup/blue_cup_1 --dexhand sharpa --side right \
    --iter 7000 --headless

# Sharpa, left hand
python main/dataset/mano2dexhand_smart.py \
    --data_idx rt/blue_cup/blue_cup_1 --dexhand sharpa --side left \
    --iter 7000 --headless

# Inspire (swap --dexhand)
python main/dataset/mano2dexhand_smart.py \
    --data_idx rt/blue_cup/blue_cup_1 --dexhand inspire --side right \
    --iter 7000 --headless
```

Glob fan-out is supported (`rt/blue_cup/*`) — see `expand_rt_indices` in the
loader; pass the expanded indices through `--data_idx`.

## 3. Imitation policy (single hand)

```bash
# Sharpa RH imitator
python main/rl/train.py dexhand=sharpa task=DexHandImitator side=RH \
    headless=true num_envs=4096 test=false randomStateInit=true \
    "dataIndices=[rt/blue_cup/blue_cup_1,rt/blue_cup/blue_cup_2]" \
    learning_rate=2e-4 actionsMovingAverage=0.4 usePIDControl=False \
    early_stop_epochs=2000 experiment=sharpa_RH_rt_imitation wandb_activate=true

# Sharpa LH imitator (same data list with side=LH)
python main/rl/train.py dexhand=sharpa task=DexHandImitator side=LH ...

# Inspire: dexhand=inspire; use the shipped base checkpoints if you skip
# pretraining: assets/imitator_rh_inspire.pth / assets/imitator_lh_inspire.pth
```

Inspire ships with pretrained imitation checkpoints (`main/cfg/config.yaml`:
`rh_base_model_checkpoint=assets/imitator_rh_inspire.pth`,
`lh_base_model_checkpoint=assets/imitator_lh_inspire.pth`); Sharpa requires
training the imitators first, then plug their `runs/.../nn/*.pth` paths into
the residual stage.

## 4. Residual bimanual policy

Once both `RH` and `LH` imitators exist, train the residual `BiH` policy:

```bash
python main/rl/train.py task=ResDexHand dexhand=sharpa side=BiH \
    headless=true num_envs=4096 learning_rate=2e-4 test=false randomStateInit=true \
    rh_base_model_checkpoint=runs/sharpa_RH_rt_imitation__<ts>/nn/sharpa_RH_rt_imitation.pth \
    lh_base_model_checkpoint=runs/sharpa_LH_rt_imitation__<ts>/nn/sharpa_LH_rt_imitation.pth \
    "dataIndices=[rt/blue_cup/blue_cup_1]" \
    early_stop_epochs=2000 actionsMovingAverage=0.4 \
    experiment=ResBiH_rt_blue_cup_sharpa wandb_activate=true
```

For Inspire substitute `dexhand=inspire` and the shipped base checkpoints.

## 5. Evaluation / visualization

Set `test=true headless=false num_envs=4`, point `checkpoint=...` at the
residual run, and reuse the same `dataIndices`:

```bash
python main/rl/train.py task=ResDexHand dexhand=sharpa side=BiH \
    test=true headless=false num_envs=4 randomStateInit=false \
    "dataIndices=[rt/blue_cup/blue_cup_1]" \
    rh_base_model_checkpoint=... lh_base_model_checkpoint=... \
    checkpoint=runs/ResBiH_rt_blue_cup_sharpa__<ts>/nn/ResBiH_rt_blue_cup_sharpa.pth
```

## 6. Notes & gotchas

- The factory routes any index starting with `rt/` or `rt_` to the
  `robotool_batch` loader (`main/dataset/factory.py`); `rt_` is the legacy form
  and is auto-normalized to `rt/{task}/{exp}`.
- The loader prefers `mano_joints_corrected.pkl` → `mano_joints_optimized.pkl`
  → `mano_joints.pkl` when multiple are present.
- Augmented retargets (`@{aug_tag}`) are auto-discovered in the retargeting
  dir; `dataset.expand_with_all_aug([...])` fans a base key out to every aug.
- Set `prefer_usd=True` only if your IsaacGym build has the Omniverse USD
  plugin; otherwise the loader generates a `.urdf` wrapper from
  `cleaned_mesh_10000.obj` on demand (`generate_urdf_from_obj`).
