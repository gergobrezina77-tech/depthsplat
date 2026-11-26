# A2 WandB Logging Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Approach 2 training logs to WandB (shared team project) in addition to the local TensorBoard files, and the existing TB runs are backfilled into WandB.

**Architecture:** A new module `src/approach2/loggers.py` builds the Lightning logger list from one switch `approach2.logger` and the existing upstream `wandb:` config block, and fans image logs out to every logger. `src/approach2/train.py` and `src/approach2/validation.py` get one-line hooks; upstream files are untouched.

**Tech Stack:** pytorch_lightning 2.4.0 (`WandbLogger`, `TensorBoardLogger` via `TensorBoardImageLogger`), wandb 0.17.7 (both already in the venv), Hydra/OmegaConf.

**Spec:** no separate spec; the decisions agreed in chat (2026-11-25) are recorded under Global Constraints.

## Global Constraints

- `approach2.logger` takes exactly `"tensorboard"`, `"wandb"`, `"both"`; dataclass default `"tensorboard"` (old configs/tests unchanged); `config/approach2/re10k_small.yaml` sets `"both"`.
- WandB settings come from the existing `wandb:` block (`entity`, `project`, `mode`, `id`, `tags`); `re10k_small.yaml` sets `entity: <ENTITY>`, `project: <PROJECT>`, `mode: online` (values from the user, filled in before Task 2).
- Run name = `Path(output_dir).name` (the experiment config's `wandb.name` is just `re10k`, useless as a run name).
- Tags = `wandb.tags` + `["a2", <head_mode>, "<num_context_views>v"]`.
- Upload config, metrics and images only: no `log_code`, `log_model=False`. Full resolved Hydra config goes to `log_hyperparams`.
- WandB files go under `<output_dir>/wandb/`. TB files stay at `<output_dir>/tensorboard/` as today.
- Scope: Approach 2 only. A1 (`model_wrapper_a1.py:157`) is a later follow-up.
- Tests never touch the network: use `mode="offline"` or `"disabled"`.
- GPU work: `scripts/gpu_job.sh` from the checkout that runs it; env vars go inside the command (`env VAR=... cmd`), never as a prefix to `gpu_job.sh` (tmux drops them).
- **Blocker:** the user runs `poetry run wandb login` in their own terminal before Task 2 Step 5 and Task 3; check with `grep -c api.wandb.ai ~/.netrc` (expect `1`).

## Review Focus

- Not logged in / no network with `logger=both`: the run must fail at startup with wandb's error, not after training; `wandb.mode=offline` must still work (pinned by Task 1 `test_offline_needs_no_login`).
- Resume with `checkpointing.load=... wandb.id=<id>`: curves continue in the same WandB run (Task 1 `test_wandb_id_resumes`).
- Two loggers: images must reach both, not only `trainer.logger` (= first logger) (Task 1 `test_log_image_all_fans_out`).
- `logger=tensorboard` must behave exactly like today: same dir `tensorboard/`, no wandb dir created (Task 1 `test_tensorboard_only`).
- Unknown switch value fails at config load, not at trainer start (Task 1 `test_rejects_unknown_values` case).

---

### Task 1: Logger factory, image fan-out, config switch

**Files:**
- Modify: `src/approach2/config.py` (add field + validation)
- Create: `src/approach2/loggers.py`
- Test: `tests/approach2/test_config.py` (extend), `tests/approach2/test_loggers.py` (new)

**Interfaces:**
- Produces: `Approach2Cfg.logger: str = "tensorboard"`
- Produces: `build_loggers(cfg_dict: DictConfig, a2_cfg: Approach2Cfg, output_dir: Path) -> list[Logger]` — TB logger first (as today: `TensorBoardImageLogger(save_dir=output_dir, name="tensorboard", version="")`), then `WandbLogger(entity=..., project=..., name=output_dir.name, save_dir=output_dir, mode=..., tags=..., log_model=False, id=wandb.id, resume="allow" if id else None)`; calls `log_hyperparams(OmegaConf.to_container(cfg_dict, resolve=True))` on each.
- Produces: `log_image_all(module: LightningModule, key: str, images: list, step: int, caption: list[str] | None = None) -> None` — calls `log_image` on every logger in `module.loggers`.

- [ ] **Step 1: Write the failing tests**

`tests/approach2/test_config.py`: add `("logger", "mlflow")` to the `test_rejects_unknown_values` parametrize list, and

```python
def test_logger_default():
    assert load_approach2_cfg(OmegaConf.create({})).logger == "tensorboard"
```

`tests/approach2/test_loggers.py` (compose cfg like `test_config.test_yaml_composes` with overrides `["+experiment=re10k", "+approach2=re10k_small", f"output_dir={tmp_path}"]`, then set `wandb.mode=offline` and the `approach2.logger` under test):

```python
def test_tensorboard_only(tmp_path):        # logger=tensorboard
    loggers = build_loggers(cfg, a2_cfg, tmp_path)
    assert [type(l).__name__ for l in loggers] == ["TensorBoardImageLogger"]
    assert not (tmp_path / "wandb").exists()

def test_both_order_name_tags(tmp_path):    # logger=both, head_mode=refine
    tb, wb = build_loggers(cfg, a2_cfg, tmp_path)
    assert isinstance(tb, TensorBoardImageLogger) and isinstance(wb, WandbLogger)
    assert wb._wandb_init["name"] == tmp_path.name
    assert {"a2", "refine", "2v", "re10k"} <= set(wb._wandb_init["tags"])

def test_offline_needs_no_login(tmp_path, monkeypatch):  # logger=wandb, mode=offline
    monkeypatch.setenv("WANDB_API_KEY", "")
    (wb,) = build_loggers(cfg, a2_cfg, tmp_path)
    wb.experiment  # creates the offline run
    assert (tmp_path / "wandb").exists()
    assert wb.experiment.config["approach2"]["logger"] == "wandb"

def test_wandb_id_resumes(tmp_path):        # logger=wandb, wandb.id=abc123
    (wb,) = build_loggers(cfg, a2_cfg, tmp_path)
    assert wb._wandb_init["id"] == "abc123" and wb._wandb_init["resume"] == "allow"

def test_log_image_all_fans_out():
    a, b = MagicMock(), MagicMock()
    module = SimpleNamespace(loggers=[a, b])
    log_image_all(module, "comparison", ["img"], step=7, caption=["s0"])
    for lg in (a, b):
        lg.log_image.assert_called_once_with("comparison", ["img"], step=7, caption=["s0"])
```

Call `wandb.finish()` in a fixture teardown so offline runs don't leak between tests.

- [ ] **Step 2: Run tests to verify they fail**

Run: `poetry run python -m pytest tests/approach2/test_config.py tests/approach2/test_loggers.py -q`
Expected: FAIL (`ImportError: cannot import name 'build_loggers'`, `logger` attribute missing).

- [ ] **Step 3: Implement**

`config.py`: field `logger: str = "tensorboard"  # "tensorboard", "wandb" or "both"`, plus a check in `load_approach2_cfg` in the style of the existing two (`ValueError` naming the key and the bad value).
`loggers.py`: `build_loggers` and `log_image_all` per the Interfaces block. Lightning keeps the first logger as `trainer.logger`, so TB stays first.

- [ ] **Step 4: Run tests to verify they pass**

Run: `poetry run python -m pytest tests/approach2/ -q` (CPU tests only need no lock; if any GPU test runs, wrap in `flock /tmp/depthsplat_gpu.lock`)
Expected: all pass, including every existing A2 test.

- [ ] **Step 5: Commit**

```bash
git add src/approach2/config.py src/approach2/loggers.py tests/approach2/test_config.py tests/approach2/test_loggers.py
git commit -m "feat(approach2): add TensorBoard/WandB logger factory and image fan-out"
```

### Task 2: Wire into training, set defaults, smoke run

**Files:**
- Modify: `src/approach2/train.py:11,49` (import + `logger=build_loggers(cfg_dict, a2_cfg, output_dir)`; drop the now unused `TensorBoardImageLogger` import)
- Modify: `src/approach2/validation.py:46` (`wrapper.logger.log_image(...)` → `log_image_all(wrapper, ...)`, same args)
- Modify: `config/approach2/re10k_small.yaml` (`approach2.logger: both`; `wandb:` block `entity: <ENTITY>`, `project: <PROJECT>`, `mode: online`)
- Test: `tests/approach2/test_config.py::test_yaml_composes` (extend)

**Interfaces:**
- Consumes: `build_loggers`, `log_image_all` from Task 1.

- [ ] **Step 1: Write the failing test** — in `test_yaml_composes` add
  `assert load_approach2_cfg(cfg_dict).logger == "both" and cfg_dict.wandb.mode == "online"`.
- [ ] **Step 2: Run it, expect FAIL** (`logger == "tensorboard"`): `poetry run python -m pytest tests/approach2/test_config.py -q`
- [ ] **Step 3: Implement** the three edits above.
- [ ] **Step 4: Run** `poetry run python -m pytest tests/approach2/ -q` → all pass.
- [ ] **Step 5: Smoke run (needs login, GPU)** — check `nvidia-smi --query-compute-apps=pid,used_memory --format=csv` first, then:

```bash
scripts/gpu_job.sh a2_smoke_wandb outputs/approach2/smoke_wandb.log scripts/a2_train.sh outputs/approach2/smoke_wandb \
  approach2.head_mode=refine approach2.precision=16-mixed trainer.max_steps=20 trainer.val_check_interval=20 \
  checkpointing.every_n_train_steps=20 "wandb.tags=[smoke]"
```

Expected: log ends `exit=0`; `outputs/approach2/smoke_wandb/{tensorboard,wandb}` both exist; via `wandb.Api().runs("<ENTITY>/<PROJECT>", filters={"display_name": "smoke_wandb"})` the run has `config["approach2"]["head_mode"] == "refine"`, history keys include `train/psnr_masked` and `val/psnr@1.0`, and a `comparison` image file.

- [ ] **Step 6: Commit**

```bash
git add src/approach2/train.py src/approach2/validation.py config/approach2/re10k_small.yaml tests/approach2/test_config.py
git commit -m "feat(approach2): log training to WandB and TensorBoard"
```

- [ ] **Step 7: Update `CLAUDE.md`** (gitignored, edit in `~/projects/depthsplat` only, no commit): Rules line "observability ... with tensorboard" → "TensorBoard (local) + WandB (`<ENTITY>/<PROJECT>`), switch `approach2.logger`"; Running: the `env VAR=...` rule for `gpu_job.sh`.

### Task 3: Backfill existing TensorBoard runs

**Files:** none in the repo (one-off commands; results live in WandB).

- [ ] **Step 1: Sync** each TB dir (in `~/projects/depthsplat-a2/outputs/approach2/`): `refine_re10k_30k`, `refine_re10k_6v_acc6_30k`, `refine_re10k_6v_t2_acc4_30k`, `refine_dl3dv_6v_t2_acc3_30k`:

```bash
poetry run wandb sync --sync-tensorboard -e <ENTITY> -p <PROJECT> <run>/tensorboard
```

- [ ] **Step 2: Name and tag** each synced run via `wandb.Api()`: `run.name = "<run dir name>"`, `run.tags += ["backfill", "a2"]`, `run.update()`.
- [ ] **Step 3: Verify** each backfilled run has `val/psnr@1.0` with the same number of points as in TB (RE10K 6v_t2_acc4: 29) and its last value matches (`24.00` for `refine_re10k_6v_t2_acc4_30k`).
