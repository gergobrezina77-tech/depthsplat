# Approach 3 Transformer Head Ladder Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One config-driven `TransformerHead` that implements ladder rungs R1-R5 as drop-in
replacements for the A2 U-Net refine head, plus the `k` plumbing, rung configs and overfit script.

**Architecture:** New package `src/approach3/` holds the head (budget embedding, block, head,
config). A2's wrapper keeps owning training/val/eval; a new `approach2.head_arch=transformer`
setting puts a `TransformerHead` where the `ScoreHead` was (same attribute `score_head`, so freezing
and checkpointing are unchanged). When the head takes `k`, `k` is chosen before the encoder call
and passed through the refine hook.

**Tech Stack:** PyTorch 2.4.0 (`F.scaled_dot_product_attention`, `torch.nn.attention.sdpa_kernel`),
PyTorch Lightning, Hydra, dacite, pytest. Run everything with `poetry run` from
`~/projects/depthsplat-a3` (branch `approach3-transformer-head`).

**Spec:** `docs/superpowers/specs/2026-12-13-approach-3-transformer-ladder-design.md`

## Global Constraints

- DepthSplat stays frozen; only `score_head.*` is trainable (`PREFIX = "score_head."`).
- Head contract: input `[BV, 38, H, W]` (37 raw channels + log-depth), output `[BV, 38, H, W]`,
  channels 0-36 = residual (exactly zero at init), channel 37 = score.
- Defaults: `dim=128`, `depth=4`, `heads=4`, `patch=8`, `stem_channels=32`, `score_after=2`,
  `n_freqs=16`, `mlp_ratio=4`, `max_views=16`.
- On CUDA, attention must run with `sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)` only (raise, never
  fall back to the math kernel). On CPU use the default backend selection.
- `head_arch=transformer` requires `head_mode=refine`.
- `head_arch=unet` (default) must behave exactly as today: the whole existing A2 test suite passes.
- Test files are named `tests/approach3/test_a3_*.py` (test dirs have no `__init__.py`, so
  basenames must be unique across `tests/`).
- CPU tests: `CUDA_VISIBLE_DEVICES= poetry run pytest <files> -q`. GPU tests wait for the shared
  GPU lock (R0 holds it until ~19:15): `flock /tmp/depthsplat_gpu.lock poetry run pytest <files> -q`.
- No training runs (smoke or overfit) are started without the user's go-ahead.
- Code style: match `src/approach2/` (type hints, short comments, double quotes).

## Review Focus

1. **Silent math-kernel fallback on CUDA** at 10 views: must raise, not use +1 GB per block. Test in Task 2 (GPU).
2. **`k` missing for a `k`-aware head** (eval warm-up, `export_3d`, any caller of `wrapper.scores(batch)`): must raise a clear `ValueError`, not run with a stale `k`. Tests in Tasks 3 and 5.
3. **Stale `head_kwargs` on the hook** after a pass: a later pass (e.g. `frozen_gaussians`, the next val budget) must not reuse an old `k`. Test in Task 5.
4. **Loading a checkpoint with a different head** (U-Net ckpt into transformer, or R3 ckpt with R4 config): must raise with the mismatching key named. Test in Task 5.
5. **View count not dividing the batch** or above `max_views` for all-view rungs: must raise. Test in Task 3.

---

### Task 1: Config: `TransformerHeadCfg` and `head_arch`

**Files:**
- Create: `src/approach3/__init__.py` (empty), `src/approach3/config.py`
- Modify: `src/approach2/config.py` (add `head_arch`, validate it)
- Test: `tests/approach3/test_a3_config.py`

**Interfaces:**
- Produces:
  - `@dataclass TransformerHeadCfg` with fields `dim: int = 128`, `depth: int = 4`, `heads: int = 4`,
    `patch: int = 8`, `stem_channels: int = 32`, `score_after: int = 2`, `mlp_ratio: int = 4`,
    `n_freqs: int = 16`, `max_views: int = 16`, `cond: str = "none"` (`none | token | adaln`),
    `k_target: str = "none"` (`none | residual | all`),
    `scope: list[str] = ["per_view"] * 4` (`per_view | all_view`, one per block).
  - `TransformerHeadCfg.k_blocks() -> list[bool]`: per block, whether `k` is active
    (`none`: all False; `residual`: True for blocks `>= score_after`; `all`: all True).
  - `TransformerHeadCfg.takes_k -> bool` (property): `k_target != "none"`.
  - `load_approach3_cfg(cfg_dict: DictConfig) -> TransformerHeadCfg`: reads the `approach3:` key
    (missing key → defaults), validates.
  - `Approach2Cfg.head_arch: str = "unet"` (`unet | transformer`).

- [ ] **Step 1: Write the failing tests**

```python
def test_defaults_are_r1():
    cfg = load_approach3_cfg(OmegaConf.create({}))
    assert (cfg.dim, cfg.depth, cfg.heads, cfg.patch, cfg.score_after) == (128, 4, 4, 8, 2)
    assert cfg.scope == ["per_view"] * 4 and not cfg.takes_k and cfg.k_blocks() == [False] * 4

def test_k_blocks():
    mk = lambda t: load_approach3_cfg(OmegaConf.create({"approach3": {"cond": "token", "k_target": t}}))
    assert mk("residual").k_blocks() == [False, False, True, True]
    assert mk("all").k_blocks() == [True] * 4

@pytest.mark.parametrize("bad", [
    {"cond": "token", "k_target": "none"},        # k input without k target
    {"cond": "none", "k_target": "all"},          # k target without k input
    {"cond": "film"},
    {"k_target": "score"},
    {"scope": ["per_view"] * 3},                  # length != depth
    {"scope": ["per_view", "global", "per_view", "per_view"]},
    {"score_after": 0}, {"score_after": 5},       # must be in [1, depth]
    {"dim": 130},                                 # dim % heads != 0 ... and head dim % 8 != 0
])
def test_invalid_raises(bad):
    with pytest.raises(ValueError):
        load_approach3_cfg(OmegaConf.create({"approach3": bad}))

def test_head_arch():
    assert load_approach2_cfg(OmegaConf.create({})).head_arch == "unet"
    with pytest.raises(ValueError):
        load_approach2_cfg(OmegaConf.create({"approach2": {"head_arch": "vit"}}))
    with pytest.raises(ValueError):  # transformer needs refine mode
        load_approach2_cfg(OmegaConf.create({"approach2": {"head_arch": "transformer", "head_mode": "score"}}))
```

- [ ] **Step 2: Run, expect FAIL** (`ModuleNotFoundError: src.approach3`)

Run: `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3/test_a3_config.py -q`

- [ ] **Step 3: Implement** `src/approach3/config.py` and the `head_arch` field + checks in
  `load_approach2_cfg`, following the dacite/`from_dict` pattern of `src/approach2/config.py`.
  Head dim (`dim // heads`) must be a multiple of 8 (memory-efficient kernel requirement).

- [ ] **Step 4: Run, expect PASS**, plus the A2 config tests:
  `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3/test_a3_config.py tests/approach2/test_config.py -q`

- [ ] **Step 5: Commit** `feat(approach3): add transformer head config and head_arch`

---

### Task 2: Budget embedding, attention and block

**Files:**
- Create: `src/approach3/budget.py`, `src/approach3/blocks.py`
- Test: `tests/approach3/test_a3_blocks.py`

**Interfaces:**
- Produces:
  - `class BudgetEmbedding(nn.Module)`: `__init__(dim: int, n_freqs: int = 16)`,
    `forward(k: Tensor) -> Tensor` (`[n] -> [n, dim]`). Feature: `u = -log(k) / log(100)`
    (k = 1 → 0, k = 0.01 → 1); Fourier with frequencies `π · 2**linspace(0, 6, n_freqs)` →
    `[sin, cos]` plus `u` itself → `Linear(2·n_freqs + 1, dim)`, SiLU, `Linear(dim, dim)`.
  - `attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor`: SDPA; on CUDA inside
    `sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)`, on CPU plain.
  - `class Block(nn.Module)`: `__init__(dim: int, heads: int, mlp_ratio: int, adaln: bool)`,
    `forward(x: Tensor, c: Tensor | None) -> Tensor` with `x: [n, L, dim]`, `c: [n, dim]`
    (required iff `adaln`). Pre-LN: `x + attn(LN(x))`, `x + mlp(LN(x))`, GELU MLP.
    adaLN-zero (DiT): LNs without affine; `SiLU → Linear(dim, 6·dim)` from `c` gives
    `shift1, scale1, gate1, shift2, scale2, gate2`; `x + gate1 · attn(LN(x)·(1+scale1)+shift1)`,
    same for the MLP; that Linear is zero-initialized. The block does not know about views:
    the head reshapes sequences for all-view attention.

- [ ] **Step 1: Write the failing tests**

```python
def test_budget_embedding_distinct_and_finite():
    emb = BudgetEmbedding(32)
    out = emb(torch.tensor([0.01, 0.05, 0.1, 0.25, 1.0]))
    assert out.shape == (5, 32) and torch.isfinite(out).all()
    assert torch.cdist(out, out).masked_fill(torch.eye(5, dtype=bool), 1).min() > 1e-4

def test_adaln_block_is_identity_at_init():
    blk = Block(32, 4, 4, adaln=True)
    x, c = torch.randn(3, 10, 32), torch.randn(3, 32)
    torch.testing.assert_close(blk(x, c), x)

def test_adaln_block_needs_c():
    with pytest.raises(ValueError):
        Block(32, 4, 4, adaln=True)(torch.randn(1, 4, 32), None)

def test_plain_block_changes_x_and_is_per_sequence():
    blk = Block(32, 4, 4, adaln=False)
    x = torch.randn(2, 10, 32)
    y = blk(x, None)
    assert not torch.allclose(y, x)
    x2 = x.clone(); x2[1] += 1.0                      # sequences never mix
    torch.testing.assert_close(blk(x2, None)[0], y[0])

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_uses_efficient_kernel_only():
    # fp16 at the R1 10-view token count runs; a shape the efficient kernel rejects (head dim 260,
    # not a multiple of 8) raises instead of falling back to the math kernel.
    q = torch.randn(10, 4, 1793, 32, device="cuda", dtype=torch.float16)
    assert attention(q, q, q).shape == q.shape
    bad = torch.randn(1, 1, 16, 260, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError):
        attention(bad, bad, bad)
```

- [ ] **Step 2: Run, expect FAIL** (import error)

Run: `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3/test_a3_blocks.py -q`

- [ ] **Step 3: Implement** `budget.py` and `blocks.py` with the interfaces above.

- [ ] **Step 4: Run CPU tests, expect PASS** (the CUDA test is skipped). Verify the head-dim-260
  case does raise on this torch build in the GPU run of Task 6; if the efficient kernel accepts it,
  swap in another rejected shape and note it in the test.

- [ ] **Step 5: Commit** `feat(approach3): add budget embedding and transformer block`

---

### Task 3: `TransformerHead`

**Files:**
- Create: `src/approach3/head.py`
- Test: `tests/approach3/test_a3_head.py`

**Interfaces:**
- Consumes: `TransformerHeadCfg` (Task 1), `BudgetEmbedding`, `Block` (Task 2).
- Produces: `class TransformerHead(nn.Module)`: `__init__(cfg: TransformerHeadCfg, in_channels: int = 38)`,
  `forward(x: Tensor, k: float | None = None, num_views: int = 1) -> Tensor`
  (`[BV, 38, H, W] -> [BV, 38, H, W]`).

Layout (spec "Head Package"):
- stem: `Conv3x3(38 → stem_channels)`, `GroupNorm(8)`, GELU → full-res skip.
- patchify: `Conv2d(stem_channels, dim, patch, stride=patch)`, plus fixed 2D sin-cos position
  (half the channels for rows, half for columns), plus a learned view embedding
  (`nn.Embedding(max_views, dim)`, std 0.02) **only if any block is `all_view`**.
- `k` (when `cfg.takes_k`): `BudgetEmbedding` once per forward → `[BV, dim]`.
  `cond=token`: the embedding is prepended as one token per view before the first block with `k`
  active, and stays to the end. `cond=adaln`: blocks with `k` active are `Block(adaln=True)` and
  get the embedding as `c`; the others are plain blocks.
- `all_view` blocks run on `[B, V·L, dim]` (reshape from `[B·V, L, dim]`, `c` taken per batch
  element), `per_view` blocks on `[B·V, L, dim]`.
- readouts (both drop the budget token): score after block `score_after`:
  `Linear(dim, patch²·16)`, pixel shuffle, concat skip, `Conv3x3(16 + stem → 1)`; residual after
  the last block: `Linear(dim, patch²·stem)`, pixel shuffle, concat skip,
  `Conv3x3(2·stem → 37)`, zero-initialized. Output `cat([residual, score], 1)`.
- Errors (`ValueError`): `H` or `W` not divisible by `patch`; `cfg.takes_k` and `k is None`;
  `BV % num_views != 0`; any `all_view` block and `num_views > max_views`.
- `k is not None` on a head without `k` is ignored (R1 runs through the same call path).

- [ ] **Step 1: Write the failing tests**

```python
RUNGS = {  # approach3 sections of R1-R5 (Task 4 turns these into config files)
    "r1": {},
    "r2": {"cond": "token", "k_target": "residual"},
    "r3": {"cond": "token", "k_target": "all"},
    "r4": {"cond": "adaln", "k_target": "all"},
    "r5": {"cond": "adaln", "k_target": "all", "scope": ["per_view", "all_view"] * 2},
}
SMALL = {"dim": 32, "heads": 4}  # CPU-sized; head dim 8

def make(rung, **kw):
    return TransformerHead(load_approach3_cfg(OmegaConf.create({"approach3": {**RUNGS[rung], **SMALL, **kw}})))

def x_in(bv=4, h=32, w=48):
    return torch.randn(bv, 38, h, w)

def randomize(head):  # leave init: zero-init parts would hide k effects
    with torch.no_grad():
        for p in head.parameters():
            p.add_(torch.randn_like(p) * 0.05)

@pytest.mark.parametrize("rung", RUNGS)
def test_shape_and_zero_residual_at_init(rung):
    out = make(rung)(x_in(), k=0.3, num_views=2)
    assert out.shape == (4, 38, 32, 48)
    assert torch.equal(out[:, :37], torch.zeros_like(out[:, :37]))

def test_r2_score_ignores_k_residual_uses_it():
    head = make("r2"); randomize(head); x = x_in()
    a, b = head(x, k=0.05, num_views=2), head(x, k=0.9, num_views=2)
    torch.testing.assert_close(a[:, 37], b[:, 37])
    assert not torch.allclose(a[:, :37], b[:, :37])

@pytest.mark.parametrize("rung", ["r3", "r4", "r5"])
def test_score_depends_on_k(rung):
    head = make(rung); randomize(head); x = x_in()
    assert not torch.allclose(head(x, k=0.05, num_views=2)[:, 37], head(x, k=0.9, num_views=2)[:, 37])

def test_r1_ignores_k():
    head = make("r1"); randomize(head); x = x_in()
    torch.testing.assert_close(head(x, num_views=2), head(x, k=0.5, num_views=2))

@pytest.mark.parametrize("rung", ["r2", "r3", "r4", "r5"])
def test_k_required(rung):
    with pytest.raises(ValueError):
        make(rung)(x_in(), num_views=2)

@pytest.mark.parametrize("rung,mixes", [("r4", False), ("r5", True)])
def test_view_mixing(rung, mixes):
    head = make(rung); randomize(head); x = x_in()
    x2 = x.clone(); x2[1] += 1.0                      # change view 1 of batch element 0
    same = torch.allclose(head(x, k=0.5, num_views=2)[0], head(x2, k=0.5, num_views=2)[0])
    assert same != mixes

@pytest.mark.parametrize("kw,call", [
    ({}, {"num_views": 3}),                               # BV=4 not divisible by 3
    ({"max_views": 2}, {"num_views": 4}),                 # all-view rung above max_views
])
def test_bad_views_raise(kw, call):
    with pytest.raises(ValueError):
        make("r5", **kw)(x_in(), k=0.5, **call)

def test_bad_resolution_raises():
    with pytest.raises(ValueError):
        make("r1")(x_in(h=30))

def test_default_size_close_to_unet():
    n = lambda r: sum(p.numel() for p in TransformerHead(load_approach3_cfg(OmegaConf.create({"approach3": RUNGS[r]}))).parameters())
    assert 1.3e6 < n("r1") < 1.7e6 and n("r4") < 2.1e6
```

- [ ] **Step 2: Run, expect FAIL** (import error)

Run: `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3/test_a3_head.py -q`

- [ ] **Step 3: Implement** `TransformerHead` per the layout above.

- [ ] **Step 4: Run, expect PASS**; print the five default parameter counts in the commit message
  body.

- [ ] **Step 5: Commit** `feat(approach3): add config-driven transformer head`

---

### Task 4: Rung configs and the ladder check

**Files:**
- Create: `config/approach3/r0.yaml` … `r5.yaml`
- Modify: `tests/approach3/test_a3_head.py` (load `RUNGS` from the YAML files instead of the dict)
- Test: `tests/approach3/test_a3_rungs.py`

**Interfaces:**
- Produces: Hydra group `+approach3=r<N>`, used **after** `+approach2=dl3dv_small`. Each file is
  `# @package _global_` and sets `approach2.head_mode: refine`, `approach2.precision: "16-mixed"`,
  `approach2.head_arch` (`unet` for r0, `transformer` for r1-r5), and for r1-r5 a full
  `approach3:` section (all fields written out, defaults included). Values as `RUNGS` in Task 3.

- [ ] **Step 1: Write the failing test**

```python
EXPECTED_DIFF = {  # rung -> approach3 keys that differ from the rung before (r1 vs. r0: new head)
    "r2": {"cond", "k_target"}, "r3": {"k_target"}, "r4": {"cond"}, "r5": {"scope"},
}

def rung(name):
    return OmegaConf.load(f"config/approach3/{name}.yaml")

def test_each_rung_changes_one_thing():
    for name, keys in EXPECTED_DIFF.items():
        prev = f"r{int(name[1]) - 1}"
        a, b = rung(prev).approach3, rung(name).approach3
        assert {k for k in b if a[k] != b[k]} == keys
        assert rung(prev).approach2 == rung(name).approach2

def test_r0_is_unet_r1_is_transformer():
    assert rung("r0").approach2.head_arch == "unet" and "approach3" not in rung("r0")
    assert rung("r1").approach2.head_arch == "transformer"

@pytest.mark.parametrize("name", ["r1", "r2", "r3", "r4", "r5"])
def test_rung_loads(name):
    load_approach3_cfg(rung(name))
```

(R2 → R3 changes `k_target` only; R3 → R4 changes `cond` only; R4 → R5 changes `scope` only. This
is the clean-ablation guarantee of the spec, pinned as a test.)

- [ ] **Step 2: Run, expect FAIL** (files missing)

Run: `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3/test_a3_rungs.py -q`

- [ ] **Step 3: Write the six YAML files**; switch `test_a3_head.py` to read the rung sections from them.

- [ ] **Step 4: Run all approach3 CPU tests, expect PASS**

Run: `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3 -q`

- [ ] **Step 5: Commit** `feat(approach3): add R0-R5 rung configs with a one-change-per-rung test`

---

### Task 5: Wire the head into A2 (hook, wrapper, checkpoints)

**Files:**
- Modify: `src/approach2/refine.py` (`RefineHook`), `src/approach2/model_wrapper_a2.py`
  (`__init__`, `scores`, `_scores_refine`, `on_save_checkpoint`), `src/approach2/build.py`
  (`check_head_mode`, head construction args), `src/approach2/train.py` (`check_head_mode` call)
- Test: `tests/approach3/test_a3_hook.py` (CPU), `tests/approach3/test_a3_wrapper.py` (GPU)

**Interfaces:**
- Consumes: `TransformerHead`, `TransformerHeadCfg`, `load_approach3_cfg`.
- Produces:
  - `RefineHook.head_kwargs: dict` (default `{}`), passed as `self.head(x, **self.head_kwargs)`;
    the hook resets it to `{}` after each use, enabled or not.
  - `ModelWrapperA2.__init__(..., a2_cfg, eval_data_cfg=None, a3_cfg: TransformerHeadCfg | None = None)`;
    for `head_arch=transformer`, `self.score_head = TransformerHead(a3_cfg)`.
  - `ModelWrapperA2.head_takes_k -> bool` (property).
  - `ModelWrapperA2.scores(batch, timings: dict | None = None, k: float | None = None)`: sets
    `refine_hook.head_kwargs = {"k": k, "num_views": v}` for the transformer head;
    `ValueError("... k-aware head needs k ...")` if `head_takes_k` and `k is None`.
  - Checkpoints gain `a2_head_arch` and, for the transformer, `a3_head_cfg` (`dataclasses.asdict`).
  - `check_head_mode(ckpt: dict, a2_cfg: Approach2Cfg, a3_cfg: TransformerHeadCfg | None, path: str) -> None`:
    keeps both existing checks; missing `a2_head_arch` means `unet`; raises on arch mismatch and on
    any differing `a3_head_cfg` field, naming the field.
  - `build_wrapper_a2` loads `a3_cfg` when `head_arch=transformer` and passes it on.

- [ ] **Step 1: Write the failing tests**

```python
# test_a3_hook.py (CPU): toy regressor/gaussian_head as tests/approach2/test_refine_hooks.py::_toy
def test_hook_passes_and_clears_kwargs():
    calls = []
    class Spy(nn.Module):
        def forward(self, x, **kw):
            calls.append(kw); return torch.zeros(x.shape[0], 38, *x.shape[2:])
    regressor, gaussian_head = nn.Identity(), nn.Conv2d(42, 37, 1)
    hook = RefineHook(gaussian_head, Spy(), DepthCapture(regressor))
    hook.head_kwargs = {"k": 0.25, "num_views": 2}
    gaussian_head(regressor(_x())); gaussian_head(regressor(_x()))
    assert calls == [{"k": 0.25, "num_views": 2}, {}]

def test_check_head_mode_mismatches():
    a3 = load_approach3_cfg(OmegaConf.load("config/approach3/r3.yaml"))
    a2 = Approach2Cfg(head_mode="refine", head_arch="transformer", head_norm=True)
    ok = {"a2_head_mode": "refine", "a2_head_norm": True, "a2_head_arch": "transformer", "a3_head_cfg": asdict(a3)}
    check_head_mode(ok, a2, a3, "x")
    with pytest.raises(ValueError, match="head_arch"):
        check_head_mode({**ok, "a2_head_arch": "unet"}, a2, a3, "x")
    with pytest.raises(ValueError, match="head_arch"):   # pre-A3 checkpoint = unet
        check_head_mode({k: v for k, v in ok.items() if k != "a2_head_arch"}, a2, a3, "x")
    with pytest.raises(ValueError, match="cond"):
        check_head_mode({**ok, "a3_head_cfg": {**asdict(a3), "cond": "adaln"}}, a2, a3, "x")
```

GPU (`test_a3_wrapper.py`, module fixture as `tests/approach2/test_refine_wrapper.py`, RE10K
overfit5 at 2 views, overrides `+approach3=r3` after `+approach2=re10k_small`):
- `test_only_head_trainable`: trainable top-level names == `{"score_head"}` and it is a `TransformerHead`.
- `test_scores_needs_k`: `wrapper.scores(batch)` raises `ValueError`.
- `test_untrained_equals_frozen`: `wrapper.scores(batch, k=0.5)[0]` means/covariances/opacities
  equal `wrapper.frozen_gaussians(batch)` (zero residual).
- `test_kwargs_not_stale`: after `scores(batch, k=0.5)`, `refine_hook.head_kwargs == {}`.
- `test_checkpoint_roundtrip`: `on_save_checkpoint` output has `a2_head_arch == "transformer"` and
  passes `check_head_mode` with the same configs.
- Same file, a second fixture with `+approach3=r0`: `scores(batch)` works without `k` (U-Net path unchanged).

- [ ] **Step 2: Run CPU tests, expect FAIL**

Run: `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3/test_a3_hook.py -q`

- [ ] **Step 3: Implement** the interfaces above; update both `check_head_mode` callers.

- [ ] **Step 4: Run CPU tests, expect PASS**, plus the A2 CPU suite:
  `CUDA_VISIBLE_DEVICES= poetry run pytest tests/approach3 tests/approach2 -q`
  (GPU tests of this task run in Task 6, Step 4.)

- [ ] **Step 5: Commit** `feat(approach2): plug the transformer head into the refine hook and checkpoints`

---

### Task 6: `k` before the encoder; per-budget validation and eval

**Files:**
- Modify: `src/approach2/training.py`, `src/approach2/validation.py`, `src/approach2/evaluation.py`
- Test: `tests/approach3/test_a3_wrapper.py` (GPU, extend)

**Interfaces:**
- Consumes: `wrapper.scores(batch, timings, k)`, `wrapper.head_takes_k` (Task 5).
- Behavior:
  - `masked_training_step`: sample `k` first (same formula), call `wrapper.scores(batch, k=k)`
    always (the U-Net ignores it: pass `k` only when `head_takes_k`, else `None`).
  - `budget_validation_step`: if `head_takes_k`, one `scores(batch, k=k)` per eval budget for
    `val/psnr@k` and the val image, and one per val-loss budget; the `refine_random` reference at
    `k` cuts the **frozen** Gaussians as today. Otherwise unchanged (one pass).
  - `budget_test_step`: if `head_takes_k`, the warm-up uses `k=eval_budgets[0]`; `refine`,
    `refine_random`, `refine_opacity` at each `k` use that `k`'s pass; each row's `head_time` is
    that pass's time. `random` / `opacity` (frozen) are built once. Otherwise unchanged.

- [ ] **Step 1: Write the failing GPU tests** (add to `test_a3_wrapper.py`, R3 fixture)

```python
def test_training_step_feeds_sampled_k(built_r3, monkeypatch):
    wrapper, batch = built_r3
    seen = []
    orig = wrapper.scores
    monkeypatch.setattr(wrapper, "scores", lambda b, timings=None, k=None: seen.append(k) or orig(b, timings, k))
    monkeypatch.setattr(wrapper, "log", lambda *a, **kw: None)
    masked_training_step(wrapper, batch)
    assert len(seen) == 1 and 0.01 <= seen[0] <= 1.0

def test_validation_one_pass_per_budget(built_r3_val, monkeypatch):
    # count scores() calls: len(eval_budgets) + VAL_LOSS_KS, each with a k
    ...
    assert ks == [*wrapper.a2_cfg.eval_budgets, *val_loss_ks]
```

`built_r3_val`: one val batch from `build_val_loader` as in `tests/approach2/test_refine_validation.py`.
Also add `test_eval_rows_per_budget` mirroring `tests/approach2/test_refine_eval.py` with the R3
config: one row per (method, k), `kept == budget_count(g, k)`.

- [ ] **Step 2: Run, expect FAIL** (waits for the GPU lock first)

Run: `flock /tmp/depthsplat_gpu.lock poetry run pytest tests/approach3/test_a3_wrapper.py -q`

- [ ] **Step 3: Implement** the three behavior changes.

- [ ] **Step 4: Run the full GPU suites, expect PASS**:
  `flock /tmp/depthsplat_gpu.lock poetry run pytest tests/approach3 tests/approach2 -q`
  This also runs the CUDA attention test of Task 2.

- [ ] **Step 5: Commit** `feat(approach2): pass the budget to k-aware heads in training, val and eval`

---

### Task 7: Overfit launcher

**Files:**
- Create: `scripts/a3_overfit1_dl3dv.sh`

**Interfaces:**
- Produces: `scripts/a3_overfit1_dl3dv.sh <rung> [output_dir] [extra Hydra overrides...]`;
  default output `outputs/approach3/<rung>_overfit1_dl3dv_10v_6k`. Calls
  `scripts/a2_overfit1_dl3dv.sh` with exactly the R0 recipe (`launch.txt` of
  `~/projects/depthsplat-a2/outputs/approach3/r0_unet_overfit1_dl3dv_10v_6k`) plus `+approach3=<rung>`:
  `trainer.max_steps=6000 trainer.val_check_interval=100 dataset.view_sampler.num_context_views=10
  dataset.view_sampler.index_path=assets/evaluation_index_a2_dl3dv_overfit1_10v.json
  approach2.val_index_path=assets/evaluation_index_a2_dl3dv_val10_10v.json`.
  Memory smoke = same script with `trainer.max_steps=50` and an output dir ending `_smoke50`.

- [ ] **Step 1: Check the composed config without running** for every rung:
  `poetry run python -m src.approach2.train <same overrides> --cfg job | grep -A12 "^approach3:"`
  Expected: the rung's `approach3` section; `approach2.head_arch` as in the rung file;
  `trainer.max_steps: 6000`.
- [ ] **Step 2: Write the script** (header comment as `scripts/a2_overfit1_dl3dv.sh`).
- [ ] **Step 3: Commit** `feat(approach3): add the 6k-step rung overfit launcher`

Smoke and overfit runs: only after the user's go-ahead, launched through `scripts/gpu_job.sh`
(queues on the GPU lock) with a `launch.txt` like R0's.
