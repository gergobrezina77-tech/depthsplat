import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ..approach1.config import Approach1Cfg
from ..approach1.freeze import set_frozen_eval
from ..approach1.model_wrapper_a1 import ModelWrapperA1
from ..approach3.config import TransformerHeadCfg
from ..approach3.head import TransformerHead
from ..global_cfg import get_cfg
from .config import Approach2Cfg
from .features import HeadInputHook, build_head_input, scores_to_gaussian_order
from .refine import DepthCapture, RefineHook, gaussians_fp32, wrap_adapter_fp32
from .score_head import ScoreHead

PREFIX = "score_head."
TRAIN_LOSS_WINDOW = 10  # optimizer steps averaged into one loss/train point


class ModelWrapperA2(ModelWrapperA1):
    def __init__(
        self,
        optimizer_cfg,
        test_cfg,
        train_cfg,
        encoder,
        encoder_visualizer,
        decoder,
        losses,
        step_tracker,
        a2_cfg: Approach2Cfg,
        eval_data_cfg=None,
        a3_cfg: TransformerHeadCfg | None = None,
    ) -> None:
        super().__init__(
            optimizer_cfg,
            test_cfg,
            train_cfg,
            encoder,
            encoder_visualizer,
            decoder,
            losses,
            step_tracker,
            Approach1Cfg(trainable_prefixes=[PREFIX], eval_budgets=a2_cfg.eval_budgets),
            eval_data_cfg=eval_data_cfg,
        )
        self.a2_cfg = a2_cfg
        self.a3_cfg = a3_cfg
        self.last_refine = None
        self.last_offset = None
        wrap_adapter_fp32(encoder.gaussian_adapter)  # fp32 adapter in both modes (spec 4/5.9)
        if a2_cfg.head_mode == "refine":
            offset_channels = 3 if a2_cfg.max_offset > 0 else 0  # free means
            if a2_cfg.head_arch == "transformer":
                if a3_cfg is None:
                    raise ValueError("approach2.head_arch=transformer needs a3_cfg (approach3 config)")
                self.score_head = TransformerHead(a3_cfg, offset_channels=offset_channels)
            else:
                # Outputs: 37 residual, 3 offset if max_offset > 0, 1 score; all but the score start at 0.
                self.score_head = ScoreHead(
                    channels=a2_cfg.head_channels, out_channels=38 + offset_channels,
                    zero_init_channels=37 + offset_channels, norm=a2_cfg.head_norm,
                    down_norm=a2_cfg.down_norm,
                )
            self.depth_capture = DepthCapture(encoder.gaussian_regressor)
            self.refine_hook = RefineHook(
                encoder.gaussian_head, self.score_head, self.depth_capture, a2_cfg.max_offset
            )
            self.head_hook = None
        else:
            self.score_head = ScoreHead(
                channels=a2_cfg.head_channels, norm=a2_cfg.head_norm, down_norm=a2_cfg.down_norm
            )
            self.head_hook = HeadInputHook(encoder.gaussian_head)
        self.a2_rows: dict = {}
        self.a2_scenes: set[str] = set()
        self.a2_warm = False
        self.strict_loading = False  # head-only checkpoints lack the frozen DepthSplat keys
        self.a2_oom_skips = {"forward": 0, "backward": 0, "val": 0}
        self.a2_last_scenes = None
        self.a2_last_image_step = None
        self.a2_loss_window, self.a2_loss_sum, self.a2_loss_count = 0, 0.0, 0

    @property
    def head_takes_k(self) -> bool:
        return self.a3_cfg is not None and self.a2_cfg.head_arch == "transformer" and self.a3_cfg.takes_k

    def scores(self, batch, timings: dict | None = None, k: float | None = None):
        # batch is already shimmed. Score mode: DepthSplat runs without grad, only the head gets gradients.
        # Refine mode: the head is inside the forward, so gradients also flow through the adapter.
        # If `timings` is given, fills "encode_time" (encoder) and "head_time" (head only:
        # head input + score head + reordering), both CUDA-synchronized.
        # `k` (budget fraction) is passed to the transformer head; a k-aware head requires it.
        if self.head_takes_k and k is None:
            raise ValueError("This k-aware head needs k: call scores(batch, k=...)")
        def tick():
            if timings is not None:
                torch.cuda.synchronize()
            return time.time()

        if self.a2_cfg.head_mode == "refine":
            return self._scores_refine(batch, timings, tick, k)
        with torch.no_grad():
            t0 = tick()
            out = self.encoder(
                batch["context"], self.global_step, False, scene_names=batch.get("scene")
            )
            gaussians, depths = out["gaussians"], out["depths"]
            t1 = tick()
            head_in = build_head_input(self.head_hook.pop(), depths)
        b, v = depths.shape[:2]
        s = self.score_head(head_in)
        s = scores_to_gaussian_order(s, b, v)
        if timings is not None:
            t2 = tick()
            timings["encode_time"] = t1 - t0
            timings["head_time"] = t2 - t1
        return gaussians, s

    def _scores_refine(self, batch, timings, tick, k):
        # No torch.no_grad(): the caller's grad mode decides. The backbone is frozen, so autograd
        # only records from the refine hook on.
        self.refine_hook.sync_time = timings is not None
        if self.a2_cfg.head_arch == "transformer":
            self.refine_hook.head_kwargs = {"k": k, "num_views": batch["context"]["image"].shape[1]}
        t0 = tick()
        out = self.encoder(
            batch["context"], self.global_step, False, scene_names=batch.get("scene")
        )
        gaussians = out["gaussians"]
        t1 = tick()
        raw, delta, score = self.refine_hook.pop()
        self.last_refine = (raw.detach(), delta.detach())
        self.last_offset = self.refine_hook.last_offset if self.refine_hook.max_offset > 0 else None
        b, v = out["depths"].shape[:2]
        s = scores_to_gaussian_order(score, b, v)
        if timings is not None:
            t2 = tick()
            hook_time = self.refine_hook.last_time
            timings["encode_time"] = (t1 - t0) - hook_time
            timings["head_time"] = hook_time + (t2 - t1)
        return gaussians, s

    @torch.no_grad()
    def frozen_gaussians(self, batch):
        # Same encoder call as scores(), no grad. In refine mode the head is bypassed.
        refine = self.a2_cfg.head_mode == "refine"
        if refine:
            self.refine_hook.enabled = False
        try:
            out = self.encoder(
                batch["context"], self.global_step, False, scene_names=batch.get("scene")
            )
        finally:
            if refine:
                self.refine_hook.enabled = True
        if not refine:
            self.head_hook.pop()
        return out["gaussians"]

    def train(self, mode: bool = True):
        super().train(mode)
        set_frozen_eval(self, [PREFIX])
        return self

    def on_save_checkpoint(self, checkpoint) -> None:
        checkpoint["state_dict"] = {
            k: v for k, v in checkpoint["state_dict"].items() if k.startswith(PREFIX)
        }
        checkpoint["a2_head_mode"] = self.a2_cfg.head_mode
        checkpoint["a2_head_norm"] = self.a2_cfg.head_norm
        checkpoint["a2_down_norm"] = self.a2_cfg.down_norm
        checkpoint["a2_head_arch"] = self.a2_cfg.head_arch
        checkpoint["a2_max_offset"] = self.a2_cfg.max_offset
        if self.a3_cfg is not None:
            checkpoint["a3_head_cfg"] = asdict(self.a3_cfg)

    def on_load_checkpoint(self, checkpoint) -> None:
        # Lightning restores the optimizer from this dict afterwards; keep the configured eps on resume.
        for state in checkpoint.get("optimizer_states", []):
            for group in state["param_groups"]:
                group["eps"] = self.a2_cfg.adam_eps

    def configure_optimizers(self):
        out = super().configure_optimizers()
        for group in out["optimizer"].param_groups:
            group["eps"] = self.a2_cfg.adam_eps
        return out

    def on_before_optimizer_step(self, optimizer) -> None:
        super().on_before_optimizer_step(optimizer)
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        if scaler is not None:  # only under 16-mixed
            scale = scaler.get_scale()
            self.log("train/amp_scale", scale)

            # Healthy runs stay near init_scale (2^10); < 1 means every step has overflowed for ~10 steps.
            # Far below (< 2^-128) the scaler lets NaN updates through, so stop here.
            if scale < 1.0:
                raise RuntimeError(f"Training diverged at step {self.global_step}: AMP loss scale {scale} < 1")
        params = [p for p in self.parameters() if p.requires_grad]
        if not torch.stack([torch.isfinite(p).all() for p in params]).all():
            raise RuntimeError(f"Training diverged at step {self.global_step}: non-finite head weights")

    def on_validation_epoch_start(self) -> None:
        self.a2_val_image_done = False
        self.a2_val_image_pending = None
        self.a2_val_image_seen = 0

        # val_image_scene=random: seeded with the step, so a rerun logs the same scenes.
        self.a2_val_image_rng = random.Random(self.global_step)

    def on_validation_epoch_end(self) -> None:
        from .validation import log_pending_val_image

        log_pending_val_image(self)
        super().on_validation_epoch_end()

    def _oom_skip(self, kind: str) -> None:
        # Out-of-memory guard: count and report the skip, then free the cached blocks.
        self.a2_oom_skips[kind] += 1
        print(f"OOM skip ({kind}) at step {self.global_step}, scenes {self.a2_last_scenes}, totals {self.a2_oom_skips}")
        torch.cuda.empty_cache()

    def _log_oom_skips(self) -> None:
        for kind, count in self.a2_oom_skips.items():
            self.log(f"oom/{kind}_skips", float(count))

    def training_step(self, batch, batch_idx):
        from .training import masked_training_step

        self.a2_last_scenes = batch.get("scene")

        # The except clause only flags the OOM: its traceback pins the step's tensors until it ends.
        loss = None
        try:
            loss = masked_training_step(self, batch)
        except torch.OutOfMemoryError:
            pass
        if loss is not None:
            self._log_train_loss(loss)
        if loss is None:
            self._oom_skip("forward")

            # Zero loss on the head: the batch adds no gradient, but the accumulation window still steps.
            loss = sum(p.sum() for p in self.parameters() if p.requires_grad) * 0.0
        self._log_oom_skips()
        return loss

    def _log_train_loss(self, loss) -> None:
        # Mean loss of all batches in each TRAIN_LOSS_WINDOW-step window, at the window's last step. Written to the
        # loggers directly: self.log keeps only the value of every 10th step.
        w = TRAIN_LOSS_WINDOW
        window = self.global_step // w
        if window != self.a2_loss_window and self.a2_loss_count > 0:
            mean = (self.a2_loss_sum / self.a2_loss_count).item()
            for logger in self.loggers:
                logger.log_metrics({"loss/train": mean}, step=self.a2_loss_window * w + w - 1)
            self.a2_loss_sum, self.a2_loss_count = 0.0, 0
        self.a2_loss_window = window
        self.a2_loss_sum = self.a2_loss_sum + loss.detach()
        self.a2_loss_count += 1

    def backward(self, loss, *args, **kwargs) -> None:
        # On OOM restore the head gradients accumulated so far, so the failed batch adds nothing.
        params = [p for p in self.parameters() if p.requires_grad]
        saved = [None if p.grad is None else p.grad.clone() for p in params]
        failed = False
        try:
            super().backward(loss, *args, **kwargs)
        except torch.OutOfMemoryError:
            failed = True
        if failed:
            for p, g in zip(params, saved):
                p.grad = g
            self._oom_skip("backward")

    def validation_step(self, batch, batch_idx):
        from .validation import budget_validation_step

        self.a2_last_scenes = batch.get("scene")
        failed = False
        try:
            return budget_validation_step(self, batch)
        except torch.OutOfMemoryError:
            failed = True
        if failed:
            self._oom_skip("val")
        return None

    def test_step(self, batch, batch_idx):
        from .evaluation import budget_test_step

        return budget_test_step(self, batch)

    def on_test_end(self) -> None:
        from .evaluation import write_budget_tables

        write_budget_tables(self, Path(get_cfg()["output_dir"]) / "metrics")

    def _render(self, gaussians, batch, depth_mode=None):
        # The rasterizers and the stock decoder break under autocast: always render in fp32.
        with torch.autocast("cuda", enabled=False):
            return super()._render(gaussians_fp32(gaussians), batch, depth_mode)
