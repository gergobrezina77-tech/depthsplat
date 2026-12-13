import torch

from ..evaluation.metrics import compute_psnr
from ..model.decoder.decoder import DecoderOutput
from ..misc.image_io import prep_image
from ..visualization.layout import add_border, hcat
from .loggers import log_image_all
from .select import random_scores, select_top_k

VAL_LOSS_KS = 5  # budgets of the validation loss, spread like the training k


@torch.no_grad()
def budget_validation_step(wrapper, batch) -> None:
    batch = wrapper.data_shim(batch)
    assert batch["target"]["image"].shape[0] == 1
    takes_k = wrapper.head_takes_k
    if not takes_k:
        gaussians, s = wrapper.scores(batch)
    refine = wrapper.a2_cfg.head_mode == "refine"
    # The encoder passes below run under the caller's autocast, not the fp32 block.
    amp = (torch.is_autocast_enabled(), torch.get_autocast_dtype("cuda"))

    def get_pass(k: float):
        # A k-aware head sees the budget, so every budget gets its own encoder pass.
        if not takes_k:
            return gaussians, s
        with torch.autocast("cuda", enabled=amp[0], dtype=amp[1]):
            return wrapper.scores(batch, k=k)

    # Refine mode: the random reference and the full-set comparison use the uncorrected Gaussians.
    # Encoder pass runs under the caller's autocast, like `scores`.
    frozen = wrapper.frozen_gaussians(batch) if refine else gaussians
    with torch.autocast("cuda", enabled=False):
        b, g = frozen.opacities.shape[:2]
        rand = random_scores(b, g, 0, frozen.opacities.device)
        rgb_gt = batch["target"]["image"][0]

        budgets = wrapper.a2_cfg.eval_budgets
        renders = {}
        for k in budgets:
            gaussians_k, s_k = get_pass(k)
            rgb = wrapper._render(select_top_k(gaussians_k, s_k, k), batch).color[0]
            rgb_rand = wrapper._render(select_top_k(frozen, rand, k), batch).color[0]
            renders[k] = rgb
            psnr = compute_psnr(rgb_gt, rgb).mean()
            psnr_rand = compute_psnr(rgb_gt, rgb_rand).mean()
            wrapper.log(f"val/psnr@{k}", psnr)
            wrapper.log(f"val/psnr_minus_random@{k}", psnr - psnr_rand)

        # Validation loss: the training loss (hard top-k instead of the Gumbel mask) averaged over a fixed
        # k grid that matches training's k ~ U[k_min, k_max].
        cfg = wrapper.a2_cfg
        losses = []
        for j in range(VAL_LOSS_KS):
            k = cfg.k_min + (cfg.k_max - cfg.k_min) * (j + 0.5) / VAL_LOSS_KS
            gaussians_k, s_k = get_pass(k)
            kept = select_top_k(gaussians_k, s_k, k)
            color = wrapper._render(kept, batch).color
            losses.append(wrapper._photo_loss(DecoderOutput(color, None), batch, kept))
        wrapper.log("loss/val", torch.stack(losses).mean())

        k_full = renders[1.0] if 1.0 in renders else wrapper._render(get_pass(1.0)[0], batch).color[0]
        # Score mode keeps the frozen Gaussians, so its full set is the frozen render.
        rgb_frozen = wrapper._render(frozen, batch).color[0] if refine else k_full
        if refine:
            wrapper.log(
                "val/psnr_full_minus_frozen",
                compute_psnr(rgb_gt, k_full).mean() - compute_psnr(rgb_gt, rgb_frozen).mean(),
            )

    scene = wrapper.a2_cfg.val_image_scene
    pick_random = scene == "random"
    if wrapper.a2_val_image_done or (scene not in (None, "random") and batch["scene"][0] != scene):
        return
    # With val_image_every, one image per interval (the first validation in it).
    every, last = wrapper.a2_cfg.val_image_every, wrapper.a2_last_image_step
    if every > 0 and last is not None and wrapper.global_step // every == last // every:
        return
    view = 0
    if pick_random:
        # Reservoir sampling: the i-th val batch replaces the pick with probability 1/i, so every scene
        # (and target view) is equally likely without knowing the number of val scenes.
        wrapper.a2_val_image_seen += 1
        rng = wrapper.a2_val_image_rng
        if rng.random() * wrapper.a2_val_image_seen >= 1:
            return
        view = rng.randrange(rgb_gt.shape[0])
        wrapper.a2_val_image_pick = (wrapper.a2_val_image_seen, view)

    # GT | frozen DepthSplat | head at every budget, largest k first (fixed scene: first target view).
    grid = hcat(rgb_gt[view], rgb_frozen[view], *(renders[k][view] for k in sorted(budgets, reverse=True)))
    caption = [f"{batch['scene'][0]} target {view}"] if pick_random else batch["scene"]
    wrapper.a2_val_image_pending = (prep_image(add_border(grid)), caption)
    if not pick_random:
        log_pending_val_image(wrapper)


def log_pending_val_image(wrapper) -> None:
    # Random mode logs at the end of the validation (wrapper.on_validation_epoch_end), when the pick is final.
    if wrapper.a2_val_image_pending is None:
        return
    image, caption = wrapper.a2_val_image_pending
    log_image_all(wrapper, "comparison", [image], step=wrapper.global_step, caption=caption)
    wrapper.a2_val_image_pending = None
    wrapper.a2_val_image_done = True
    wrapper.a2_last_image_step = wrapper.global_step
