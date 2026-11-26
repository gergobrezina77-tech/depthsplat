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
    gaussians, s = wrapper.scores(batch)
    refine = wrapper.a2_cfg.head_mode == "refine"
    # Refine mode: the random reference and the full-set comparison use the uncorrected Gaussians.
    # Encoder pass runs under the caller's autocast, like `scores`.
    frozen = wrapper.frozen_gaussians(batch) if refine else gaussians
    with torch.autocast("cuda", enabled=False):
        b, g = s.shape
        rand = random_scores(b, g, 0, s.device)
        rgb_gt = batch["target"]["image"][0]

        budgets = wrapper.a2_cfg.eval_budgets
        renders = {}
        for k in budgets:
            rgb = wrapper._render(select_top_k(gaussians, s, k), batch).color[0]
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
            kept = select_top_k(gaussians, s, k)
            color = wrapper._render(kept, batch).color
            losses.append(wrapper._photo_loss(DecoderOutput(color, None), batch, kept))
        wrapper.log("loss/val", torch.stack(losses).mean())

        k_full = renders[1.0] if 1.0 in renders else wrapper._render(gaussians, batch).color[0]
        # Score mode keeps the frozen Gaussians, so its full set is the frozen render.
        rgb_frozen = wrapper._render(frozen, batch).color[0] if refine else k_full
        if refine:
            wrapper.log(
                "val/psnr_full_minus_frozen",
                compute_psnr(rgb_gt, k_full).mean() - compute_psnr(rgb_gt, rgb_frozen).mean(),
            )

    scene = wrapper.a2_cfg.val_image_scene
    if wrapper.a2_val_image_done or (scene is not None and batch["scene"][0] != scene):
        return
    # With val_image_every, one image per interval (the first validation in it).
    every, last = wrapper.a2_cfg.val_image_every, wrapper.a2_last_image_step
    if every > 0 and last is not None and wrapper.global_step // every == last // every:
        return
    # First target view: GT | frozen DepthSplat | head at every budget, largest k first.
    grid = hcat(rgb_gt[0], rgb_frozen[0], *(renders[k][0] for k in sorted(budgets, reverse=True)))
    log_image_all(
        wrapper,
        "comparison", [prep_image(add_border(grid))], step=wrapper.global_step,
        caption=batch["scene"],
    )
    wrapper.a2_val_image_done = True
    wrapper.a2_last_image_step = wrapper.global_step
