import math
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import (
    StepLR, MultiStepLR, CosineAnnealingLR, CosineAnnealingWarmRestarts,
    OneCycleLR, ReduceLROnPlateau
)

def build_scheduler(
    sched_name: str,
    optimizer: Optimizer,
    *,
    epochs: int,
    steps_per_epoch: int,
    # common
    gamma: float = 0.1,
    # step / multistep
    step_size: int = 10,
    milestones: str | None = None,   # e.g. "30,60,90"
    # cosine
    min_lr: float = 1e-6,
    t_max: int | None = None,        # default: epochs
    # warm restarts
    t0: int = 10,
    t_mult: int = 2,
    # onecycle
    max_lr: float | None = None,
    pct_start: float = 0.3,
    div_factor: float = 25.0,
    final_div_factor: float = 1e4,
    # plateau
    patience: int = 3,
    factor: float = 0.5,
    mode: str = "max",
):
    """
    sched_name: "none" | "step" | "multistep" | "cosine" | "warm_restart" | "onecycle" | "plateau"
    IMPORTANT:
      - OneCycleLR needs steps_per_epoch (iterations).
      - ReduceLROnPlateau.step(metric) should be called with validation score/loss.
      - Others: scheduler.step() usually called each epoch.
    """
    name = sched_name.lower()
    if name in ("none", "null", "no"):
        return None

    if name == "step": #step_size epoch마다 LR을 gamma배로 줄임
        return StepLR(optimizer, step_size=step_size, gamma=gamma)

    if name == "multistep": #특정 epoch들(milestones)에서 LR을 gamma배로 줄임
        if not milestones:
            raise ValueError("milestones must be provided for multistep. e.g. --milestones 30,60,90")
        ms = [int(x.strip()) for x in milestones.split(",") if x.strip()]
        return MultiStepLR(optimizer, milestones=ms, gamma=gamma)

    if name == "cosine": #LR을 코사인 곡선 형태로 천천히 감소시켜서 eta_min까지 내림
        _tmax = t_max if t_max is not None else epochs
        return CosineAnnealingLR(optimizer, T_max=_tmax, eta_min=min_lr)

    if name == "warm_restart": #코사인 감소를 하다가 주기적으로 LR을 다시 높여서(restart) 또 감소시키는 방식
        return CosineAnnealingWarmRestarts(optimizer, T_0=t0, T_mult=t_mult, eta_min=min_lr)

    if name == "onecycle": #LR을 올렸다가 이후에 내리면서 마무리 (one-cycle 정책)
        if max_lr is None:
            raise ValueError("max_lr must be provided for onecycle. e.g. --max_lr 0.001")
        total_steps = epochs * steps_per_epoch
        return OneCycleLR(
            optimizer,
            max_lr=max_lr,
            total_steps=total_steps,
            pct_start=pct_start,
            div_factor=div_factor,
            final_div_factor=final_div_factor,
            anneal_strategy="cos",
        )

    if name == "plateau": #성능이 정체(plateau) 되면 LR을 줄임
        # call scheduler.step(metric) after validation
        return ReduceLROnPlateau(
            optimizer,
            mode=mode,         # "max" if metric is Dice, "min" if loss
            factor=factor,
            patience=patience,
            verbose=True,
        )

    raise ValueError(f"Unknown scheduler preset: {sched_name}")
