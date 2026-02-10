
"""
Flow model + loss utilities.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn, Tensor

import os
import pickle
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


class Flow(nn.Module):
    """
    Simple MLP velocity field v(t, c, x_t).
    Output is bounded with tanh then scaled by vmax.
    """
    def __init__(self, inputdim: int, outdim: int, hidden_dim: int = 64, vmax: float = 5.0):
        super().__init__()
        self.vmax = float(vmax)
        self.net = nn.Sequential(
            nn.Linear(inputdim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, outdim), nn.Tanh()
        )

    def forward(self, t: Tensor, c: Tensor, x_t: Tensor) -> Tensor:
        return self.vmax * self.net(torch.cat((t, c, x_t), dim=-1))

    @torch.no_grad()
    def step(self, x_t: Tensor, t_start: Tensor, t_end: Tensor, c: Tensor) -> Tensor:
        """
        One (midpoint) step similar to the notebook's step().
        """
        t_start = t_start.view(1, 1).expand(x_t.shape[0], 1)
        return x_t + (t_end - t_start) * self(t=t_start + (t_end - t_start) / 2, c = c, x_t= x_t + self(c = c, x_t=x_t, t=t_start) * (t_end - t_start) / 2)


def weighted_mse(pred: Tensor, target: Tensor, w: Tensor, eps: float = 1e-12) -> Tensor:
    """
    Signed weighted mean squared error.

    pred, target: [B, D]
    w: [B] (can be negative)
    """
    per_sample = ((pred - target) ** 2).mean(dim=1)  # [B]
    den = w.sum()
    # Avoid division-by-zero; keep graph valid
    den = torch.where(den.abs() < eps, den.new_tensor(eps), den)
    num = (w * per_sample).sum()
    return num / den



def make_xt(t: Tensor, x0: Tensor, x1: Tensor) -> Tuple[Tensor, Tensor]:
    x_t = (1.0 - t) * x0 + t * x1
    dx_t = x1 - x0
    return x_t, dx_t

@dataclass
class FlowHyperParams:
    # architecture
    inputdim: int
    outdim: int
    hidden_dim: int
    vmax: float

    # training
    nepochs: int
    batch_size: int
    lr: float
    scheduler: str
    eta_min: float
    T_max: int

    # flow-matching specifics
    x0_dist: str
    weighted_loss: bool
    loss_reduction: str

    # features
    watcher: List[str]
    target: List[str]
    toread: List[str]

    # preprocessing (saved separately too, but also referenced here)
    transforms_pkl: Optional[str] = None

    notes: Optional[str] = None


def save_model_and_hparams(
    flow,
    optimizer,
    model_path: str,
    hparams: FlowHyperParams,
    *,
    transforms_state: Optional[Dict[str, Dict[str, Any]]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """
    Saves:
      - model weights: model_path
      - metadata pickle: <model_basename>.pkl
      - transforms (optional): <model_basename>.transforms.pkl  (pure python dict)

    Returns:
      (model_path, meta_pkl_path)
    """
    model_path = str(model_path)
    torch.save(flow.state_dict(), model_path)

    # transforms stored in a separate pickle so validation-only can restore gaussianizers
    transforms_pkl_path = None
    if transforms_state is not None:
        transforms_pkl_path = os.path.splitext(model_path)[0] + ".transforms.pkl"
        with open(transforms_pkl_path, "wb") as f:
            pickle.dump(
                {"transforms": transforms_state},
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

    hp_dict = asdict(hparams)
    if transforms_pkl_path is not None:
        hp_dict["transforms_pkl"] = transforms_pkl_path

    meta = {
        "hparams": hp_dict,
        "optimizer": {
            "name": optimizer.__class__.__name__,
            "param_groups": optimizer.param_groups,
        },
    }
    if extra:
        meta["extra"] = extra

    meta_pkl_path = os.path.splitext(model_path)[0] + ".pkl"
    with open(meta_pkl_path, "wb") as f:
        pickle.dump(meta, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Saved model to: {model_path}")
    print(f"Saved metadata to: {meta_pkl_path}")
    if transforms_pkl_path:
        print(f"Saved transforms to: {transforms_pkl_path}")

    return model_path, meta_pkl_path


def load_meta(model_path: Union[str, os.PathLike]) -> Dict[str, Any]:
    model_path = str(model_path)
    pkl_path = os.path.splitext(model_path)[0] + ".pkl"
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def build_flow_from_meta(
    model_path: Union[str, os.PathLike],
    *,
    device: Union[str, torch.device] = "cpu",
) -> Tuple["Flow", Dict[str, Any]]:
    meta = load_meta(model_path)
    hp = meta.get("hparams", {})
    if not hp:
        raise RuntimeError("Missing 'hparams' in metadata pickle.")

    device = torch.device(device) if not isinstance(device, torch.device) else device

    flow = Flow(
        inputdim=int(hp["inputdim"]),
        outdim=int(hp["outdim"]),
        hidden_dim=int(hp["hidden_dim"]),
        vmax=float(hp.get("vmax", 5.0)),
    ).to(device)

    state = torch.load(str(model_path), map_location=str(device))
    flow.load_state_dict(state)
    flow.eval()
    return flow, meta