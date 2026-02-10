"""
Training loop extracted from the notebook, with YAML defaults + CLI overrides.

Rule:
- Load defaults from YAML (target, watcher, tree, sweights, samples, net, train)
- If user passes a CLI argument, it overrides the YAML value
- Optional validation after training if --validate is set (or YAML validate=true)

Example:
  python -m pid_flow.train --data-file file.root --config default.yaml --epochs 300000 --validate --validate-mode monitoring
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
from tqdm import tqdm

import os
import pickle

from data import PIDDataset, PIDDatasetConfig, WeightedGaussianizer1D
from model import Flow, weighted_mse, make_xt, FlowHyperParams, save_model_and_hparams, build_flow_from_meta, load_meta
from plotting import *

# ------------------------
# YAML helpers
# ------------------------
def load_yaml_config(path: str) -> Dict[str, Any]:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} did not parse to a dict.")
    return cfg


def get_cfg(cfg: Dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for k in dotted_key.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def _to_models_dir(path_or_name: str, models_dir: str = "models") -> str:
    """
    If path_or_name has no directory component, place it under models_dir.
    If it already has a directory, keep it as-is.
    """
    if os.path.dirname(path_or_name):
        return path_or_name
    return os.path.join(models_dir, path_or_name)

@dataclass
class TrainConfig:
    epochs: int = 100000
    bsize: int = 1024
    lr: float = 5e-4
    hidden_dim: int = 256
    vmax: float = 5.0
    save_path: str = "flow.pt"


def _infer_toread(target, watcher) -> list[str]:
    # make explicit reading list (useful for debugging / reproducibility)
    return list(target) + list(watcher)


def validate(
    *,
    flow,
    dataset: PIDDataset,
    model_path: str,
    device: str,
    loss_hist: Optional[list[float]],
    mode: str = "all",
):
    # imports here to avoid matplotlib deps during pure training on batch
    if mode in ("monitoring", "all"):
        from plotting import modelTrainMonitoring
        if loss_hist is not None:
            modelTrainMonitoring(
                model_path=model_path,
                flow=flow,
                data=dataset,
                target=dataset.cfg.target,
                loss_arr=loss_hist,
                device=device,
            )

    if mode in ("p_pt", "all"):
        from plotting import pPtHtmlValidation
        pPtHtmlValidation(flow=flow, data=dataset, model_path=model_path, target=dataset.cfg.target, device=device)

    if mode in ("p_eta", "all"):
        from plotting import pEtaHtmlValidation
        pEtaHtmlValidation(flow=flow, data=dataset, model_path=model_path, target=dataset.cfg.target, device=device)


def validate_only(
    *,
    model_path: str,
    dataset: PIDDataset,
    device: str,
    mode: str = "all",
    loss_hist: Optional[list[float]] = None,
):
    """
    Validation-only mode:
      - loads flow from <model_path>
      - loads dataset transforms from <model_basename>.transforms.pkl and attaches them
      - runs validation html generation
    """
    flow, meta = build_flow_from_meta(model_path, device=device)

    # restore transforms onto dataset (needed for inverse_transform / physical plots)
    hp = meta.get("hparams", {})
    tpath = hp.get("transforms_pkl") or (os.path.splitext(model_path)[0] + ".transforms.pkl")
    if os.path.exists(tpath):
        with open(tpath, "rb") as f:
            payload = pickle.load(f)
        dataset.load_transforms_state(payload["transforms"])
    else:
        raise FileNotFoundError(f"Transforms pickle not found: {tpath}")
    # apply transforms to dataset 
    dataset.apply_transforms()
    dataset.to_tensors(device=device)
    validate(flow=flow, dataset=dataset, model_path=model_path, device=device, loss_hist=loss_hist, mode=mode)


def train_flow(
    dataset: PIDDataset,
    cfg: TrainConfig,
    device: str = "cpu",
    *,
    do_validate: bool = False,
    validate_mode: str = "all",
) -> Dict[str, list]:
    td = dataset.tensor_data
    inputdim = 1 + td["watcher"].shape[1] + td["target"].shape[1]
    outdim = td["target"].shape[1]

    flow = Flow(inputdim=inputdim, outdim=outdim, hidden_dim=cfg.hidden_dim, vmax=cfg.vmax).to(device)
    opt = torch.optim.Adam(flow.parameters(), lr=cfg.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=1e-5)

    has_w = "sweight" in td
    loss_hist: list[float] = []

    pbar = tqdm(range(cfg.epochs))
    for it in pbar:
        idx = torch.randint(0, td["target"].shape[0], (cfg.bsize,), device=device)
        c = td["watcher"][idx]
        x1 = td["target"][idx]
        x0 = torch.randn_like(x1)

        t = torch.rand(len(x1), 1, device=device)
        x_t, dx_t = make_xt(t=t, x0=x0, x1=x1)

        pred = flow(t=t, c=c, x_t=x_t)
        if has_w:
            w = td["sweight"][idx]
            loss = weighted_mse(pred, dx_t, w)
        else:
            loss = ((pred - dx_t) ** 2).mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if it % 100 == 0:
            loss_hist.append(float(loss.detach().cpu()))
            pbar.set_postfix(loss=f"{loss.item():.4g}", lr=f"{opt.param_groups[0]['lr']:.2e}")


    # ---- build hparams + save (including transforms) ----
    toread = _infer_toread(dataset.cfg.target, dataset.cfg.watcher)
    hparams = FlowHyperParams(
        inputdim=int(inputdim),
        outdim=int(outdim),
        hidden_dim=int(cfg.hidden_dim),
        vmax=float(cfg.vmax),

        nepochs=int(cfg.epochs),
        batch_size=int(cfg.bsize),
        lr=float(cfg.lr),
        scheduler=sched.__class__.__name__,
        eta_min=float(getattr(sched, "eta_min", 0.0)),
        T_max=int(getattr(sched, "T_max", cfg.epochs)),

        x0_dist="normal",
        weighted_loss=bool(has_w),
        loss_reduction="weighted_mse" if has_w else "mse",

        watcher=list(dataset.cfg.watcher),
        target=list(dataset.cfg.target),
        toread=list(toread),
    )

    transforms_state = dataset.transforms_state()

    extra = {
        "torch_version": torch.__version__,
        "device": str(next(flow.parameters()).device),
        "loss_hist_every_100": loss_hist,
        "dataset_cfg": dict(dataset.cfg.__dict__),
    }

    save_model_and_hparams(
        flow=flow,
        optimizer=opt,
        model_path=cfg.save_path,
        hparams=hparams,
        transforms_state=transforms_state,
        extra=extra,
    )

    if do_validate:
        validate(
            flow=flow,
            dataset=dataset,
            model_path=cfg.save_path,
            device=device,
            loss_hist=loss_hist,
            mode=validate_mode,
        )

    return {"loss": loss_hist}


# ------------------------
# CLI
# ------------------------
def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml", help="YAML with defaults")

    # dataset
    p.add_argument("--data-file", default=None, help="Path to input ROOT file")
    p.add_argument("--tree", default=None)
    p.add_argument("--samples", type=int, default=None)

    # sweights (allow override both ways)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--sweights", dest="sweights", action="store_true", default=None)
    g.add_argument("--no-sweights", dest="sweights", action="store_false", default=None)
    p.add_argument("--weight-file", default=None, help="External sWeights ROOT file (optional)")
    p.add_argument("--weight-tree", default=None, help="Tree in weight file (defaults to --tree)")


    # features (optional override with comma-separated lists)
    p.add_argument("--target", default=None, help="Comma-separated target variables (overrides YAML)")
    p.add_argument("--watcher", default=None, help="Comma-separated watcher variables (overrides YAML)")

    # train / net
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--bsize", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--vmax", type=float, default=None)

    p.add_argument("--validate-only", action="store_true", help="Skip training; load model+transforms and run validation")
    p.add_argument("--model-path", default=None, help="Path to trained model (.pt) for --validate-only")

    p.add_argument("--save-path", default=None, help="Base name or full path; '.pt' is appended if missing")
    p.add_argument("--device", default=None)

    # validation
    p.add_argument(
        "--validate",
        action="store_true",
        help="Run validation report(s) after training",
    )
    p.add_argument(
        "--validate-mode",
        default=None,
        choices=["monitoring", "p_pt", "p_eta", "all"],
        help="Which validation report to run",
    )
    return p


def _csv_list(s: Optional[str]) -> Optional[list[str]]:
    if s is None:
        return None
    items = [x.strip() for x in s.split(",")]
    items = [x for x in items if x]
    return items if items else None


def main():
    args = build_argparser().parse_args()

    # 1) Load YAML defaults
    cfg = load_yaml_config(args.config)

    # 2) Resolve defaults from YAML
    yaml_data_file = get_cfg(cfg, "dataset.data_file", None)
    yaml_tree = get_cfg(cfg, "dataset.tree", "DstToD0Pi_D0ToKPi/DecayTree")
    yaml_samples = int(get_cfg(cfg, "dataset.samples", int(1e7)))
    yaml_sweights = bool(get_cfg(cfg, "dataset.sweights", False))
    yaml_weight_file = get_cfg(cfg, "dataset.weightFile", None)
    yaml_weight_tree = get_cfg(cfg, "dataset.weightTree", None)

    yaml_target = list(get_cfg(cfg, "features.target", ["K_PID_K", "K_PID_P", "K_PID_E", "K_PID_MU"]))
    yaml_watcher = list(get_cfg(cfg, "features.watcher", ["K_P", "K_PT", "K_ETA", "K_TRACK_CHI2NDOF"]))

    yaml_hidden_dim = int(get_cfg(cfg, "net.hidden_dim", 256))
    yaml_vmax = float(get_cfg(cfg, "net.vmax", 5.0))

    yaml_epochs = int(get_cfg(cfg, "train.epochs", 100000))
    yaml_bsize = int(get_cfg(cfg, "train.bsize", 1024))
    yaml_lr = float(get_cfg(cfg, "train.lr", 5e-4))
    yaml_save = str(get_cfg(cfg, "train.save_path", "flow.pt"))

    yaml_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # validation defaults from YAML
    yaml_validate = bool(get_cfg(cfg, "validate.enable", True))
    yaml_validate_mode = str(get_cfg(cfg, "validate.mode", "monitoring"))

    # 3) Override with CLI if provided
    data_file = args.data_file if args.data_file is not None else yaml_data_file
    tree = args.tree if args.tree is not None else yaml_tree
    samples = args.samples if args.samples is not None else yaml_samples
    sweights = args.sweights if args.sweights is not None else yaml_sweights
    weight_file = args.weight_file if args.weight_file is not None else yaml_weight_file
    weight_tree = args.weight_tree if args.weight_tree is not None else yaml_weight_tree
    
    target = _csv_list(args.target) or yaml_target
    watcher = _csv_list(args.watcher) or yaml_watcher

    epochs = args.epochs if args.epochs is not None else yaml_epochs
    bsize = args.bsize if args.bsize is not None else yaml_bsize
    lr = args.lr if args.lr is not None else yaml_lr
    hidden_dim = args.hidden_dim if args.hidden_dim is not None else yaml_hidden_dim
    vmax = args.vmax if args.vmax is not None else yaml_vmax

    models_dir = str(get_cfg(cfg, "train.models_dir", "models"))
    _ensure_dir(models_dir)

    save_path = args.save_path if args.save_path is not None else yaml_save
    if not save_path.endswith(".pt"):
        save_path = save_path + ".pt"

    # put it inside models/ unless user provided a directory
    save_path = _to_models_dir(save_path, models_dir=models_dir)

    device = args.device if args.device is not None else yaml_device

    do_validate = bool(args.validate) or yaml_validate
    validate_mode = args.validate_mode if args.validate_mode is not None else yaml_validate_mode

    print("Configuration:")
    print(f"  data_file: {data_file}")
    print(f"  tree: {tree}")
    print(f"  samples: {samples}")
    print(f"  sweights: {sweights}")
    print(f"  weight_file: {weight_file}")
    print(f"  weight_tree: {weight_tree}")
    print(f"  target: {target}")
    print(f"  watcher: {watcher}")
    print(f"  epochs: {epochs}")
    print(f"  batch_size: {bsize}")
    print(f"  lr: {lr}")
    print(f"  hidden_dim: {hidden_dim}")
    print(f"  vmax: {vmax}")
    print(f"  save_path: {save_path}")
    print(f"  device: {device}")
    print(f"  do_validate: {do_validate}")
    print(f"  validate_mode: {validate_mode}")
    # 4) Build dataset + train configs
    dcfg = PIDDatasetConfig(
        data_file=data_file,
        tree=str(tree),
        target=target,
        watcher=watcher,
        ordering_vars=tuple(get_cfg(cfg, "dataset.ordering_vars", ("Dst_M - D_M", "D_M"))),
        sweights=sweights,
        weightFile=weight_file,
        weightTree=weight_tree,
        samples=samples,
    )

    ds = PIDDataset(dcfg)
    ds.load()
    
    if args.validate_only:
        if args.model_path is None:
            raise ValueError("--validate-only requires --model-path flow.pt")

        model_path = args.model_path
        if not model_path.endswith(".pt"):
            model_path += ".pt"
        model_path = _to_models_dir(model_path, models_dir=models_dir)

        
        validate_only(
            model_path=model_path,
            dataset=ds,
            device=device,
            mode=validate_mode,
            loss_hist=None,
        )
        return
    
    else:
        ds.preprocess()
        ds.to_tensors(device=device)

        tcfg = TrainConfig(
            epochs=epochs,
            bsize=bsize,
            lr=lr,
            hidden_dim=hidden_dim,
            vmax=vmax,
            save_path=save_path,
        )

        train_flow(ds, tcfg, device=device, do_validate=do_validate, validate_mode=validate_mode)


if __name__ == "__main__":
    main()
