"""
Data loading + preprocessing for PID flow-matching (dict-of-numpy-arrays version).

- Loads ROOT tuples with uproot into a dict[str, np.ndarray] (library="np")
- Optional: attach sWeights either:
    A) from the same tree (branch "sweight" exists), OR
    B) from an external weightFile containing (order_index, sweight) to be aligned
- Builds derived ordering vars like "A - B" / "A + B" for sorting/alignment
- Filters NaN sweights
- Preprocess:
    * target vars: MinMax scaling (unweighted) -> [0,1] (or custom target_range)
    * watcher vars: weighted Gaussianization with WeightedGaussianizer1D (fit with abs(sweight) by default)
- Exports torch tensors: tensor_data["target"], ["watcher"], optional ["sweight"]
- Saves/loads transforms (pickle-safe), supports inverse_transform for both target and watcher vars.

Assumptions:
- All loaded branches are 1D arrays of the same length after filtering.
- If weightFile mode is used, weight tree provides "order_index" to align to the main tuple ordering.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Union, Any

import re
import numpy as np
import torch
import uproot
from scipy.special import ndtri, ndtr  # ndtri = Phi^{-1}, ndtr = Phi
import os
import pickle


# ----------------------------
# Weighted Gaussianizer
# ----------------------------
class WeightedGaussianizer1D:
    """
    Fit a weighted empirical CDF and map x -> z ~ N(0,1) approximately:
        u = F_w(x)
        z = Phi^{-1}(u)

    Uses abs(w) by default (recommended for signed sWeights).
    """

    def __init__(self, n_quantiles: int = 2000, eps: float = 1e-6, use_abs_weights: bool = True):
        self.n_quantiles = int(n_quantiles)
        self.eps = float(eps)
        self.use_abs_weights = bool(use_abs_weights)
        self.qx_: Optional[np.ndarray] = None
        self.qu_: Optional[np.ndarray] = None

    def fit(self, x: np.ndarray, w: Optional[np.ndarray] = None) -> "WeightedGaussianizer1D":
        x = np.asarray(x, dtype=np.float64)

        if w is None:
            w = np.ones_like(x, dtype=np.float64)
        else:
            w = np.asarray(w, dtype=np.float64)
            if w.shape != x.shape:
                raise ValueError(f"Weight shape {w.shape} != x shape {x.shape}")

        if self.use_abs_weights:
            w = np.abs(w)

        order = np.argsort(x)
        xs = x[order]
        ws = w[order]

        cdf = np.cumsum(ws)
        tot = cdf[-1]
        if not np.isfinite(tot) or tot <= 0:
            raise ValueError("Sum of weights must be finite and > 0 for WeightedGaussianizer1D.")
        u = cdf / tot  # in (0,1]

        qu = np.linspace(self.eps, 1.0 - self.eps, self.n_quantiles)
        qx = np.interp(qu, u, xs)

        self.qx_ = qx
        self.qu_ = qu
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.qx_ is None or self.qu_ is None:
            raise RuntimeError("Call fit() before transform().")
        x = np.asarray(x, dtype=np.float64)
        u = np.interp(x, self.qx_, self.qu_, left=self.eps, right=1.0 - self.eps)
        u = np.clip(u, self.eps, 1.0 - self.eps)
        return ndtri(u)

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        if self.qx_ is None or self.qu_ is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        z = np.asarray(z, dtype=np.float64)
        u = ndtr(z)  # Phi(z)
        u = np.clip(u, self.eps, 1.0 - self.eps)
        return np.interp(u, self.qu_, self.qx_)

    def to_state(self) -> Dict[str, Any]:
        """Serialize to a pure-Python state dict (pickle-safe)."""
        return {
            "n_quantiles": self.n_quantiles,
            "eps": self.eps,
            "use_abs_weights": self.use_abs_weights,
            "qx_": None if self.qx_ is None else np.asarray(self.qx_, dtype=np.float64),
            "qu_": None if self.qu_ is None else np.asarray(self.qu_, dtype=np.float64),
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "WeightedGaussianizer1D":
        obj = cls(
            n_quantiles=int(state["n_quantiles"]),
            eps=float(state["eps"]),
            use_abs_weights=bool(state["use_abs_weights"]),
        )
        qx = state.get("qx_")
        qu = state.get("qu_")
        obj.qx_ = None if qx is None else np.asarray(qx, dtype=np.float64)
        obj.qu_ = None if qu is None else np.asarray(qu, dtype=np.float64)
        return obj


# ----------------------------
# MinMax scaler (targets)
# ----------------------------
class MinMaxScaler1D:
    """
    Simple 1D min-max scaler: x -> (x - min) / (max - min)
    Supports inverse_transform and pickle-safe state.
    """

    def __init__(self, eps: float = 1e-12):
        self.eps = float(eps)
        self.xmin_: Optional[float] = None
        self.xmax_: Optional[float] = None

    def fit(self, x: np.ndarray) -> "MinMaxScaler1D":
        x = np.asarray(x, dtype=np.float64)
        self.xmin_ = float(np.nanmin(x))
        self.xmax_ = float(np.nanmax(x))
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.xmin_ is None or self.xmax_ is None:
            raise RuntimeError("Call fit() before transform().")
        x = np.asarray(x, dtype=np.float64)
        denom = max(self.xmax_ - self.xmin_, self.eps)
        return (x - self.xmin_) / denom

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        if self.xmin_ is None or self.xmax_ is None:
            raise RuntimeError("Call fit() before inverse_transform().")
        y = np.asarray(y, dtype=np.float64)
        denom = max(self.xmax_ - self.xmin_, self.eps)
        return y * denom + self.xmin_

    def to_state(self) -> Dict[str, Any]:
        return {"eps": self.eps, "xmin_": self.xmin_, "xmax_": self.xmax_}

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "MinMaxScaler1D":
        obj = cls(eps=float(state.get("eps", 1e-12)))
        obj.xmin_ = state.get("xmin_")
        obj.xmax_ = state.get("xmax_")
        return obj


# ----------------------------
# Dataset config
# ----------------------------
@dataclass
class PIDDatasetConfig:
    data_file: str
    tree: str = "DstToD0Pi_D0ToKPi/DecayTree"

    target: Sequence[str] = ()
    watcher: Sequence[str] = ()

    # used only for sorting/alignment or if you want derived vars available
    ordering_vars: Sequence[str] = ("Dst_M - D_M", "D_M")

    # sweights mode:
    # - if sweights=False: do not load/use weights
    # - if sweights=True and weightFile is None: expect "sweight" branch in main tree
    # - if sweights=True and weightFile is not None: load weights from weightFile and align by order_index
    sweights: bool = False
    weightFile: Optional[str] = None
    weightTree: Optional[str] = None  # if None, defaults to cfg.tree

    # maximum number of entries to read (at most)
    samples: int = int(1e7)


# ----------------------------
# Dataset (dict-of-arrays)
# ----------------------------
class PIDDataset:
    """
    Attributes after load/preprocess/to_tensors:
      - data: Dict[str, np.ndarray]
      - transforms: Dict[str, Any]  (per-var dict containing {type, scaler, ...})
      - tensor_data: Dict[str, torch.Tensor]  (target, watcher, optional sweight)
    """

    def __init__(self, cfg: PIDDatasetConfig):
        self.cfg = cfg
        self.data: Optional[Dict[str, np.ndarray]] = None

        # per-var:
        #   {"type":"minmax","scaler":MinMaxScaler1D,"range":(lo,hi)}
        #   {"type":"gauss","scaler":WeightedGaussianizer1D}
        self.transforms: Dict[str, Any] = {}

        self.tensor_data: Dict[str, torch.Tensor] = {}
        self.extra_vars: List[str] = self._infer_extra_vars(cfg.ordering_vars, cfg.target, cfg.watcher)

    @staticmethod
    def _infer_extra_vars(ordering_vars: Sequence[str], target: Sequence[str], watcher: Sequence[str]) -> List[str]:
        extra: List[str] = []
        for expr in ordering_vars:
            if expr in target or expr in watcher:
                continue
            parts = re.split(r"\s*[\+\-]\s*", expr)
            for p in parts:
                p = p.strip()
                if p and p not in extra:
                    extra.append(p)
        return extra

    @staticmethod
    def _compute_expr(expr: str, arrays: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Minimal expression support:
          "A + B" or "A - B" (with arbitrary whitespace)
        """
        if "+" in expr:
            a, b = [x.strip() for x in expr.split("+", 1)]
            return arrays[a] + arrays[b]
        if "-" in expr:
            a, b = [x.strip() for x in expr.split("-", 1)]
            return arrays[a] - arrays[b]
        raise ValueError(f"Unsupported expression '{expr}'. Only 'A + B' or 'A - B' supported.")

    @staticmethod
    def _apply_mask(arrays: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for k, v in arrays.items():
            out[k] = v[mask]
        return out

    @staticmethod
    def _apply_order(arrays: Dict[str, np.ndarray], order: np.ndarray) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for k, v in arrays.items():
            out[k] = v[order]
        return out

    def load(self) -> None:
        """
        Load main tuple (and optionally weights) into self.data as dict[str, np.ndarray].

        Behavior:
          - reads only up to cfg.samples (entry_stop)
          - if cfg.sweights:
              - if "sweight" exists in main tree: load it directly
              - else if cfg.weightFile provided: align by order_index
          - filters NaN weights if present
        """
        with uproot.open(self.cfg.data_file) as f:
            tree = f[self.cfg.tree]
            n = tree.num_entries
            entry_stop = int(min(self.cfg.samples, n)) if self.cfg.samples else int(n)

            cols = list(self.cfg.target) + list(self.cfg.watcher) + list(self.extra_vars)

            # If weights are in-tree, load them too
            if self.cfg.sweights and ("sweight" in tree.keys()):
                cols = cols + ["sweight"]

            arrays = tree.arrays(cols, library="np", entry_stop=entry_stop)

        # ensure ordering vars exist (for sorting/alignment)
        for expr in self.cfg.ordering_vars:
            if expr in arrays:
                continue
            if ("+" in expr) or ("-" in expr):
                arrays[expr] = self._compute_expr(expr, arrays)

        # if sweights requested but not in-tree: load from weightFile
        if self.cfg.sweights and ("sweight" not in arrays):
            if not self.cfg.weightFile:
                raise RuntimeError(
                    "cfg.sweights=True but no 'sweight' branch in main tree and cfg.weightFile=None."
                )

            wtree_name = self.cfg.weightTree or self.cfg.tree
            with uproot.open(self.cfg.weightFile) as wf:
                wtree = wf[wtree_name]
                w_arrays = wtree.arrays(["order_index", "sweight"], library="np")

            if "order_index" not in w_arrays:
                raise RuntimeError("Weight file must contain 'order_index' to align sweights.")
            if "sweight" not in w_arrays:
                raise RuntimeError("Weight file must contain 'sweight' branch.")

            # 1) sort main arrays by ordering_vars (stable multi-key sort)
            sort_keys = [arrays[k] for k in reversed(self.cfg.ordering_vars)]
            sort_idx = np.lexsort(sort_keys)
            arrays = self._apply_order(arrays, sort_idx)

            # 2) sort weight arrays by order_index, then attach
            w_sort = np.argsort(w_arrays["order_index"])
            arrays["sweight"] = w_arrays["sweight"][w_sort].astype(np.float64, copy=False)

            # 3) sanity: lengths must match
            if len(arrays["sweight"]) != len(next(iter(arrays.values()))):
                raise RuntimeError(
                    f"Length mismatch: sweight({len(arrays['sweight'])}) vs data({len(next(iter(arrays.values())))})"
                )

        # filter NaN weights if present
        if self.cfg.sweights and ("sweight" in arrays):
            w = arrays["sweight"]
            mask = np.isfinite(w)
            arrays = self._apply_mask(arrays, mask)

        self.data = arrays

    def preprocess(
        self,
        use_abs_sweights_for_transforms: bool = True,
        target_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """
        Preprocess policy:
          - targets: MinMax scaling (unweighted) -> [0,1] (or custom target_range)
          - watchers: WeightedGaussianizer1D (weighted by abs(sweight) by default)

        Overwrites self.data[var] with transformed float32 arrays.
        Stores transformers in self.transforms[var].
        """
        if self.data is None:
            raise RuntimeError("Call load() before preprocess().")

        lo, hi = float(target_range[0]), float(target_range[1])
        if hi <= lo:
            raise ValueError("target_range must satisfy hi > lo")

        # weights for watchers
        w_used = None
        if self.cfg.sweights and ("sweight" in self.data):
            w = self.data["sweight"].astype(np.float64, copy=False)
            w_used = np.abs(w) if use_abs_sweights_for_transforms else w

        # ---- targets: MinMax (unweighted) ----
        for col in list(self.cfg.target):
            if col not in self.data:
                raise KeyError(f"Missing target '{col}' in loaded data.")
            x = self.data[col].astype(np.float64, copy=False)

            mm = MinMaxScaler1D()
            mm.fit(x)
            y01 = mm.transform(x)  # [0,1]
            y = y01 * (hi - lo) + lo  # [lo,hi]

            self.data[col] = y.astype(np.float32, copy=False)
            self.transforms[col] = {"type": "minmax", "scaler": mm, "range": (lo, hi)}

        # ---- watchers: Weighted Gaussianization ----
        for col in list(self.cfg.watcher):
            if col not in self.data:
                raise KeyError(f"Missing watcher '{col}' in loaded data.")
            x = self.data[col].astype(np.float64, copy=False)

            g = WeightedGaussianizer1D(use_abs_weights=use_abs_sweights_for_transforms)
            g.fit(x, w_used)
            z = g.transform(x)

            self.data[col] = z.astype(np.float32, copy=False)
            self.transforms[col] = {"type": "gauss", "scaler": g}

    def to_tensors(self, device: Union[str, torch.device] = "cpu") -> None:
        """
        Export torch tensors:
          - tensor_data["target"]:  [N, len(target)]
          - tensor_data["watcher"]: [N, len(watcher)]
          - tensor_data["sweight"]: [N]  (optional)
        """
        if self.data is None:
            raise RuntimeError("Call load() (and optionally preprocess()) before to_tensors().")

        device = torch.device(device) if not isinstance(device, torch.device) else device

        target_np = np.stack([self.data[v] for v in self.cfg.target], axis=1)
        watcher_np = np.stack([self.data[v] for v in self.cfg.watcher], axis=1)

        self.tensor_data["target"] = torch.tensor(target_np, dtype=torch.float32, device=device)
        self.tensor_data["watcher"] = torch.tensor(watcher_np, dtype=torch.float32, device=device)

        if self.cfg.sweights and ("sweight" in self.data):
            self.tensor_data["sweight"] = torch.tensor(self.data["sweight"], dtype=torch.float32, device=device)

    def inverse_transform(self, var: str, arr: np.ndarray) -> np.ndarray:
        """
        Inverse-transform a variable back to original scale.
        Works for:
          - targets (minmax)
          - watchers (gauss)
        """
        if var not in self.transforms:
            raise KeyError(f"No transformer found for variable '{var}'. Did you preprocess or load transforms?")

        meta = self.transforms[var]

        if isinstance(meta, dict) and meta.get("type") == "minmax":
            mm: MinMaxScaler1D = meta["scaler"]
            lo, hi = meta["range"]
            arr = np.asarray(arr, dtype=np.float64)
            y01 = (arr - lo) / max(hi - lo, 1e-12)
            return mm.inverse_transform(y01)

        if isinstance(meta, dict) and meta.get("type") == "gauss":
            g: WeightedGaussianizer1D = meta["scaler"]
            return g.inverse_transform(arr)

        # backward compat: if you stored directly a scaler-like object
        if hasattr(meta, "inverse_transform"):
            return meta.inverse_transform(arr)

        raise TypeError(f"Unknown transform format for var '{var}': {type(meta)}")

    def transforms_state(self) -> Dict[str, Dict[str, Any]]:
        """
        Pickle-safe:
          var -> {type: "minmax"/"gauss", ...}
        """
        out: Dict[str, Dict[str, Any]] = {}
        for k, meta in self.transforms.items():
            if isinstance(meta, dict) and meta.get("type") == "minmax":
                mm: MinMaxScaler1D = meta["scaler"]
                out[k] = {
                    "type": "minmax",
                    "range": tuple(meta["range"]),
                    "scaler_state": mm.to_state(),
                }
            elif isinstance(meta, dict) and meta.get("type") == "gauss":
                g: WeightedGaussianizer1D = meta["scaler"]
                out[k] = {
                    "type": "gauss",
                    "scaler_state": g.to_state(),
                }
            else:
                # backward compat: assume gaussianizer-like
                out[k] = {"type": "gauss", "scaler_state": meta.to_state()}
        return out

    def load_transforms_state(self, state: Dict[str, Dict[str, Any]]) -> None:
        self.transforms = {}
        for k, meta in state.items():
            t = meta.get("type")
            if t == "minmax":
                mm = MinMaxScaler1D.from_state(meta["scaler_state"])
                self.transforms[k] = {"type": "minmax", "scaler": mm, "range": tuple(meta["range"])}
            elif t == "gauss":
                g = WeightedGaussianizer1D.from_state(meta["scaler_state"])
                self.transforms[k] = {"type": "gauss", "scaler": g}
            else:
                raise ValueError(f"Unknown transform type '{t}' for var '{k}'")

    def save_transforms(self, path: Union[str, "os.PathLike"]) -> str:
        """Save transforms + dataset config to a pickle file."""
        payload = {
            "dataset_cfg": asdict(self.cfg),
            "transforms": self.transforms_state(),
        }
        path = str(path)
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    def load_transforms(self, path: Union[str, "os.PathLike"]) -> Dict[str, Any]:
        """Load transforms + dataset config from a pickle file."""
        path = str(path)
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.load_transforms_state(payload["transforms"])
        return payload

    def apply_transforms(self) -> None:
        """Apply the stored transforms to self.data (in-place). Useful if you loaded transforms separately."""
        for var in self.cfg.target + self.cfg.watcher:
            if var not in self.transforms:
                raise KeyError(f"No transform found for variable '{var}' in dataset config.")
            if var not in self.data:
                raise KeyError(f"Variable '{var}' not found in dataset data for applying transforms.")
            meta = self.transforms[var]
            arr = self.data[var]
            if isinstance(meta, dict) and meta.get("type") == "minmax":
                mm: MinMaxScaler1D = meta["scaler"]
                lo, hi = meta["range"]
                y01 = mm.transform(arr)
                y = y01 * (hi - lo) + lo
                self.data[var] = y.astype(np.float32, copy=False)
            elif isinstance(meta, dict) and meta.get("type") == "gauss":
                g: WeightedGaussianizer1D = meta["scaler"]
                z = g.transform(arr)
                self.data[var] = z.astype(np.float32, copy=False)
            else:
                # backward compat: assume gaussianizer-like
                g = meta
                z = g.transform(arr)
                self.data[var] = z.astype(np.float32, copy=False)
