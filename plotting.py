from __future__ import annotations

import os
from pathlib import Path
from dataclasses import dataclass, field
import html as _html
from typing import List, Optional, Sequence, Union
from tqdm import tqdm

import matplotlib.pyplot as plt
import numpy as np
import torch

from matplotlib import cm
from sklearn.cluster import KMeans


# -------------------------
# Global matplotlib defaults for readability
# -------------------------
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 220,
    "font.size": 16,
    "axes.titlesize": 18,
    "axes.labelsize": 16,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 14,
})


def save_fig(fig, outpath: Path, dpi: int = 220):
    outpath = Path(outpath)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(outpath, dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


@dataclass
class ReportPaths:
    model_stem: str       # e.g. "test" from "models/test.pt"
    plots_dir: Path       # plots/test/
    html_path: Path       # html/test.html


def make_report_paths(model_path: Union[str, Path]) -> ReportPaths:
    mp = Path(model_path)
    model_stem = mp.stem
    plots_dir = Path("plots") / model_stem
    html_path = Path("html") / f"{model_stem}.html"
    return ReportPaths(model_stem=model_stem, plots_dir=plots_dir, html_path=html_path)


@dataclass
class HtmlGallery:
    """
    Incremental HTML gallery writer.

    - 2-column grid by default
    - Use fill(..., wide=True) to span full width for big plots
    """

    img_dir: Path
    html_path: Path
    title: str = "Plot Gallery"
    gap_px: int = 18
    _fh: Optional[object] = field(default=None, init=False, repr=False)
    _opened: bool = field(default=False, init=False, repr=False)

    def open(self) -> None:
        self.html_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.html_path.open("w", encoding="utf-8")
        self._opened = True

        t = _html.escape(self.title)
        self._fh.write(f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{t}</title>
  <style>
    body {{
      font-family: sans-serif;
      margin: 18px;
    }}

    /* 2 columns; use figure.wide to span both */
    .grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: {self.gap_px}px;
      align-items: start;
    }}

    figure {{
      margin: 0;
    }}

    figure.wide {{
      grid-column: 1 / -1;
    }}

    img {{
      width: 100%;
      height: auto;
      border: 1px solid #ddd;
      border-radius: 10px;
    }}

    figcaption {{
      font-size: 14px;
      color: #444;
      margin-top: 8px;
      word-break: break-word;
      line-height: 1.3;
    }}

    .break {{
      grid-column: 1 / -1;
      height: 1px;
      background: #eee;
      margin: 12px 0;
    }}
  </style>
</head>
<body>
  <h1>{t}</h1>
  <div class="grid">
""")

    def fill(self, img_path: Path, caption: Optional[str] = None, *, wide: bool = False) -> None:
        if not self._opened or self._fh is None:
            raise RuntimeError("Gallery not opened. Call open() first.")

        img_path = Path(img_path)
        src = os.path.relpath(img_path.resolve(), start=self.html_path.parent.resolve()).replace("\\", "/")
        cap = _html.escape(caption if caption is not None else img_path.stem)
        klass = "wide" if wide else ""

        self._fh.write(f"""
<figure class="{klass}">
  <a href="{src}" target="_blank" rel="noopener">
    <img src="{src}" loading="lazy" alt="{cap}">
  </a>
  <figcaption>{cap}</figcaption>
</figure>
""")

    def break_(self) -> None:
        if not self._opened or self._fh is None:
            raise RuntimeError("Gallery not opened. Call open() first.")
        self._fh.write('\n    <div class="break"></div>\n')

    def close(self) -> None:
        if not self._opened or self._fh is None:
            return
        self._fh.write("""  </div>
</body>
</html>
""")
        self._fh.close()
        self._fh = None
        self._opened = False


def _safe_mask_for_sweights(data) -> np.ndarray:
    """
    Return boolean mask selecting entries with finite sweights if present.
    If no sweights: all True.
    """
    if isinstance(getattr(data, "sweights", False), bool) and getattr(data, "sweights", False):
        sw = np.asarray(data.data.get("sweight"))
        if sw is None:
            return np.ones(len(next(iter(data.data.values()))), dtype=bool)
        return np.isfinite(sw)
    # also support case where dataset does not have .sweights but contains "sweight" key
    if "sweight" in getattr(data, "data", {}):
        sw = np.asarray(data.data["sweight"])
        return np.isfinite(sw)
    return np.ones(len(next(iter(data.data.values()))), dtype=bool)


def modelTrainMonitoring(
    *,
    model_path: str,
    flow,
    data,          # PIDDataset
    target: Sequence[str],
    loss_arr: Optional[Sequence[float]],
    device: str = "cpu",
    # extra needed for watcher distributions
    watcher: Optional[Sequence[str]] = None,
    # sampling / plotting controls
    n_samples: int = 10_000,
    n_steps: int = 100,
    plot_every: int = 20,
    bins_2d: int = 200,
    bins_1d: int = 100,
    x_range: tuple[float, float] = (-3.0, 3.0),
    y_range: tuple[float, float] = (-3.0, 3.0),
    xlim_1d: Optional[tuple[float, float]] = None,
    pulls_ylim: tuple[float, float] = (-5.0, 20.0),
) -> Path:
    """
    Writes a single HTML report:
      - images: plots/<model_stem>/*.png
      - html:   html/<model_stem>.html

    Additions:
      - BEFORE loss plot: target distributions + watcher distributions (weighted/unweighted when available)
    """
    paths = make_report_paths(model_path)
    paths.plots_dir.mkdir(parents=True, exist_ok=True)
    paths.html_path.parent.mkdir(parents=True, exist_ok=True)

    gallery = HtmlGallery(
        img_dir=paths.plots_dir,
        html_path=paths.html_path,
        title=f"FM PID Results: {paths.model_stem}",
    )
    gallery.open()

    # -------------------------
    # 0) Data distributions after preprocessing (targets + watchers)
    # -------------------------
    mask = _safe_mask_for_sweights(data)
    has_w = ("sweight" in getattr(data, "data", {})) and np.any(mask)

    # 0a) Targets overview
    if target is not None and len(target) > 0:
        fig, axs = plt.subplots(1, len(target), figsize=(7 * len(target), 6))
        if len(target) == 1:
            axs = [axs]

        for i, var in enumerate(target):
            arr = np.asarray(data.data[var])
            arr = arr[mask] if arr.shape[0] == mask.shape[0] else arr
            edges = np.linspace(np.nanmin(arr), np.nanmax(arr), bins_1d + 1)

            axs[i].hist(arr, bins=edges, density=True, histtype="stepfilled", alpha=0.35, label="unweighted")
            if has_w:
                w = np.asarray(data.data["sweight"])[mask]
                axs[i].hist(arr, bins=edges, density=True, histtype="step", linewidth=2, label="weighted", weights=w)

            axs[i].set_title(f"Target: {var}")
            axs[i].set_xlabel(var)
            axs[i].set_ylabel("Density")
            axs[i].grid(True, alpha=0.15)
            axs[i].legend(loc="best", frameon=True)

        plt.tight_layout()
        img_file = paths.plots_dir / f"targets_post_preprocess_{paths.model_stem}.png"
        save_fig(fig, img_file)
        gallery.fill(img_path=img_file, caption="Targets after preprocessing (unweighted/weighted)", wide=True)
        gallery.break_()

    # 0b) Watchers overview (grid)
    if watcher is None:
        # try to infer from dataset config
        watcher = getattr(getattr(data, "cfg", None), "watcher", None)

    if watcher is not None and len(watcher) > 0:
        watcher = [w for w in watcher if w is not None]
        num_watchers = len(watcher)

        num_cols = 4
        num_rows = (num_watchers + num_cols - 1) // num_cols

        fig, axs = plt.subplots(num_rows, num_cols, figsize=(18, 6 * num_rows))
        axs = np.array(axs).reshape(-1)

        for i, var in enumerate(watcher):
            arr = np.asarray(data.data[var])
            arr = arr[mask] if arr.shape[0] == mask.shape[0] else arr

            axs[i].hist(arr, bins=100, density=True, histtype="stepfilled", alpha=0.35, label="unweighted")
            if has_w:
                w = np.asarray(data.data["sweight"])[mask]
                axs[i].hist(arr, bins=100, density=True, histtype="step", linewidth=2, label="weighted", weights=w)

            axs[i].set_title(f"Watcher: {var}")
            axs[i].set_xlabel(var)
            axs[i].set_ylabel("Density")
            axs[i].grid(True, alpha=0.15)
            axs[i].legend(loc="best", frameon=True)

        # remove empty subplots
        for j in range(num_watchers, len(axs)):
            fig.delaxes(axs[j])

        plt.tight_layout()
        img_file = paths.plots_dir / f"watchers_post_preprocess_{paths.model_stem}.png"
        save_fig(fig, img_file)
        gallery.fill(img_path=img_file, caption="Watchers after preprocessing (unweighted/weighted)", wide=True)
        gallery.break_()

    # -------------------------
    # 1) Loss curve
    # -------------------------
    if loss_arr is not None and len(loss_arr) > 0:
        fig, ax = plt.subplots(figsize=(12, 7))
        ax.plot(loss_arr, linewidth=2)
        ax.set_xlabel("Iteration (x100)")
        ax.set_ylabel("Loss")
        ax.set_title("Training Loss Curve")
        ax.grid(True, alpha=0.2)

        img_file = paths.plots_dir / f"loss_{paths.model_stem}.png"
        save_fig(fig, img_file)
        gallery.fill(img_path=img_file, caption="Training Loss Curve", wide=True)
        gallery.break_()

    # -------------------------
    # 2) Sampling evolution (one snapshot per image)
    # -------------------------
    if len(target) >= 2:
        with torch.no_grad():
            x = torch.randn(n_samples, len(target), device=device)

            rand_indices = torch.randint(
                0, data.tensor_data["watcher"].shape[0], (n_samples,), device=device
            )
            c_eval = data.tensor_data["watcher"][rand_indices].to(device)

            time_steps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)

            plot_indices = list(range(0, n_steps + 1, plot_every))
            if plot_indices[-1] != n_steps:
                plot_indices.append(n_steps)

            x_min, x_max = x_range
            y_min, y_max = y_range

            def save_frame(x_now: torch.Tensor, step_i: int):
                fig, ax = plt.subplots(figsize=(11, 9))
                ax.hist2d(
                    x_now[:, 0].detach().cpu().numpy(),
                    x_now[:, 1].detach().cpu().numpy(),
                    bins=bins_2d,
                    range=[[x_min, x_max], [y_min, y_max]],
                )
                ax.set_title(f"Sampling snapshot: t={time_steps[step_i].item():.2f} (step {step_i}/{n_steps})")
                ax.set_xlabel(str(target[0]))
                ax.set_ylabel(str(target[1]))
                ax.set_xlim(x_min, x_max)
                ax.set_ylim(y_min, y_max)

                img_file = paths.plots_dir / f"sampling_snapshot_step_{step_i:04d}_{paths.model_stem}.png"
                save_fig(fig, img_file)
                gallery.fill(
                    img_path=img_file,
                    caption=f"Sampling snapshot t={time_steps[step_i].item():.2f}",
                    wide=False,
                )

            save_frame(x, 0)

            for i in range(n_steps):
                x = flow.step(x_t=x, t_start=time_steps[i], t_end=time_steps[i + 1], c=c_eval)
                if (i + 1) in plot_indices:
                    save_frame(x, i + 1)

        rand_idx_cpu = rand_indices.detach().cpu().numpy()
        x_cpu = x.detach().cpu().numpy()
        gallery.break_()
    else:
        with torch.no_grad():
            rand_indices = torch.randint(
                0, data.tensor_data["watcher"].shape[0], (n_samples,), device=device
            )
            c_eval = data.tensor_data["watcher"][rand_indices].to(device)
            x = torch.randn(n_samples, len(target), device=device)
            time_steps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
            for i in range(n_steps):
                x = flow.step(x_t=x, t_start=time_steps[i], t_end=time_steps[i + 1], c=c_eval)

        rand_idx_cpu = rand_indices.detach().cpu().numpy()
        x_cpu = x.detach().cpu().numpy()

    # -------------------------
    # 3) 1D comparisons
    # -------------------------
    # (keep has_w from above; it is about availability/finite sweights)
    ledges: List[np.ndarray] = []
    for var in target:
        dsel = np.asarray(data.data[var])[rand_idx_cpu]
        edges = np.linspace(dsel.min(), dsel.max(), bins_1d + 1)
        ledges.append(edges.copy())

    fig, axs = plt.subplots(1, len(target), figsize=(7 * len(target), 6))
    if len(target) == 1:
        axs = [axs]

    for i, var in enumerate(target):
        dsel = np.asarray(data.data[var])[rand_idx_cpu]
        edges = ledges[i]

        axs[i].hist(x_cpu[:, i], bins=edges, density=True, histtype="step", linewidth=2, label="generated")
        axs[i].hist(dsel, bins=edges, density=True, histtype="step", linewidth=2, label="data unweighted")
        if ("sweight" in data.data):
            wsel2 = np.asarray(data.data["sweight"])[rand_idx_cpu]
            # only use weights if finite
            m2 = np.isfinite(wsel2)
            if np.any(m2):
                axs[i].hist(dsel[m2], bins=edges, density=True, histtype="step", linewidth=2,
                            label="data weighted", weights=wsel2[m2])

        axs[i].set_title(str(var))
        axs[i].set_xlabel(str(var))
        axs[i].set_ylabel("Density")
        if xlim_1d is not None:
            axs[i].set_xlim(*xlim_1d)
        axs[i].legend(loc="best", frameon=True)
        axs[i].grid(True, alpha=0.15)

    plt.tight_layout()
    img_file = paths.plots_dir / f"target_1d_compare_{paths.model_stem}.png"
    save_fig(fig, img_file)
    gallery.fill(img_path=img_file, caption="1D targets: generated vs data (unweighted/weighted)", wide=True)
    gallery.break_()

    # -------------------------
    # 4) Pulls
    # -------------------------
    if "sweight" in data.data:
        wsel = np.asarray(data.data["sweight"])[rand_idx_cpu]
        m = np.isfinite(wsel)
        if np.any(m):
            fig, axs = plt.subplots(1, len(target), figsize=(7 * len(target), 6))
            if len(target) == 1:
                axs = [axs]

            for i, var in enumerate(target):
                gen_counts, bin_edges = np.histogram(x_cpu[:, i], bins=ledges[i])
                data_counts, _ = np.histogram(np.asarray(data.data[var])[rand_idx_cpu][m], bins=ledges[i], weights=wsel[m])

                denom = np.sqrt(np.abs(data_counts))
                denom[denom < 1.0] = 1.0
                pulls = (gen_counts - data_counts) / denom

                bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])
                axs[i].bar(bin_centers, pulls, width=(bin_edges[1] - bin_edges[0]), alpha=0.7)
                axs[i].axhline(0.0, linestyle="--", linewidth=2)
                axs[i].set_title(f"Pulls: {var}")
                axs[i].set_xlabel(str(var))
                axs[i].set_ylabel("Pull")
                if xlim_1d is not None:
                    axs[i].set_xlim(*xlim_1d)
                axs[i].set_ylim(*pulls_ylim)
                axs[i].grid(True, alpha=0.15)

            plt.tight_layout()
            img_file = paths.plots_dir / f"target_pulls_{paths.model_stem}.png"
            save_fig(fig, img_file)
            gallery.fill(img_path=img_file, caption="Pulls: generated vs weighted data", wide=True)
            gallery.break_()

    # -------------------------
    # 5) 2D comparison (first two targets)
    # -------------------------
    if len(target) >= 2:
        d0 = np.asarray(data.data[target[0]])[rand_idx_cpu]
        d1 = np.asarray(data.data[target[1]])[rand_idx_cpu]
        # evaluate x_range and y_range from data d0 and d1
        x_min, x_max = d0.min()*0.9, d0.max()*1.1
        y_min, y_max = d1.min()*0.9, d1.max()*1.1
        '''x_min, x_max = x_range
        y_min, y_max = y_range'''

        fig, axs = plt.subplots(1, 2, figsize=(18, 7))

        # set cmap different
        axs[0].hist2d(x_cpu[:, 0], x_cpu[:, 1], bins=bins_2d, range=[[x_min, x_max], [y_min, y_max]], cmap="Blues")
        axs[0].set_title("Generated (t=1)")
        axs[0].set_xlabel(str(target[0]))
        axs[0].set_ylabel(str(target[1]))
        axs[0].set_xlim(x_min, x_max)
        axs[0].set_ylim(y_min, y_max)

        
        if "sweight" in data.data:
            wsel2 = np.asarray(data.data["sweight"])[rand_idx_cpu]
            m2 = np.isfinite(wsel2)
            if np.any(m2):
                axs[1].hist2d(d0[m2], d1[m2], bins=bins_2d, range=[[x_min, x_max], [y_min, y_max]], weights=wsel2[m2], cmap="Oranges")
                axs[1].set_title("Data (weighted)")
            else:
                axs[1].hist2d(d0, d1, bins=bins_2d, range=[[x_min, x_max], [y_min, y_max]])
                axs[1].set_title("Data (unweighted)")
        else:
            axs[1].hist2d(d0, d1, bins=bins_2d, range=[[x_min, x_max], [y_min, y_max]])
            axs[1].set_title("Data (unweighted)")

        axs[1].set_xlabel(str(target[0]))
        axs[1].set_ylabel(str(target[1]))
        axs[1].set_xlim(x_min, x_max)
        axs[1].set_ylim(y_min, y_max)

        for ax in axs:
            ax.grid(True, alpha=0.1)

        plt.tight_layout()
        img_file = paths.plots_dir / f"target_2d_compare_{paths.model_stem}.png"
        save_fig(fig, img_file)
        gallery.fill(img_path=img_file, caption=f"2D density: {target[0]} vs {target[1]} (generated vs data)", wide=True)
        gallery.break_()

    gallery.close()
    return paths.html_path


def pPtHtmlValidation(
    *,
    flow,
    data,
    model_path: Union[str, Path],
    target: Sequence[str],
    device: Union[str, torch.device],
    n_clusters: int = 50,
    n_steps: int = 100,
    sigma: float = 1.0,
    nhbins: int = 100,
    random_state: int = 0,
    samplemin: int = 100_000,
    gallery_title: str = "Flow Matching PID Results",
) -> Path:
    device = torch.device(device) if not isinstance(device, torch.device) else device

    # physical vars
    print('P min max:', np.asarray(data.data["K_P"]).min(), np.asarray(data.data["K_P"]).max())
    P = data.inverse_transform("K_P", np.asarray(data.data["K_P"]))
    print('P min max:', np.asarray(P).min(), np.asarray(P).max())
    PX = data.inverse_transform("K_PX", np.asarray(data.data["K_PX"]))
    PY = data.inverse_transform("K_PY", np.asarray(data.data["K_PY"]))
    PT = np.sqrt(PX**2 + PY**2)

    values = np.vstack([P, PT]).T
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state).fit(values)
    data_bins = kmeans.labels_

    paths = make_report_paths(model_path)
    paths.plots_dir.mkdir(parents=True, exist_ok=True)
    paths.html_path.parent.mkdir(parents=True, exist_ok=True)
    # add p_pt_validation to html title
    html_path = paths.html_path.with_name(paths.html_path.stem + "_p_pt_validation.html")
    gallery = HtmlGallery(img_dir=paths.plots_dir, html_path=html_path, title=gallery_title)
    gallery.open()

    # overview plot (make it big)
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = cm.get_cmap("tab20", n_clusters)
    for ibin in range(n_clusters):
        idx = np.where(data_bins == ibin)[0]
        if len(idx) == 0:
            continue
        ax.scatter(P[idx], PT[idx], s=6, color=cmap(ibin), label=f"Bin {ibin}")

    ax.set_xlabel("K_P")
    ax.set_ylabel("K_PT")
    ax.set_title("Data binned in P-PT space (KMeans)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(ncol=2, fontsize=10, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    plt.tight_layout()

    img_file = paths.plots_dir / f"p_pt_kmeans_bins_{paths.model_stem}.png"
    save_fig(fig, img_file)
    gallery.fill(img_path=img_file, caption="KMeans bins in P–PT space (legend: bin id)", wide=True)
    gallery.break_()

    time_steps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)

    has_w = ("sweight" in data.data)

    for ibin in tqdm(range(n_clusters), desc="Processing bins"):
        bin_indices = np.where(data_bins == ibin)[0]
        if len(bin_indices) == 0:
            continue

        c_eval = data.tensor_data["watcher"][bin_indices].to(device)
        if len(bin_indices) < samplemin:
            repeat_factor = int(np.ceil(samplemin / len(bin_indices)))
            c_eval = c_eval.repeat(repeat_factor, 1)[:samplemin]

        pred = (torch.randn(len(c_eval), len(target), device=device) * sigma)
        with torch.no_grad():
            for i in range(n_steps):
                pred = flow.step(x_t=pred, t_start=time_steps[i], t_end=time_steps[i + 1], c=c_eval)
        pred_np = pred.detach().cpu().numpy()

        bindata = np.stack([np.asarray(data.data[var])[bin_indices] for var in target], axis=0)
        wbindata = np.asarray(data.data["sweight"])[bin_indices] if has_w else None

        flag = f"P in [{P[bin_indices].min():.2g}, {P[bin_indices].max():.2g}], " \
               f"PT in [{PT[bin_indices].min():.2g}, {PT[bin_indices].max():.2g}]"

        fig, axs = plt.subplots(1, len(target), figsize=(10 * len(target), 10))
        for j, var in enumerate(target):
            
            xmin = bindata[j, :].min()
            xmax = bindata[j, :].max()
            edges = np.linspace(xmin, xmax, nhbins + 1)

            axs[j].hist(pred_np[:, j], bins=edges, density=True, histtype="step", linewidth=2, label="generated")
            axs[j].hist(bindata[j, :], bins=edges, density=True, histtype="step", linewidth=2, label="data unweighted")
            if has_w:
                axs[j].hist(bindata[j, :], bins=edges, density=True, histtype="step", linewidth=2,
                            label="data weighted", weights=wbindata)

            axs[j].set_title(f"Bin {ibin} - {var}\n{flag}")
            axs[j].set_xlabel(str(var))
            axs[j].set_ylabel("Density")
            axs[j].legend(loc="best", frameon=True)
            axs[j].grid(True, alpha=0.15)
        plt.tight_layout()

        img_file = paths.plots_dir / f"bin_{ibin:03d}_p_pt_target_{paths.model_stem}.png"
        save_fig(fig, img_file)
        gallery.fill(img_path=img_file, caption=f"Bin {ibin}", wide=True)

        gallery.break_()

    gallery.close()
    return html_path


def pEtaHtmlValidation(
    *,
    flow,
    data,
    model_path: Union[str, Path],
    target: Sequence[str],
    device: Union[str, torch.device],
    nP: int = 10,
    nEta: int = 10,
    n_steps: int = 100,
    sigma: float = 1.0,
    nhbins: int = 100,
    eps: float = 1e-12,
    samplemin: int = 100_000,
    gallery_title: str = "Flow Matching PID Results",
) -> Path:
    device = torch.device(device) if not isinstance(device, torch.device) else device

    P = data.inverse_transform("K_P", np.asarray(data.data["K_P"]))
    PX = data.inverse_transform("K_PX", np.asarray(data.data["K_PX"]))
    PY = data.inverse_transform("K_PY", np.asarray(data.data["K_PY"]))
    PT = np.sqrt(PX**2 + PY**2)

    PZ = np.sqrt(np.clip(P**2 - PT**2, 0.0, None))
    eta = np.arcsinh(PZ / np.clip(PT, eps, None))

    n_bins = nP * nEta
    P_edges = np.quantile(P, np.linspace(0, 1, nP + 1))
    eta_edges = np.quantile(eta, np.linspace(0, 1, nEta + 1))

    iP = np.clip(np.digitize(P, P_edges) - 1, 0, nP - 1)
    iEta = np.clip(np.digitize(eta, eta_edges) - 1, 0, nEta - 1)
    etadata_bins = iP * nEta + iEta

    paths = make_report_paths(model_path)
    paths.plots_dir.mkdir(parents=True, exist_ok=True)
    paths.html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path = paths.html_path.with_name(paths.html_path.stem + "_p_eta_validation.html")
    gallery = HtmlGallery(img_dir=paths.plots_dir, html_path=html_path, title=gallery_title)
    gallery.open()

    # big overview plot
    fig, ax = plt.subplots(figsize=(10, 8))
    sc = ax.scatter(P, eta, c=etadata_bins, s=4)
    ax.set_xlabel("K_P")
    ax.set_ylabel("eta")
    ax.set_title("Equal-occupancy binning in (P, eta)")
    ax.set_xscale("log")
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Bin id (iP*nEta + iEta)")
    plt.tight_layout()

    img_file = paths.plots_dir / f"p_eta_bins_{paths.model_stem}.png"
    save_fig(fig, img_file)
    gallery.fill(img_path=img_file, caption="Binning in P–eta space (color = bin id)", wide=True)
    gallery.break_()

    time_steps = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    has_w = ("sweight" in data.data)

    for ibin in tqdm(range(n_bins), desc="Processing bins"):
        bin_indices = np.where(etadata_bins == ibin)[0]
        if len(bin_indices) == 0:
            continue

        c_eval = data.tensor_data["watcher"][bin_indices].to(device)

        if len(bin_indices) < samplemin:
            # if too few samples, duplicate c_eval to reach samplemin
            repeat_factor = int(np.ceil(samplemin / len(bin_indices)))
            c_eval = c_eval.repeat(repeat_factor, 1)[:samplemin]

        pred = (torch.randn(len(c_eval), len(target), device=device) * sigma)

        with torch.no_grad():
            for i in range(n_steps):
                pred = flow.step(x_t=pred, t_start=time_steps[i], t_end=time_steps[i + 1], c=c_eval)
        pred_np = pred.detach().cpu().numpy()

        bindata = np.stack([np.asarray(data.data[var])[bin_indices] for var in target], axis=0)
        wbindata = np.asarray(data.data["sweight"])[bin_indices] if has_w else None

        flag = (
            f"P in [{P[bin_indices].min():.2g}, {P[bin_indices].max():.2g}], "
            f"eta in [{eta[bin_indices].min():.2g}, {eta[bin_indices].max():.2g}]"
        )
        fig, axs = plt.subplots(1, len(target), figsize=(10 * len(target), 10))
        for j, var in enumerate(target):
            xmin = bindata[j, :].min()
            xmax = bindata[j, :].max()
            edges = np.linspace(xmin, xmax, nhbins + 1)

            axs[j].hist(pred_np[:, j], bins=edges, density=True, histtype="step", linewidth=2, label="generated")
            axs[j].hist(bindata[j, :], bins=edges, density=True, histtype="step", linewidth=2, label="data unweighted")
            if has_w:
                axs[j].hist(bindata[j, :], bins=edges, density=True, histtype="step", linewidth=2,
                            label="data weighted", weights=wbindata)

            axs[j].set_title(f"Bin {ibin} - {var}\n{flag}")
            axs[j].set_xlabel(str(var))
            axs[j].set_ylabel("Density")
            axs[j].legend(loc="best", frameon=True)
            axs[j].grid(True, alpha=0.15)
        plt.tight_layout()

        img_file = paths.plots_dir / f"bin_{ibin:03d}_p_eta_target_{paths.model_stem}.png"
        save_fig(fig, img_file)
        gallery.fill(img_path=img_file, caption=f"Bin {ibin}", wide=True)

        gallery.break_()

    gallery.close()
    return html_path
