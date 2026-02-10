# pid-flow

Minimal package to train and use a **Conditional Flow Matching** model for **LHCb PID distributions** (optionally with (s)Weights).

This repo provides:
- ROOT loading via `uproot`
- preprocessing (targets with MinMax scaling, watchers with weighted Gaussianization)
- training (Flow / velocity MLP + FM objective)
- sampling + validation reports (PNG + HTML galleries)

---

## Package layout

- `pid_flow/data.py`
  - `PIDDataset`  
    Loads ROOT tuples with `uproot`, optional weight alignment, preprocessing, and exports tensors.
  - `WeightedGaussianizer1D`  
    Weighted empirical-CDF → Gaussian transform (supports signed weights by using `abs(w)`).

- `pid_flow/model.py`  
  MLP velocity field (`Flow`) + loss helpers + save/load utilities.

- `pid_flow/train.py`  
  Training loop + YAML defaults + CLI overrides + optional validation.

- `pid_flow/plotting.py`  
  Plot + HTML report utilities (saves into `plots/<model_stem>/` and `html/<model_stem>.html`).

---

## Environment setup (SWAN @ CERN)

Recommended workflow is SWAN with CUDA-enabled environment.

1. In SWAN, select a CUDA / PyTorch-enabled runtime (e.g. “CUDA” image).
2. In a notebook terminal (or SWAN terminal), install extras locally for your user:

```bash
pip install --upgrade --user pip
pip install --user flow_matching
pip install --user pidcalib2
```

If you are using this repo as a package (recommended):

```bash
cd /path/to/flow_matching_pid/repo
pip install -e . --user
```

> If SWAN uses a read-only base env, `--user` is typically required.

---

## Data inputs

This project expects a ROOT tuple (e.g. PIDCalib2 output tuple) and a tree like:

- `DstToD0Pi_D0ToKPi/DecayTree`

Weights can be handled in two ways:
- **In-tree**: `sweight` branch already exists in the main tuple
- **External**: provide a separate weight ROOT file containing `(order_index, sweight)` to align to the main tuple

---

## Configuration (YAML + CLI overrides)

Training uses defaults from YAML (example: `config.yaml`) and allows CLI to override any field.

Typical YAML keys:

```yaml
dataset:
  data_file: /path/to/file.root
  tree: DstToD0Pi_D0ToKPi/DecayTree
  samples: 1000000
  sweights: true
  weightFile: null
  weightTree: null
  ordering_vars: ["Dst_M - D_M", "D_M"]

features:
  target: ["K_PID_K", "K_PID_P", "K_PID_E", "K_PID_MU"]
  watcher: ["K_P", "K_PT", "K_ETA", "K_TRACK_CHI2NDOF"]

net:
  hidden_dim: 256
  vmax: 5.0

train:
  epochs: 100000
  bsize: 1024
  lr: 0.0005
  save_path: models/my_model.pt

validate:
  enable: true
  mode: monitoring   # monitoring | p_pt | p_eta | all
```

---

## Training

Run from the repo root:

```bash
python -m pid_flow.train \
  --config config.yaml \
  --epochs 200000 \
  --bsize 1024 \
  --save-path test \
  --validate \
  --validate-mode monitoring
```

Notes:
- `--validate` is a **flag** (do NOT pass `True/False`).
- If `--save-path` is `test`, then:
  - model and transforms are saved under `models/`
  - plots go to `plots/test/`
  - HTML report goes to `html/test.html`

---

## Validation-only mode

If you already have a trained model:

```bash
python -m pid_flow.train \
  --config config.yaml \
  --validate-only \
  --model-path test \
  --validate-mode all
```

This loads:
- model from `models/test.pt`
- transforms from `models/test.transforms.pkl`
and generates reports again.

---

## Output structure

Given `--save-path models/test.pt`:

- **Model checkpoint**
  - `models/test.pt`

- **Dataset transforms**
  - `models/test.transforms.pkl`

- **Plots**
  - `plots/test/*.png`

- **HTML report**
  - `html/test.html`

The HTML contains **relative paths** to images, so you can copy the `html/` and `plots/` folders together and it will still work.

---

## PIDCalib2 samples

PIDCalib2 sample definitions live in its `samples.json` (useful to locate centrally-produced calibration samples for different particle species). For example:

- PIDCalib2 `samples.json` (example reference used during development):  
  https://gitlab.cern.ch/lhcb-rta/pidcalib2/-/blob/master/src/pidcalib2/data/samples.json

Typical workflow:
- pick sample sets (e.g. kaons, pions, protons)
- train **one model per particle species** 

---

## References

### Flow Matching (official / community repo)
- facebookresearch **flow_matching**: https://github.com/facebookresearch/flow_matching

### Conditional Flow Matching library to study (potentially useful)
- **conditional-flow-matching**: https://github.com/atong01/conditional-flow-matching

### PID calibration tooling (LHCb)
- PIDCalib2 (source + metadata examples):
  - https://gitlab.cern.ch/lhcb-rta/pidcalib2/
  - sample definitions: https://gitlab.cern.ch/lhcb-rta/pidcalib2/-/blob/master/src/pidcalib2/data/samples.json
