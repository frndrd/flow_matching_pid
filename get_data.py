import uproot
from apd import AnalysisData
from distutils.sysconfig import get_python_lib
import json
import sysconfig
import os, sys

pidcalib2path = get_python_lib()+'/pidcalib2'
samples_file = pidcalib2path + '/data/samples.json'
samples_file = 'samples.json'  # For local testing
with open(samples_file) as f:
    samples = json.load(f)

print(samples['2024_WithUT_block1_v2-MagUp-K'])

for iset in ['2024_WithUT_block1_v2-MagUp-K']:
    sample = samples[iset]
    if "calib_files" in sample.keys():
        datasets = AnalysisData("pid", sample["calib_files"]["analysis"])
        sample["files"] = datasets(
            polarity=sample["calib_files"]["polarity"],
            eventtype=sample["calib_files"]["eventtype"],
            datatype=sample["calib_files"]["datatype"],
            version=sample["calib_files"]["version"],
            name=sample["calib_files"]["name"],
        )
print(f"Sample {iset} has {len(sample['files'])} files.")
from glob import glob 
print('sweight dir:', sample['sweight_dir'])
# wfiles = glob('/eos/lhcb/wg/rta/WP4/PIDCalib2_sWeights/2024_WithUT/MagUp/DstToD0Pi_D0ToKPi/block1_v2/K/*')[:1]
wfiles = glob(sample['sweight_dir'].replace('root://eoslhcb.cern.ch/', '')+'*')
print(f'Found {len(wfiles)} sweight files.')
dfiles = {}
missing = []
for ifile in wfiles:
    idfile = sample["files"][0].rsplit('/', 1)[0] + '/' + ifile.split('/')[-1].replace('_sweights.root','.root')
    if idfile not in sample['files']:
        missing.append(idfile)
    else:
        dfiles[idfile] = 'root://eoslhcb.cern.ch/' + ifile
print(f'Missing {len(missing)} files')
print(f'Found {len(dfiles)} files matched successfully.')

watcher = [
    'K_GHOSTPROB',
    'K_NVPHITS',
    'K_TCHI2DOF',
    'K_BPVIP',
    'K_BPVIPCHI2',
    'K_BPVX',
    'K_BPVY',
    'K_BPVZ',
    'K_P',
    'K_PX',
    'K_PY',
    'nPVs',
    'nRich1Hits',
    'nRich2Hits',
    'eCalTot',
    'hCalTot'
]

target = [
    'K_PID_K',
    'K_PID_P',
    'K_PID_E',
    'K_PID_MU'
]

toread = ['D_M', 'Dst_M'] 

ordering_variables = ["Dst_M - D_M", "D_M"]

from tqdm import tqdm

# init plot P and PT of kaon before and after sweighting in a 2X2 plot
# init plot PIDK and PIDp of kaon before and after sweighting in a 2X2 plot
# init plot 2D distribution of K_PIDK vs K_PIDp before and after sweighting
# to be filled inside the loop

import matplotlib.pyplot as plt
import numpy as np


save_branches = toread + watcher + target + ["sweight"]

tname = "DstToD0Pi_D0ToKPi/DecayTree"

out_name = "2024_WithUT_block1_v2-MagUp-K.root"

# Create output file and an empty tree with known branch dtypes
# We'll infer dtypes from the first processed file.
out_file = uproot.recreate(out_name)

out_tree = None 

for idfile, iwfile in tqdm(dfiles.items(), total=len(dfiles)):
    
    iwfile = iwfile.replace('eos//lhcb', 'eos/lhcb')
    wdata = uproot.open(iwfile)['DstToD0Pi_D0ToKPi/DecayTree'].arrays(library='np')
    print(f"Processing file: {iwfile} with {len(wdata['sweight'])} entries")
    wmask = ~np.isnan(wdata['sweight'])
    print(f"Number of valid sweight entries: {np.sum(wmask)}")
    if np.sum(wmask) == 0:
        print("No valid sweight entries, skipping this file.")
        continue
    data = uproot.open(idfile)['DstToD0Pi_D0ToKPi/DecayTree'].arrays(toread+watcher+target, library='np')
    print(f"Read {len(data['D_M'])} entries from {idfile}")
    sort_indices = np.lexsort((data['D_M'], data['Dst_M'] - data['D_M']))
    data_sorted = {key: value[sort_indices] for key, value in data.items()}
    print(f"Sorted data arrays, final length: {len(data_sorted['D_M'])}")
    sort_indices_w = np.argsort(wdata['order_index'])
    data_sorted['sweight'] = wdata['sweight'][sort_indices_w]
    print(f"Sorted sweight array length: {len(data_sorted['sweight'])}")
    print(f"First 5 sweight values: {data_sorted['sweight'][:5]}")
    
    # mask the data
    data_masked = {key: value[wmask] for key, value in data_sorted.items()}

    if out_tree is None:
        # uproot needs dtypes; use current masked arrays to define them
        branch_types = {k: data_masked[k].dtype for k in save_branches}
        out_tree = out_file.mktree(f"{tname}", branch_types)

    print('Filling entries:', len(data_masked['sweight']))
    # --- append this file's masked data ---
    out_tree.extend({k: data_masked[k] for k in save_branches})

# close file
out_file.close()



