"""Score the LaBr3 benchmark models (shared_model.py on the sample data) with the paper's protocol.

The paper's test set: 11 source positions (-5 ... 5 cm, 30 000 coincidences each) split into 10 subsets;
per subset, the CTR is the mean Gaussian FWHM over the positions (the TOF centred on the position-0
centroid, fitted over +- 0.6 ns), as notebooks/traditional_methods.ipynb. Reported: mean and standard
deviation over the subsets. Needs the lab's full dataset (not distributed) and notebooks/lab_dataset.py.

  python benchmarks/paper_protocol.py --results results/labr3_pos0 --data ../Pulsos15CM20250130_version2
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from mltiming.analysis import calculate_gaussian_center, get_gaussian_params
from mltiming.inference import load_checkpoint, time_of_flight

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'notebooks'))
from lab_dataset import Datos_LAB_GFN  # noqa: E402


def paper_protocol(tof, ds, positions, subsets = 10, nbins = 51):
    by_position = ds.get_TOF_slices_eval(tof)
    size = len(by_position[0]) // subsets
    ctr = []
    for i in range(subsets):
        sl = slice(i * size, (i + 1) * size)
        centroid = calculate_gaussian_center(by_position[0][None, sl], nbins = nbins, limit = 3)
        ctr.append(np.mean([get_gaussian_params(by_position[p][sl], centroid, range = 0.6, nbins = nbins)[0][2]
                            for p in positions]))
    return 1000 * np.array(ctr)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    p.add_argument('--results', required = True, help = 'folder of shared_model.py results (JSON per run)')
    p.add_argument('--data', required = True, help = 'folder of the Na22_norm_pos*_test.npz files')
    args = p.parse_args()

    ds = Datos_LAB_GFN(args.data)
    _, positions, _ = ds.load_params()
    test = np.asarray(ds.load_test_data())
    for path in sorted(glob.glob(os.path.join(args.results, 'seed*_*.json'))):
        result = json.load(open(path))
        if 'paper_protocol_mean_ps' in result:
            continue
        checkpoints = [load_checkpoint(c) for c in result['checkpoints']]
        _, _, tof = time_of_flight(checkpoints if len(checkpoints) == 2 else checkpoints[0], test[:, :, 0], test[:, :, 1])
        ctr = paper_protocol(tof, ds, positions)
        result.update(paper_protocol_subsets_ps = ctr.tolist(), paper_protocol_mean_ps = float(ctr.mean()),
                      paper_protocol_sd_ps = float(ctr.std()))
        with open(path, 'w') as f:
            json.dump(result, f, indent = 1)
        print(f"{os.path.basename(path)}: paper protocol CTR {ctr.mean():.1f} +/- {ctr.std():.1f} ps", flush = True)
