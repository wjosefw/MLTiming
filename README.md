<p align="center">
  <img src="docs/scheme.png" alt="MLTiming scheme" width="800"/>
</p>

<h1 align="center">MLTiming</h1>

<p align="center">
  Train neural networks to timestamp radiation-detector pulses using singles only.
  <br/>
  <a href="https://github.com/wjosefw/MLTiming/actions/workflows/tests.yml"><img src="https://github.com/wjosefw/MLTiming/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <a href="https://doi.org/10.1109/TRPMS.2026.3673922"><img src="https://img.shields.io/badge/paper-10.1109%2FTRPMS.2026.3673922-informational" alt="paper"></a>
</p>

MLTiming trains a small network to assign a timestamp to each pulse of a radiation detector, using only that detector's own pulses: no coincidences with another detector and no simulations. Each pulse is copied twice with two known random delays (a *virtual pair*), and the network is trained so that the difference of its outputs on the two copies equals the difference of the delays. *A1 pairs* go one step further: each copy also gets its own rise-time stretch and its own baseline noise, measured on the detector's own pulses. A trained model per detector then gives the coincidence time of flight (TOF) of any detector pair.

The method is described in ["MLTiming: Pairwise-Constrained Learning for Improving Timing Resolution in TOF-PET"](https://doi.org/10.1109/TRPMS.2026.3673922), IEEE Transactions on Radiation and Plasma Medical Sciences (2026). Four architectures are included: a CNN and an MLP on the cropped waveform (`CNN`, `MLPWAVE`), and an MLP and a KAN on its moments (`MLP`, `KAN`).

## Installation

```bash
git clone https://github.com/wjosefw/MLTiming.git
cd MLTiming
conda env create -f environment.yml     # or, in an environment of your own: pip install -e ".[dev,notebooks]"
conda activate mltiming
```

This installs the `mltiming` package and command. A GPU speeds up training but is not required. KAN models also need [efficient-kan](https://github.com/Blealtan/efficient-kan): `pip install -e ".[kan]"`.

## Try it in one minute

No data needed: synthetic events of two detectors (0.2 ns sampling, 0.1 ns time jitter per detector, so perfect timing gives a CTR of 333 ps) and their experiment file:

```bash
python -m mltiming.synthetic example_data
mltiming prepare example_data/experiment.yaml
mltiming train example_data/experiment.yaml
mltiming infer example_data/experiment.yaml
```

On a CPU it takes about half a minute (40 epochs, about 15 s per detector). `infer` prints the CTR table, also saved in `example_data/prepared/results_CNN_regular.md`: on the held-out half, LED 340 ps, CFD 349 ps, CNN 334 ps. Synthetic pulses all have the same shape, so the network has little to learn beyond the leading edge; real detectors are where it gains (see the paper).

## Your own data

One NumPy array of your digitised waveforms, `(N, M, C)`: N events, M samples, C channels, where row *i* of every channel is the same event. The pulses must be **positive and baseline-subtracted**, with their raw amplitudes (the energy is their area): flip the sign and subtract the baseline before saving the array (`np.save('run.npy', x)`); `prepare` refuses a channel whose pulses look negative or whose baseline is not at zero (its median further from zero than 3 times its noise sd), and `train` checks the same on the baseline it measures. Then one experiment file (`mltiming config > experiment.yaml` writes one with every setting and what it does):

```yaml
data: run.npy                 # the array: .npy, or .npz with the array under the key 'data'
out: prepared                 # where everything goes
time_step: 0.2                # sampling step, ns
detectors: {A: 0, B: 1}       # the channel of each detector
pairs: regular                # regular (each pulse paired with itself), A1 or splice (see Regular, A1 or splice pairs)
n_train: 15000                # training coincidences (default 15000)
n_val: 5000                   # validation coincidences (default 5000)
epochs: 500                   # any training setting
```

```bash
mltiming prepare experiment.yaml
mltiming train experiment.yaml
mltiming infer experiment.yaml
```

1. **`prepare`**: each pulse's energy (the area of the whole record) and a gate on the 511 keV photopeak per detector (fitted, ±FWHM/2; `energy.png` shows the spectra and gates). Then the splits, all from coincidences (two detectors in their gates), in time order: the first `n_train` are the training events, the next `n_val` the validation events, and every coincidence after them is the test set. Each detector's training and validation singles are its pulses in those events (with two detectors, all of them); each pair's validation and test coincidences are kept as pairs. A small run needs smaller `n_train` and `n_val`: the command says so if too few coincidences are left to test on.
2. **`train`**: one model per detector, on that detector's singles only, saved as `out/models/<model_type>_<pairs>_<detector>`, with its figures in `out/models/figures/`: `_crop.png` (the crop and the pair delays on its training pulses), `_loss.png` (the loss curves; with patience, the kept epoch marked), `_val_delays.png` and `_val_error.png` (the validation pairs), and for A1 and splice `_a1.png` / `_splice.png` (their measured settings on the median pulse, and example pairs). Changing `model_type` or `pairs` and training again keeps the other models. Training runs `epochs` epochs and keeps the last; with `patience: 100` it stops once the validation loss has not reached a new minimum for 100 epochs and keeps the weights of its lowest epoch (`infer` says which epoch). To train a model further, raise `epochs` (or `patience`, for a run patience stopped) and run `train` again: it continues from where the last run ended (saved in `<model>_state.pt`), and gives the model one run with those settings would. This needs every other setting and the prepared data unchanged (`train` refuses otherwise; delete the `_state.pt` file to train from scratch); a run the new settings would have ended too trains again from the start. With `ctr_every: 25` (two detectors or more), `train` also times each pair's validation coincidences every 25 epochs and draws the CTR against epoch, `figures/<model_type>_<pairs>_ctr_epochs.png`, to see where training stops improving (the knee); choosing the epochs from it leaves the test set untouched.
3. **`infer`**: the CTR of LED, CFD and the network on each detector pair's test coincidences, in `out/results_<model_type>_<pairs>.md` (and `.json`), with their held-out TOF histograms in `out/results_<model_type>_<pairs>.png`; each model's results stay beside the others'. The LED level and the CFD (fraction, delay) are chosen on the even-numbered coincidences and every CTR is reported on the odd ones (held out: choosing the best of many settings on the events it is reported on flatters it), and on all of them. More than two detectors: every pair is timed on its own coincidences.

To time new data with the trained models: `mltiming infer experiment.yaml --data new.npy` (an array laid out as `data`, no energy gate) prints the CTR of every pair, and `--output times.npz` saves every detector's timestamps. Both paths are from the current directory, not from the experiment file as `data` and `out` are. The timestamps are in ns from the first sample, up to a constant of each model: only differences between detectors are meaningful.

Every setting is checked before a command does any work, and `train` and `infer` refuse a file whose data keys (or `threshold`) differ from those the data were prepared with: run `prepare` again after changing them. The data keys, all optional except those marked required:

| Key | What it is |
|---|---|
| `data`, `out`, `time_step` | required: the array, the output folder (both relative to the experiment file), the sampling step (ns) |
| `pairs` | required: `regular` (each pulse paired with itself: two copies, each delayed at random) `A1` (each copy also with its own rise-time stretch and baseline noise) or `splice` (each copy with the pulse's foot, another pulse's upper edge and its own baseline noise); see [Regular, A1 or splice pairs](#regular-a1-or-splice-pairs). |
| `detectors` | required: `{name: channel}`, the channel of each detector |
| `n_train`, `n_val` | training and validation coincidences (15000, 5000): with two detectors, each detector's training and validation singles |
| `n_events` | use only the first events of the array (default all) |
| `gate` | `{name: [lo, hi]}` in pulse area (summed over the record's samples: data units × samples, as `out/energy.png` shows it), instead of the fitted photopeak |
| `gate_fwhm` | width of the fitted gate in photopeak FWHM (1) |
| `photopeak_search` | `{name: [lo, hi]}`: where to look for the photopeak (default the highest-energy clear peak) |
| `baseline_samples` | samples of baseline at the start of each record; only for records with a short pre-trigger (see [Training settings](#training-settings)) |

## Training settings

`mltiming config` prints every setting with what it does ([src/mltiming/default.yaml](src/mltiming/default.yaml)): the network (`model_type`: `CNN`, `MLPWAVE`, `MLP` or `KAN`), the training pairs (`pairs`), `epochs`, `patience`, `learning_rate`, `seed` and the rest. Keys left out keep their defaults, and a mistyped key or value stops the command with its name.

The crop and the pair delays set how much of the rising edge the network sees, and timing works best when it sees only its first part. By default they are measured on each detector's own training pulses, from its baseline noise and its rising edge:

- **Start of the crop:** a typical pulse keeps 4 samples of baseline before it leaves the noise (the point where its edge reaches 3 baseline standard deviations).
- **End of the crop:** a typical pulse, undelayed, is cut where its edge reaches about 30 % of the maximum.
- **Delays:** as long as possible while even the most-delayed copy still shows the edge up to 5 % of the maximum (the timing level); a copy showing only baseline cannot be timed. Measured on the edge in ns, so it follows the pulse at any sampling step.

The crop stays aligned on the 10 % crossing (`threshold`): its reference is the *edge sample*, the last sample at or below 10 % before the crossing. Training prints the measured window as `before + after` samples: `before` samples before the edge sample and `after` from it on. On the paper's LaBr<sub>3</sub> + PMT data at 0.2 ns it is 8 + 5 samples with delays up to 1 ns, the published setting; a slower, noisier detector gets a different window (6 before, 8 after, 1.6 ns on one we tested). Set `before_ns`, `after_ns` and `max_delay_ns` to fix them instead. The baseline noise is measured on the first 40 ns of each record, ending 8 ns before the edge. How much baseline a record has depends on the dataset (the pre-trigger it was acquired with): usually 40 ns are there, but not always. For records with a shorter pre-trigger, set `baseline_samples` (the samples of baseline at the start of each record); training stops with a message if fewer than 10 samples are left.

## More

### Python

From your own array, without the energy gate (`mltiming prepare` adds it):

```python
import numpy as np
from mltiming.config import Config
from mltiming.preprocessing import normalize_by_max
from mltiming.training import train_model
from mltiming.inference import time_of_flight
from mltiming.analysis import coincidence_resolution

x = normalize_by_max(np.load('run.npy').astype(np.float32))   # (N, M, 2), each pulse divided by its maximum
train, val, test = x[:15000], x[15000:20000], x[20000:]        # time order; row i is the same event in both
for ch in (0, 1):
    train_model(train[:, :, ch], val[:, :, ch], Config(time_step = 0.2, epochs = 500), name = f'CNN_ch{ch}')

t0, t1, tof = time_of_flight(['models/CNN_ch0', 'models/CNN_ch1'], test[:, :, 0], test[:, :, 1], time_step = 0.2)
offset, fit = coincidence_resolution(tof)
print(f'CTR {1000 * fit.fwhm:.1f} ps')
```

The [usage guide](docs/mltiming_guide.pdf) (PDF) covers every command, setting and common error. The [quickstart notebook](notebooks/quickstart.ipynb) goes through the same steps on synthetic coincidences, with plots of the crop and the pairs, and compares MLTiming with leading-edge (LED) and constant-fraction (CFD) discrimination on the same test events.

### One model per detector, or one shared model

Since training uses singles only, one model can also learn from the pulses of several detectors pooled, and then times all of them (in Python: `train_model` on the pulses of both detectors concatenated, and that one checkpoint for both in `time_of_flight`). On the paper's data (<sup>22</sup>Na between two LaBr<sub>3</sub>(Ce) detectors on PMTs, 0.2 ns; CNN, 500 epochs, seed 42, delays up to 1.0 ns):

| Models | CTR (ps) | Training time |
|---|---|---|
| One per detector | 238.7 ± 1.0 | 10 + 12 min |
| One shared | 240.4 ± 1.2 | 15 min |

The two are the same within the fit errors (one seed), and the shared model takes one training run for both detectors.

### Regular, A1 or splice pairs

All three are virtual pairs, made from each detector's own singles. Either is chosen with `pairs` in the experiment file, on the same prepared data, and all train with the same settings (`epochs`, `patience`, ...); their models are kept side by side (`CNN_regular_A`, `CNN_A1_A`, `CNN_splice_A`).

- **`regular`** (the paper's): each pulse and itself, each copy delayed by its own random whole number of samples. Both copies carry the same noise, so it cancels in the difference of the two outputs: the loss cannot see the noise a network amplifies. Trained long, the CTR can reach its best and then turn back up while the loss keeps falling, so the validation loss does not show where to stop.
- **`A1`**: regular pairs whose two members each also get their own rise time above a random pivot on the foot of the edge (below it the pulse is untouched, so the label stays exact there), and their own segment of real baseline noise, cut from the detector's records; new pairs every epoch. A member's rise is stretched by the rise-time ratio of another training pulse drawn at random: its rise time from the lowest pivot to where the undelayed crop ends (about 30 % of the maximum), over the median one. Reading the foot then costs noise jitter and reading higher costs rise-time error, as in a real coincidence, and amplifying noise costs loss. Every setting is measured on the detector's own training pulses and stored in the checkpoint (`a1` block): the pivot range (3 baseline standard deviations to 5 % of the maximum, or to the noise point if that is higher, as for the delays), the rise times (median and spread; the ratios are drawn from the training pulses themselves, with no other parameter) and the noise. It needs more baseline before the pulses than the crop is long. On the data tried so far its validation loss follows the CTR, so `patience` is a stopping rule for it.
- **`splice`**: regular pairs whose two members keep the pulse's own samples up to a junction level, drawn at random for each member (in A1's pivot range), and above it take the upper edge of another pulse of the same detector, shifted to cross the junction at the same time and chosen among the pulses with the closest slope there (no kink); the two members get different donors and their own segment of real baseline noise; new pairs every epoch. The label stays exact below the junction, and the upper edge carries nothing about it, so how far up the edge the crop reaches matters little. Settings in the checkpoint (`splice` block): the junction range and the share of pulses the donors are drawn from. Same baseline need as A1.

## Repository layout

| Path | Contents |
|---|---|
| [src/mltiming/](src/mltiming/) | the package: `preprocessing` (normalisation, crop, regular pairs), `pairs` (the pair generators), `a1` (A1 pairs), `models` (the networks and model types), `training`, `inference`, `analysis` (Gaussian fits, CTR), `traditional` (LED, CFD), `data` (loading, detectors), `config` (the experiment file), `default.yaml` (every setting at its default), `prepare` (raw waveforms to singles and coincidences), `experiment` (`train` and `infer` on an experiment file), `reference` (LED / CFD), `cli`, `synthetic` (example data) |
| [notebooks/](notebooks/) | `quickstart`: training, timing and the LED / CFD comparison on synthetic data |
| [tests/](tests/) | `pytest`, on synthetic pulses |
| [docs/](docs/) | [mltiming_guide.pdf](docs/mltiming_guide.pdf), the usage guide (built by `make_guide.py`); figures |

The code exactly as published with the paper, including the notebooks that prepared the lab's full dataset (not distributed) and computed its LED / CFD reference, and the earlier approaches it compared (mean-pulse alignment, fixed-window and threshold methods), are in the git tag [`paper-2026`](https://github.com/wjosefw/MLTiming/tree/paper-2026).

## Tests

```bash
pytest
```

## Citation

If you use MLTiming, please cite the paper (GitHub's "Cite this repository" button gives it from [CITATION.cff](CITATION.cff)):

```bibtex
@article{mltiming2026,
  title   = {MLTiming: Pairwise-Constrained Learning for Improving Timing Resolution in TOF-PET},
  author  = {Avellaneda, Jos{\'e} A. and S{\'a}nchez-Tembleque, Victor and Caballero Rodr{\'i}guez, Miriam and
             Fraile, Luis M. and Ud{\'i}as, Jos{\'e} M. and Herraiz, Joaqu{\'i}n L.},
  journal = {IEEE Transactions on Radiation and Plasma Medical Sciences},
  year    = {2026},
  doi     = {10.1109/TRPMS.2026.3673922}
}
```

## License

[MIT](LICENSE)
