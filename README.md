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

MLTiming trains a small network to assign a timestamp to each pulse of a radiation detector, using only that detector's own pulses: no coincidences with another detector and no simulations. Each pulse is copied twice with two known random delays (a *virtual pair*), and the network is trained so that the difference of its outputs on the two copies equals the difference of the delays. If each detector is recorded twice (its signal split, for example with a cable delay), the pairs can also be *real*: the pulse and its second recording, with independent electronic noise. A trained model per detector then gives the coincidence time of flight (TOF) of any detector pair.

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

No data needed: synthetic coincidences of two detectors (0.2 ns sampling, 0.1 ns time jitter per detector, so perfect timing gives a CTR of 333 ps), with their time step recorded in the files:

```bash
python -m mltiming.synthetic example_data
mltiming train --data example_data/coinc_train.npz --val-data example_data/coinc_val.npz --epochs 40
mltiming infer --checkpoint Trained_Models/CNN_ch0 Trained_Models/CNN_ch1 --data example_data/coinc_test.npz
```

On a CPU training takes about 15 s per detector, and `infer` prints a CTR close to 333 ps (about 338 ps, as the best leading-edge threshold on the same events). Synthetic pulses all have the same shape, so the networks have little to learn beyond the leading edge; real detectors are where they gain (see the paper).

## Your own data: one dataset file

From raw digitised waveforms to the CTR table with one command and one YAML file:

```bash
mltiming run dataset.yaml
```

```yaml
data: run.npy                 # raw events (N, M, C): events x samples x channels, .npy or .npz (key 'data')
out: prepared                 # where everything goes
time_step: 0.2                # ns
detectors: {A: 0, B: 1}       # name: channel; real pairs {A: [0, 1], B: [2, 3]} (timed channel, copy); default every channel
models: [CNN]                 # one or more of CNN, MLPWAVE, MLP, KAN (default CNN); [] = LED / CFD reference only
pairs: [virtual]              # one or more of virtual, real (default virtual)
train: {epochs: 500}          # any other training setting (configs/default.yaml)
```

It runs four steps, each skipped when its output was made from the same settings (adding a model to the list trains only that one):

1. **`mltiming prepare dataset.yaml`**: polarity (measured unless given), baseline, energy (the pulse area around its maximum) and a gate on the 511 keV photopeak per detector (fitted, ±FWHM/2 by default, or given), then the splits: test coincidences (every detector in its gate) and each detector's training and validation singles (in its gate, not in the test set), max-normalised, as `.npz` files that record the time step. `energy.png` shows the spectra and gates. Other settings (polarity, baseline window, integration window, gates, split sizes) are in `mltiming/prepare.py`'s docstring.
2. **`mltiming reference dataset.yaml`**: the classical CTRs to beat on the same coincidences: an LED level and a CFD (fraction, delay), each chosen on the even-numbered coincidences and reported on the odd ones (choosing the best of many settings on the events it is reported on flatters it by a few ps).
3. **training**: one model per detector for every entry of `models` × `pairs`, on that detector's singles.
4. **timing**: `out/results.md`, the CTR of LED, CFD and every model on the held-out half of the coincidences and on all of them.

The time step and the crop threshold are given once, in the dataset file. `python -c "import mltiming.prepare as p; help(p)"` lists every dataset key.

## Data

Pulses are NumPy arrays (`.npy`, or `.npz` with the array under the key `data`):

- **one detector per file**: shape `(N, M)`, N events of M samples; or
- **several detectors recorded together**: shape `(N, M, C)`, C channels, where row *i* of every channel is the same event (for example a coincidence pair, C = 2).

For training on *real pairs* (see [Virtual or real pairs](#virtual-or-real-pairs)) each detector is recorded twice, its signal split into two channels: the timed channel and its copy. Their channels come in pairs: an `(N, M, 4)` file holds two detectors, channels (0, 1) and (2, 3) by default, and an `(N, M, 2)` file can hold one.

Each pulse must be **positive, baseline-subtracted and normalised to its maximum**: the crop is placed at a fixed fraction (10 %) of the maximum. `mltiming.preprocessing.normalize_by_max` does the normalisation (the maximum is the vertex of a parabola fitted around the highest sample), and the commands warn if the pulses do not look normalised. The sampling step is required, for training and for timing: `--time-step` (ns), `time_step` in the config, or recorded in the data (a `.npz` file with a scalar `time_step` beside `data`, e.g. `np.savez('detA_train.npz', data = pulses, time_step = 0.2)`; then no flag is needed). A model only times data sampled at the step it was trained at: `mltiming infer` refuses any other.

Training uses singles only, so the training files of different detectors need not hold the same events. Measuring a coincidence time resolution (CTR) needs test data where row *i* of both detectors is the same event: one `(N, M, 2)` file, or two `(N, M)` files with the same N.

## Usage

### Train

```bash
# One file per detector: one model each (named CNN_<file name> unless --name is given)
mltiming train --time-step 0.2 --data detA_train.npy --val-data detA_val.npy --name CNN_detA
mltiming train --time-step 0.2 --data detB_train.npy --val-data detB_val.npy --name CNN_detB

# A coincidence file (N, M, 2): one model per channel (CNN_ch0, CNN_ch1), or one channel only
mltiming train --time-step 0.2 --data coinc_train.npy --val-data coinc_val.npy
mltiming train --time-step 0.2 --data coinc_train.npy --val-data coinc_val.npy --channels 1

# One model shared by both detectors, trained on their pulses pooled (CNN_shared)
mltiming train --time-step 0.2 --data coinc_train.npy --val-data coinc_val.npy --shared
mltiming train --time-step 0.2 --data detA_train.npy detB_train.npy --val-data detA_val.npy detB_val.npy --shared

# Real pairs: an (N, M, 4) file, channels (0, 1) one detector and (2, 3) the other, timed channel then copy.
# In real.yaml: time_step, pairs: real, and copy_delay_ns: [1.0, 1.0] (the copy's delay after the timed channel, per detector)
mltiming train --data coinc4_train.npy --val-data coinc4_val.npy --config real.yaml
# time on channel 1 with channel 0 as its copy (the copy then comes first: a negative copy_delay_ns)
mltiming train --data coinc4_train.npy --val-data coinc4_val.npy --config real.yaml --channels 1 0
```

Without `--val-data`, the last 25 % of each detector's events are held out for validation (`--val-fraction`). Each model is saved to `Trained_Models/` as `<name>.pt` (weights) and `<name>.json` (the architecture and preprocessing settings inference needs); the loss curves and validation plots go to `figures/`. `mltiming train --help` lists every option.

### Time pulses and measure the CTR

```bash
# Timestamps of one detector
mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_detA --data detA_test.npy

# Coincidence: one (N, M, 2) file, or two event-aligned (N, M) files; one checkpoint per detector
mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_ch0 Trained_Models/CNN_ch1 --data coinc_test.npy
mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_detA Trained_Models/CNN_detB --data detA_test.npy detB_test.npy

# Coincidence with a shared model: one checkpoint for both
mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_shared --data coinc_test.npy
```

For a coincidence, the command prints the CTR (FWHM of a Gaussian fit to the TOF distribution, over the peak ± 2.5 FWHM) and the offset between the detectors, and writes `t0 t1 tof` per event (ns) to `predictions/timing.txt` (`--output`) with the histogram next to it. The timestamps are in ns from the first sample, up to a constant of each model: only differences between detectors are meaningful. For files with more than two channels, choose the pair with `--channels` (for an `(N, M, 4)` real-pair file, the timed channels: `--channels 0 2`). A model trained on real pairs times one channel like any other.

### Settings

Training settings live in [configs/default.yaml](configs/default.yaml): copy it, edit it and pass it with `--config my.yaml`. `--model-type`, `--epochs`, `--seed` and `--time-step` override it on the command line.

The crop and the pair delays set how much of the rising edge the network sees, and timing works best when it sees only its first part. By default they are measured on each detector's own training pulses, from its baseline noise and its rising edge:

- **Start of the crop:** a typical pulse keeps 4 samples of baseline before it leaves the noise (the point where its edge reaches 3 baseline standard deviations).
- **End of the crop:** a typical pulse, undelayed, is cut where its edge reaches about 30 % of the maximum.
- **Delays:** as long as possible while even the most-delayed copy still shows the edge up to 5 % of the maximum (the timing level); a copy showing only baseline cannot be timed. Measured on the edge in ns, so it follows the pulse at any sampling step.

The crop stays aligned on the 10 % crossing (`threshold`). Training prints the measured window. On the paper's LaBr<sub>3</sub> + PMT data at 0.2 ns it is 8 samples before and 5 after the crossing with delays up to 1 ns, the published setting; a slower, noisier detector gets a different window (6 before, 8 after, 1.6 ns on one we tested). Set `before_ns`, `after_ns` and `max_delay_ns` in the config to fix them instead.

### Python

```python
from mltiming.config import Config
from mltiming.data import load_detectors
from mltiming.training import train_model
from mltiming.inference import time_of_flight
from mltiming.analysis import coincidence_resolution

train = load_detectors('coinc_train.npy')            # [Detector('ch0', (N, M)), Detector('ch1', (N, M))]
val = load_detectors('coinc_val.npy')
for d, v in zip(train, val):
    train_model(d.pulses, v.pulses, Config(time_step = 0.2, epochs = 500), name = f'CNN_{d.label}', detectors = [d.label])

test = load_detectors('coinc_test.npy')
t0, t1, tof = time_of_flight(['Trained_Models/CNN_ch0', 'Trained_Models/CNN_ch1'], test[0].pulses, test[1].pulses,
                             time_step = 0.2)   # checked against the models' time step
offset, fit = coincidence_resolution(tof)
print(f'CTR {1000 * fit.fwhm:.1f} ps')
```

The [quickstart notebook](notebooks/quickstart.ipynb) goes through the same steps on the sample data, with plots of the crop and the virtual pairs, and compares MLTiming with leading-edge (LED) and constant-fraction (CFD) discrimination on the same test events.

## One model per detector, or one shared model

Since training uses singles only, one model can also learn from the pulses of several detectors pooled (`--shared`), and then times all of them. On the sample data (CNN, 500 epochs, seed 42, as in the [quickstart](notebooks/quickstart.ipynb); run before the 5 % delay rule, with delays up to 1.0 ns, where the rule now measures 1.03 ns):

| Models | CTR (ps) | Training time |
|---|---|---|
| One per detector (`CNN_ch0`, `CNN_ch1`) | 238.7 ± 1.0 | 10 + 12 min |
| One shared (`CNN_shared`) | 240.4 ± 1.2 | 15 min |

The two are the same within the fit errors (one seed), and the shared model takes one training run for both detectors.

## Virtual or real pairs

By default (`pairs: virtual`) each training pair is two copies of the same pulse, each delayed by a random whole number of samples: one record per detector is enough. The two copies carry the same noise, so the loss cannot see noise that the network amplifies.

With `pairs: real` in the config each pair is the pulse and a second recording of it, for example the detector signal split into two digitizer channels with a cable between them: the same pulse, its own electronic noise, and a fixed delay. Each member is then delayed by its own random whole number of samples, as for virtual pairs, and the label is exact whatever the delay. The copy delay is yours to give, `copy_delay_ns` in the config (ns, copy after timed channel, one value or one per detector), for example from the cable length. Training also measures it at 5, 10 and 20 % of the maximum, stores it in the checkpoint, and warns if the data disagree with the given value by more than 50 ps (every label would be off by the difference: channels and connectors can add their own offset to the cable's), if the measured delay changes with the level by more than 20 ps (the copy's edge has another shape), or if the measured delay is a whole number of samples (both records are then sampled at the same phase; a delay away from whole and half samples is better). The window is measured on the timed channel. A shared model (`--shared`) is not supported with real pairs yet.

Other ways of making pairs can be added without touching the package: subclass `mltiming.pairs.Pairs` (or `VirtualPairs`), give it a `name`, implement `draw` (and `fit` if it measures settings on the training pulses; `redraw = True` draws new training pairs every epoch), and register it with `mltiming.pairs.register_pairs`. The name is then accepted as `pairs` in the config and by `train_model`, and its checkpoints time pulses like any other.

Real pairs are experimental. On one 22Na LaBr<sub>3</sub> data set at 0.5 ns (one seed) they removed the loss of CTR with long training that virtual pairs showed there, but they timed higher on the rising edge than virtual pairs and gave a worse CTR on clean channels.

## Sample data

> **TODO:** the sample data (`sample_data_pos0_{train,val,test}.npy`, 370 MB) is too large for the repository and will be published on Zenodo.

The sample data is a coincidence measurement of a <sup>22</sup>Na source between two LaBr<sub>3</sub>(Ce) detectors coupled to PMTs, digitised at 5 GS/s (931 samples per pulse): `(N, 931, 2)` arrays of 15 000 training, 5 000 validation and 30 000 test events, max-normalised. The quickstart and the examples above expect it in `sample_data/`:

```bash
mltiming train --time-step 0.2 --data sample_data/sample_data_pos0_train.npy --val-data sample_data/sample_data_pos0_val.npy
mltiming infer --time-step 0.2 --checkpoint Trained_Models/CNN_ch0 Trained_Models/CNN_ch1 --data sample_data/sample_data_pos0_test.npy
```

## Repository layout

| Path | Contents |
|---|---|
| [src/mltiming/](src/mltiming/) | the package: `preprocessing` (normalisation, crop, virtual and real pairs), `pairs` (the pair generators), `models`, `training`, `inference`, `analysis` (Gaussian fits, CTR), `traditional` (LED, CFD), `data` (loading, detectors), `config` (training settings, the dataset file), `prepare` (raw waveforms to singles and coincidences), `reference` (LED / CFD), `pipeline` (`mltiming run`), `cli`, `synthetic` (example pulses) |
| [configs/](configs/) | default training settings |
| [notebooks/](notebooks/) | `quickstart`: training, timing and the LED / CFD comparison on the sample data |
| [tests/](tests/) | `pytest`, on synthetic pulses |
| [docs/](docs/) | figures |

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
