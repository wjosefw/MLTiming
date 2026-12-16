"""Pairwise training on singles: a model is trained so that the difference of its outputs on the two
members of a pair matches their known time difference. A pair is two delayed copies of one pulse (a virtual pair,
mltiming.pairs).

Training runs for config.epochs, or, with config.patience, stops earlier once the validation loss has not reached a new
minimum for that many epochs; the checkpoint then holds the weights of the epoch with the lowest validation loss.

A run can be continued: train_model saves, besides the checkpoint, the state of the run (optimizer, random
generators, losses; <name>_state.pt), and a later call with more epochs (or more patience) and otherwise the same
settings and pulses continues from it, giving the model one uninterrupted run would."""
import dataclasses
import hashlib
import json
import os
import random
import time

import numpy as np
import torch

from . import __version__
from .config import Config, check_components, require_time_step
from .data import check_pulses
from .models import build_model, count_parameters, model_type
from .pairs import pair_type
from .preprocessing import apply_normalization, check_baselines, crop_pulses, model_features, moments, normalize, threshold_crossing, window_from_singles


def set_seed(seed):
    """Seed Python's, numpy's and torch's random generators (and make cuDNN deterministic)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def pair_outputs(model, inputs):
    """The model's outputs on both members of pairs (B, F, 2): one forward pass over the 2B members. Returns (B, 1),
    (B, 1)."""
    out = model(torch.cat([inputs[..., 0], inputs[..., 1]]))
    return out[:len(inputs)], out[len(inputs):]


def pair_loss(outputs_0, outputs_1, labels):
    """Mean squared error of the predicted time difference of the two pair members against the label."""
    return torch.mean((outputs_0 - outputs_1 - labels) ** 2)


class Batches:
    """Pairs (N, F, 2) and their labels as float32 tensors on `device`, iterated in batches of (inputs, labels (B, 1));
    shuffled every pass (torch's CPU random generator) if `shuffle`."""

    def __init__(self, inputs, labels, batch_size, shuffle, device):
        self.inputs = torch.as_tensor(np.asarray(inputs), dtype = torch.float32, device = device)
        self.labels = torch.as_tensor(np.asarray(labels), dtype = torch.float32, device = device)[:, None]
        self.n, self.batch_size, self.shuffle = len(self.inputs), batch_size, shuffle

    def __len__(self):
        return -(-self.n // self.batch_size)

    def __iter__(self):
        order = (torch.randperm(self.n) if self.shuffle else torch.arange(self.n)).to(self.inputs.device)
        for i in range(0, self.n, self.batch_size):
            j = order[i:i + self.batch_size]
            yield self.inputs[j], self.labels[j]


def plot_loss(train_loss, val_loss, path, kept = None):
    """Save the log10 training and validation loss curves to path; `kept`: the epoch whose weights are kept (with
    patience, the lowest validation loss so far), marked."""
    from matplotlib.figure import Figure
    epochs = np.arange(1, len(train_loss) + 1)
    fig = Figure(figsize = (10, 6))
    ax = fig.subplots()
    ax.plot(epochs, np.log10(train_loss), label = 'Training loss', color = 'blue')
    ax.plot(epochs, np.log10(val_loss), label = 'Validation loss', color = 'orange')
    if kept:
        ax.axvline(kept, color = 'green', ls = '--', lw = 1, label = f'Kept: epoch {kept} (lowest validation loss)')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('log10(loss)')
    ax.legend()
    ax.grid(True)
    fig.savefig(path)


def train_loop(model, optimizer, train_batches, val_batches, epochs, device = None, loss_plot = None, log_every = 10,
               redraw = None, on_epoch = None, patience = None, start = 0, history = None):
    """
    Pairwise training of any model of models.build_model. train_batches, val_batches: Batches (on the device) of
    pairs (B, F, 2) and labels (B, 1): the model times each member, the loss compares the difference with the label.

    loss_plot: optional path the loss curves are saved to every log_every epochs. redraw: optional function returning
    new training Batches, called before every epoch after the first (pairs drawn again every epoch). on_epoch:
    optional function called with the epoch number (from 1) and whether it is the last, at the end of every epoch,
    the model in eval mode. patience: stop once the validation loss has not reached a new minimum for this many epochs
    (None: run every epoch). start, history: to continue a run, the epochs done and the history it returned (model,
    optimizer and random states restored by the caller).

    Returns a dict: train_loss, val_loss (numpy, one per epoch run), val_predictions (N_val, 2) of the last epoch,
    best_epoch (from 1: the lowest validation loss), best_state (its weights, on the CPU) and best_val_predictions,
    stopped (True if patience ended it).
    """
    device = device or default_device()
    model.to(device)
    t0 = time.time()

    train_loss = np.zeros(epochs)
    val_loss = np.zeros(epochs)
    best = {'epoch': 0, 'state': None, 'predictions': None}
    if start:
        train_loss[:start], val_loss[:start] = history['train_loss'][:start], history['val_loss'][:start]
        best = {'epoch': history['best_epoch'], 'state': history['best_state'],
                'predictions': history['best_val_predictions']}
    val_predictions = torch.zeros((val_batches.n, 2), device = device)
    stopped, epoch = False, start - 1

    for epoch in range(start, epochs):
        if redraw is not None and epoch > 0:
            train_batches = redraw()
        model.train()
        running = torch.zeros((), device = device)
        for inputs, labels in train_batches:
            optimizer.zero_grad(set_to_none = True)
            loss = pair_loss(*pair_outputs(model, inputs), labels)
            loss.backward()
            optimizer.step()
            running += loss.detach()
        train_loss[epoch] = running.item() / max(1, len(train_batches))

        model.eval()
        with torch.no_grad():
            running, start_idx = torch.zeros((), device = device), 0
            for inputs, labels in val_batches:
                v0, v1 = pair_outputs(model, inputs)
                running += pair_loss(v0, v1, labels)
                val_predictions[start_idx:start_idx + len(v0), 0] = v0.squeeze(-1)
                val_predictions[start_idx:start_idx + len(v0), 1] = v1.squeeze(-1)
                start_idx += len(v0)
            val_loss[epoch] = running.item() / max(1, len(val_batches))
        if best['epoch'] == 0 or val_loss[epoch] < val_loss[best['epoch'] - 1]:
            best = {'epoch': epoch + 1, 'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    'predictions': val_predictions.cpu().numpy()}
        stopped = patience is not None and epoch + 1 - best['epoch'] >= patience and epoch + 1 < epochs
        if on_epoch is not None:
            on_epoch(epoch + 1, stopped or epoch + 1 == epochs)

        if epoch % log_every == 0 or epoch == epochs - 1 or stopped:
            print(f'Epoch {epoch + 1}/{epochs}: loss train {train_loss[epoch]:.6f}, val {val_loss[epoch]:.6f}', flush = True)
            if loss_plot is not None:
                plot_loss(train_loss[:epoch + 1], val_loss[:epoch + 1], loss_plot,
                          kept = best['epoch'] if patience is not None else None)
        if stopped:
            print(f"Stopped at epoch {epoch + 1}: no lower validation loss in {patience} epochs (lowest at epoch "
                  f"{best['epoch']})", flush = True)
            break

    print(f'Training time {time.time() - t0:.1f} s')
    n = epoch + 1
    return dict(train_loss = train_loss[:n], val_loss = val_loss[:n], val_predictions = val_predictions.cpu().numpy(),
                best_epoch = best['epoch'], best_state = best['state'], best_val_predictions = best['predictions'],
                stopped = stopped)


def save_checkpoint(model, metadata, path):
    """Save the weights to '<path>.pt' and the metadata (what build_model and inference need) to '<path>.json'."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok = True)
    torch.save(model.state_dict(), f'{path}.pt')
    with open(f'{path}.json', 'w') as f:
        json.dump(metadata, f, indent = 2)


def build_metadata(cfg, before, after, max_delay, window = None, params = None, detectors = None):
    """The checkpoint metadata of a model trained with config cfg: what build_model and inference need (model type
    and its settings, crop, time step, feature normalisation) and how it was trained (the pair generator). What the
    pair generator measures (Pairs.fit) is added to it by train_model."""
    return {
        'mltiming_version': __version__,
        'model_type': cfg.model_type,
        'num_neurons': cfg.num_neurons,
        'moments_order': cfg.moments_order,
        'normalization_method': cfg.normalization_method,
        'kan_architecture': cfg.kan_architecture,
        'time_step_ns': cfg.time_step,
        'crossing_threshold': cfg.threshold,
        'before_samples': before,
        'after_samples': after,
        'max_delay_ns': max_delay,
        'pairs': cfg.pairs,
        'window': 'measured' if window is not None else 'config',
        'baseline_noise': window['noise_sd'] if window is not None else None,
        'normalization_params_min': params[0].tolist() if params is not None else None,
        'normalization_params_max': params[1].tolist() if params is not None else None,
        'detectors': detectors,
        'shared': detectors is not None and len(detectors) > 1,
        'seed': cfg.seed,
        'epochs': cfg.epochs,
        'patience': cfg.patience,
    }


def train_model(train_pulses, val_pulses, config = None, name = 'model', output_dir = 'models', figures_dir = None,
                detectors = None, device = None, log_every = 10, ctr_pulses = None):
    """
    Train one MLTiming model on singles and save it.

    train_pulses, val_pulses: max-normalised pulses (N, M) of one detector, or of several detectors concatenated (a
    model shared by them). config: a Config (time_step required; load_config checks it); config.pairs the pair
    generator (pairs.py). detectors: labels of the detectors the pulses come from, stored in the metadata.
    log_every: epochs between progress lines; the loss figure is redrawn as often.
    ctr_pulses: with config.ctr_every, {label: max-normalised pulses (N, M)} of this detector timed every ctr_every
    epochs and at the last (training is unchanged by it); saved to output_dir/name_ctr_times.npz (`epochs`, and one
    (epochs, N) array per label), the CTR curve's input (experiment.ctr_curves).
    Pulses that never cross the threshold are left out (with a message); fewer than half crossing is an error.
    The crop and the delays come from the config, or, where it leaves them unset (the default), from
    preprocessing.window_from_singles on train_pulses (for a shared model: on all its detectors' pulses). The pair
    generator then measures what it needs on train_pulses (Pairs.fit).

    Stopping: after config.epochs, or, with config.patience, once the validation loss has not reached a new minimum
    for that many epochs. With patience the checkpoint holds the weights of the epoch with the lowest validation
    loss (metadata 'saved_epoch'; 'epochs' is the epochs run), without it those of the last epoch.

    Continuing a run: the state of every run is saved to output_dir/name_state.pt (saved_run). If one is there that
    ended before this config would (fewer epochs, or less patience than it had used), with the same settings
    otherwise, the same detectors and the same pulses, training continues from it (the same model as one run, exactly
    on the CPU); with other settings or pulses that is refused (delete the state to train from scratch). A run this
    config would have ended too starts again.

    Steps: check_training_pulses, crop_window, the pair generator (fit, draw), pair_features, build_metadata,
    saved_run, train_loop, save_trained, save_run. Saves output_dir/name.pt, name.json and name_state.pt, and
    figures_dir (default output_dir/figures)/name_{crop,loss,val_delays,val_error}.png (and what the pair generator
    draws, Pairs.figure: name_a1.png for A1, name_splice.png for splice).
    Returns (model, metadata, history), history as train_loop's.
    """
    cfg = config or Config()
    require_time_step(cfg)
    check_components(cfg)
    pair_cls = pair_type(cfg.pairs)
    figures_dir = os.path.join(output_dir, 'figures') if figures_dir is None else figures_dir
    if cfg.ctr_every is not None and not ctr_pulses:
        raise ValueError('ctr_every needs CTR pulses to time (train_model ctr_pulses)')
    train_pulses, val_pulses = check_training_pulses(train_pulses, val_pulses, cfg, name)
    set_seed(cfg.seed)
    before, after, max_delay, window = crop_window(train_pulses, cfg, name)

    # Pairs (pairs.py): measured on the training pulses, then drawn for training and validation
    device = device or default_device()
    generator = pair_cls(cfg, before, after, max_delay, name, device, window)
    extra = generator.fit(train_pulses)
    train, y_train = generator.draw(train_pulses, 'train')
    val, y_val = generator.draw(val_pulses, 'val')
    os.makedirs(figures_dir, exist_ok = True)              # figures from what is drawn already: no random numbers
    plot_crop(train_pulses, cfg.threshold, before, after, max_delay, cfg.time_step, name,
              os.path.join(figures_dir, f'{name}_crop.png'))
    generator.figure(train_pulses, train, y_train, os.path.join(figures_dir, name))
    source = 'from the config' if window is None else (f"measured: baseline noise {100 * window['noise_sd']:.2f} % of "
                                                         f"the maximum, the undelayed crop ends at {100 * window['end_level']:.0f} % of the maximum")
    print(f'{name}: {len(train_pulses)} training and {len(val_pulses)} validation pulses ({cfg.pairs} pairs). Crop '
          f'{before} + {after} samples (before the edge sample + from it on), delays up to {max_delay:g} ns ({source})', flush = True)

    train, val, params = pair_features(train, val, cfg)
    metadata = build_metadata(cfg, before, after, max_delay, window, params, detectors)
    metadata.update(extra)

    train_batches = Batches(train, y_train, cfg.batch_size, True, device)
    val_batches = Batches(val, y_val, len(val), False, device)
    model = build_model(metadata).to(device)
    print(f'{cfg.model_type}: {count_parameters(model)} parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr = cfg.learning_rate, fused = True)

    def redraw():
        pairs, labels = generator.draw(train_pulses, 'train')
        return Batches(model_features(pairs, metadata), labels, cfg.batch_size, True, device)
    state_path = os.path.join(output_dir, f'{name}_state.pt')
    times_path = os.path.join(output_dir, f'{name}_ctr_times.npz')
    run = run_identity(cfg, detectors, train_pulses, val_pulses)
    saved = saved_run(state_path, run, cfg.epochs, cfg.patience, name)
    scored, on_epoch = ctr_timer(model, metadata, ctr_pulses if cfg.ctr_every else None, cfg.ctr_every, cfg.epochs,
                                  device, scored = saved_ctr_times(times_path, saved) if saved else None)
    if saved:                                   # last, after everything above has drawn its random numbers
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        set_random_state(saved['random'])
    history = train_loop(model, optimizer, train_batches, val_batches, cfg.epochs, device = device,
                         loss_plot = os.path.join(figures_dir, f'{name}_loss.png'), log_every = log_every,
                         redraw = redraw if generator.redraw else None, on_epoch = on_epoch, patience = cfg.patience,
                         start = saved['epoch'] if saved else 0, history = saved['history'] if saved else None)
    rng = random_state()                        # at the end of the last epoch: where a continued run starts
    last = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    metadata['epochs'] = len(history['train_loss'])
    metadata['saved_epoch'] = metadata['epochs']
    if cfg.patience is not None:                # the epoch with the lowest validation loss
        model.load_state_dict(history['best_state'])
        history['val_predictions'] = history['best_val_predictions']
        metadata['saved_epoch'] = history['best_epoch']
    save_trained(model, metadata, history, y_val, name, output_dir, figures_dir)
    if scored is None:
        if os.path.exists(times_path):            # from an earlier training of this model: not these weights
            os.remove(times_path)
    else:
        history['ctr_epochs'] = np.array(scored['epochs'])
        history['ctr_times'] = {k: np.array(v, np.float32) for k, v in scored['times'].items()}
        np.savez(times_path, epochs = history['ctr_epochs'], **history['ctr_times'])
        print('Saved', times_path)
    save_run(state_path, last, optimizer, rng, run, history, scored['epochs'] if scored else [])
    return model, metadata, history


def ctr_timer(model, metadata, ctr_pulses, every, epochs, device, scored = None):
    """(scored, on_epoch) for train_loop: on_epoch times ctr_pulses ({label: (N, M)}) every `every` epochs and at the
    last, into scored = {'epochs': [...], 'times': {label: [(N,), ...]}} (`scored`: those of the epochs before, when
    a run is continued). (None, None) without CTR pulses. The crops are made once; timing them uses no random
    numbers, so training is the same with or without it."""
    if not ctr_pulses:
        return None, None
    from .inference import model_inputs, model_times
    inputs = {}
    for k, x in ctr_pulses.items():
        check_pulses(x, f'CTR pulses {k}')
        inputs[k] = model_inputs(x, metadata)
    scored = scored or {'epochs': [], 'times': {k: [] for k in inputs}}
    if set(scored['times']) != set(inputs):
        raise ValueError(f"the CTR times saved are of {sorted(scored['times'])}, the CTR pulses of {sorted(inputs)}")

    def on_epoch(epoch, last = False):
        if epoch % every and not last:
            return
        scored['epochs'].append(epoch)
        for k, x in inputs.items():
            scored['times'][k].append(model_times(model, metadata, x, device))
    return scored, on_epoch


# ----------------------------------------------------------------------------------------------------------------------
# The steps of train_model
# ----------------------------------------------------------------------------------------------------------------------
def check_training_pulses(train_pulses, val_pulses, cfg, name = 'model'):
    """The training and validation pulses (N, M), positive, max-normalised (data.check_pulses) and baseline-subtracted
    (preprocessing.check_baselines), without the pulses that never
    cross the threshold (ValueError if fewer than MIN_CROSSING of them cross). Returns (train_pulses, val_pulses)."""
    out = []
    for split, x in (('training', train_pulses), ('validation', val_pulses)):
        check_pulses(x, f'{name} ({split})')
        x = _crossing(np.asarray(x), cfg.threshold, f'{name} ({split})')
        check_baselines(x, cfg.time_step, cfg.threshold, cfg.baseline_samples, f'{name} ({split})')
        out.append(x)
    return tuple(out)


def crop_window(pulses, cfg, name = 'model'):
    """The crop (before, after: samples around the edge sample) and the max pair delay (ns): from the config, or,
    where it leaves them unset, measured on the training pulses (preprocessing.window_from_singles); baseline
    samples are added before the crossing if the model type needs a longer crop (min_points). Returns
    (before, after, max_delay, window), window the measurement (None if the config sets all three)."""
    spec = model_type(cfg.model_type)
    window = None
    if None in (cfg.before_ns, cfg.after_ns, cfg.max_delay_ns):
        window = window_from_singles(pulses, cfg.time_step, cfg.threshold, baseline_samples = cfg.baseline_samples)
    before = window['before'] if cfg.before_ns is None else cfg.before
    after = window['after'] if cfg.after_ns is None else cfg.after
    max_delay = window['max_delay_ns'] if cfg.max_delay_ns is None else cfg.max_delay_ns
    if before + after < spec.min_points:
        print(f'{name}: the {cfg.model_type} needs at least {spec.min_points} samples; {spec.min_points - before - after} '
              'more baseline samples added before the crossing (extra baseline does not hurt timing)', flush = True)
        before = spec.min_points - after
    return before, after, max_delay, window


def pair_features(train, val, cfg):
    """What the model type reads from the training and validation pairs (N, F, 2): the pairs themselves ('crop'), or
    their moments normalised by the training pairs' statistics ('moments'). Returns (train, val, params), params the
    normalisation (None for 'crop'), stored in the metadata for inference."""
    if model_type(cfg.model_type).features == 'crop':
        return train, val, None
    order, method = cfg.moments_order, cfg.normalization_method
    train, params = normalize(moments(train, order = order), method = method)
    return train, apply_normalization(moments(val, order = order), params, method = method), params


def save_trained(model, metadata, history, y_val, name, output_dir, figures_dir):
    """Save the checkpoint (output_dir/name.pt and .json), print the last epoch's validation MAE and save the
    validation figures (figures_dir/name_val_{delays,error}.png)."""
    save_checkpoint(model, metadata, os.path.join(output_dir, name))
    print('Saved', os.path.join(output_dir, f'{name}.pt'))
    pred = history['val_predictions']
    error = (pred[:, 0] - pred[:, 1]) - y_val
    print(f'{name}: validation MAE {np.mean(np.abs(error)):.4f} ns')
    _validation_figures(pred[:, 0] - pred[:, 1], y_val, os.path.join(figures_dir, name))


# ----------------------------------------------------------------------------------------------------------------------
# Continuing a run
# ----------------------------------------------------------------------------------------------------------------------
def run_identity(cfg, detectors, train_pulses, val_pulses):
    """What a continued run must share with the saved one: every setting but epochs and patience, the detectors, and
    the training and validation pulses (a SHA-1 of them)."""
    settings = {k: v for k, v in dataclasses.asdict(cfg).items() if k not in ('epochs', 'patience')}
    digest = hashlib.sha1()
    for x in (train_pulses, val_pulses):
        x = np.ascontiguousarray(x, dtype = np.float32)
        digest.update(str(x.shape).encode())
        digest.update(x.tobytes())
    return json.loads(json.dumps({'settings': settings, 'detectors': detectors, 'pulses': digest.hexdigest()},
                                 default = str))


def saved_run(path, run, epochs, patience, name = 'model'):
    """The state at `path` (save_run) to continue, if this run would go on from where it ended: before `epochs`, and,
    with `patience`, fewer than `patience` epochs after its lowest validation loss. None if there is none, or it would
    have ended there too (training starts again). ValueError if it was a run of other settings, detectors or pulses."""
    if not os.path.isfile(path):
        return None
    state = torch.load(path, map_location = 'cpu', weights_only = False)
    if state['epoch'] >= epochs or (patience is not None and state['epoch'] - state['history']['best_epoch'] >= patience):
        return None
    differ = [k for k in sorted(set(run['settings']) | set(state['run']['settings']))
              if run['settings'].get(k) != state['run']['settings'].get(k)]
    differ += [k for k in ('detectors', 'pulses') if run[k] != state['run'][k]]
    if differ:
        what = ', '.join(f"{k} ({state['run']['settings'].get(k)!r} there, {run['settings'].get(k)!r} now)"
                         if k in run['settings'] or k in state['run']['settings'] else
                         ('the training or validation pulses' if k == 'pulses' else k) for k in differ)
        raise ValueError(f"{name}: this would continue the run saved at epoch {state['epoch']} in {path}, "
                         f'but these differ: {what}. Set them back to continue it, or delete {path} to train from '
                         'scratch.')
    print(f"{name}: continuing the saved run from epoch {state['epoch']} to {epochs}", flush = True)
    return state


def saved_ctr_times(path, state):
    """The CTR times scored up to the saved epoch (ctr_timer's `scored`), from the run's _ctr_times.npz; None if
    the run scored none."""
    if not state['ctr_epochs']:
        return None
    if not os.path.isfile(path):
        raise ValueError(f"{path}: the CTR times of the saved run are missing; delete {path.replace('_ctr_times.npz', '_state.pt')} "
                         'to train from scratch.')
    with np.load(path) as f:
        if f['epochs'].tolist() != state['ctr_epochs']:
            raise ValueError(f'{path}: not the CTR times of the saved run (epochs differ)')
        return {'epochs': f['epochs'].tolist(),
                'times': {k: list(f[k]) for k in f.files if k != 'epochs'}}


def random_state():
    """The states of Python's, numpy's and torch's (CPU and CUDA) random generators."""
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_random_state(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None and torch.cuda.is_available() and len(state['cuda']) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state['cuda'])


def save_run(path, weights, optimizer, rng, run, history, ctr_epochs):
    """The state of a run at the end of its last epoch, to `path` (written whole, then moved into place): the last
    weights, optimizer, random generators (`rng`, random_state), losses and the lowest-validation-loss epoch
    (train_loop's history), and the epochs whose CTR times were scored (they stay in the run's _ctr_times.npz)."""
    keep = ('train_loss', 'val_loss', 'best_epoch', 'best_state', 'best_val_predictions')
    state = {'epoch': len(history['train_loss']), 'run': run, 'model': weights, 'optimizer': optimizer.state_dict(),
             'random': rng, 'history': {k: history[k] for k in keep},
             'ctr_epochs': [int(e) for e in ctr_epochs], 'mltiming_version': __version__}
    torch.save(state, path + '.tmp')
    os.replace(path + '.tmp', path)


MIN_CROSSING = 0.5   # train_model stops if fewer than this share of the pulses cross the threshold


def _crossing(pulses, threshold, name):
    """The pulses that cross `threshold` on a rising edge; the others (no pulse, pile-up, a clipped record) are left
    out with a message. ValueError if fewer than MIN_CROSSING of them cross."""
    ok = np.isfinite(threshold_crossing(pulses, threshold))
    if ok.mean() < MIN_CROSSING:
        raise ValueError(f'{name}: only {ok.sum()} of {len(ok)} pulses cross the threshold {threshold} on a rising '
                         'edge. Are they positive, baseline-subtracted and normalised to their maximum?')
    if not ok.all():
        print(f'{name}: {(~ok).sum()} of {len(ok)} pulses never cross the threshold {threshold} on a rising edge; '
              'left out', flush = True)
        return pulses[ok]
    return pulses


def plot_crop(pulses, threshold, before, after, max_delay, time_step, name, path, n = 200):
    """The crop on a detector's training pulses: n of them and their median against time from the edge sample, the
    samples the network reads (the crop) and those of the most-delayed pair member (max_delay earlier on the pulse),
    and the threshold the crop is aligned on."""
    from matplotlib.figure import Figure
    x = np.asarray(pulses[:n], np.float64)
    edge = crop_pulses(x, threshold, before, after)[1]
    d = int(round(max_delay / time_step))
    k = np.arange(-(before + d + 5), after + 15)
    idx = edge[:, None] + k[None]
    ok = (idx >= 0).all(1) & (idx < x.shape[1]).all(1)
    seg, t = np.take_along_axis(x[ok], idx[ok], 1), k * time_step
    fig = Figure(figsize = (7, 4.5))
    ax = fig.subplots()
    ax.plot(t, seg.T, color = 'C0', alpha = 0.08, lw = 0.6)
    ax.plot(t, np.median(seg, 0), color = 'k', lw = 1.5, label = 'Median pulse')
    ax.axvspan(-before * time_step, (after - 1) * time_step, color = 'C1', alpha = 0.25,
               label = f'Crop: {before} + {after} samples')
    if d:
        ax.axvspan(-(before + d) * time_step, (after - 1 - d) * time_step, fill = False, hatch = '//', ec = 'C2', lw = 0,
                   label = f'Most-delayed member ({max_delay:.3g} ns)')
    ax.axhline(threshold, color = 'gray', ls = '--', lw = 1, label = f'Threshold {100 * threshold:g} %')
    ax.set(xlabel = 'Time from the edge sample (ns)', ylabel = 'Fraction of the maximum', title = f'{name}: the crop')
    ax.grid(True, alpha = 0.3)
    ax.legend(fontsize = 8)
    fig.savefig(path, dpi = 110)


def _validation_figures(predicted, target, prefix):
    from matplotlib.figure import Figure
    fig = Figure()
    ax = fig.subplots()
    ax.hist(predicted, bins = 51, alpha = 0.5, label = 'Predicted delays')
    ax.hist(target, bins = 51, alpha = 0.5, label = 'Target delays')
    ax.set_xlabel('Delay difference (ns)')
    ax.legend()
    fig.savefig(f'{prefix}_val_delays.png')
    fig = Figure()
    ax = fig.subplots()
    ax.plot(target, predicted - target, 'b.', markersize = 1.5)
    ax.set_xlabel('Target delay difference (ns)')
    ax.set_ylabel('Prediction error (ns)')
    fig.savefig(f'{prefix}_val_error.png')
