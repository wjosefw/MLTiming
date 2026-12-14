"""Pairwise training on singles: a model is trained so that the difference of its outputs on the two
members of a pair matches their known time difference. A virtual pair is two delayed copies of one
pulse; a real pair is the pulse and its second recording (e.g. through a cable), each delayed further."""
import json
import os
import random
import time

import numpy as np
import torch

from . import __version__
from .config import Config, components, require_time_step
from .data import check_pulses
from .models import build_model, count_parameters
from .preprocessing import apply_normalization, model_features, moments, normalize, threshold_crossing, window_from_singles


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


def pair_loss(outputs_0, outputs_1, labels):
    """Mean squared error of the predicted time difference of the two pair members against the label."""
    return torch.mean((outputs_0 - outputs_1 - labels) ** 2)


def make_loader(inputs, labels, batch_size = 32, shuffle = True):
    """DataLoader of (inputs, labels[:, None]) as float32 tensors."""
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(np.asarray(inputs)).float(),
                                             torch.from_numpy(np.expand_dims(labels, axis = -1)).float())
    return torch.utils.data.DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)


def plot_loss(train_loss, val_loss, path):
    """Save the log10 training and validation loss curves to path."""
    from matplotlib.figure import Figure
    epochs = np.arange(1, len(train_loss) + 1)
    fig = Figure(figsize = (10, 6))
    ax = fig.subplots()
    ax.plot(epochs, np.log10(train_loss), label = 'Training loss', color = 'blue')
    ax.plot(epochs, np.log10(val_loss), label = 'Validation loss', color = 'orange')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('log10(loss)')
    ax.legend()
    ax.grid(True)
    fig.savefig(path)


def train_loop(model, optimizer, train_loader, val_loader, epochs, device = None,
               loss_plot = None, log_every = 10, redraw = None, on_epoch = None):
    """
    Pairwise training of any model of models.build_model. Each batch holds pairs (B, F, 2) and
    labels (B, 1): the model times each member, the loss compares the difference with the label.

    loss_plot: optional path the loss curves are saved to every log_every epochs. redraw: optional function returning a new training
    loader, called before every epoch after the first (pairs drawn again every epoch). on_epoch: optional function
    called with the epoch number (from 1) at the end of every epoch, the model in eval mode.

    Returns a dict of numpy arrays: train_loss (epochs,), val_loss (epochs,), val_predictions
    (epochs, N_val, 2).
    """
    device = device or default_device()
    model.to(device)
    start = time.time()

    train_loss = np.zeros(epochs)
    val_loss = np.zeros(epochs)
    val_predictions = torch.zeros((epochs, len(val_loader.dataset), 2), device = device)

    for epoch in range(epochs):
        if redraw is not None and epoch > 0:
            train_loader = redraw()
        model.train()
        running = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none = True)
            loss = pair_loss(model(inputs[..., 0]), model(inputs[..., 1]), labels)
            loss.backward()
            optimizer.step()
            running += loss.item()
        train_loss[epoch] = running / max(1, len(train_loader))

        model.eval()
        with torch.no_grad():
            running, start_idx = 0.0, 0
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                v0, v1 = model(inputs[..., 0]), model(inputs[..., 1])
                running += pair_loss(v0, v1, labels).item()
                val_predictions[epoch, start_idx:start_idx + len(v0), 0] = v0.squeeze(-1)
                val_predictions[epoch, start_idx:start_idx + len(v0), 1] = v1.squeeze(-1)
                start_idx += len(v0)
            val_loss[epoch] = running / max(1, len(val_loader))
        if on_epoch is not None:
            on_epoch(epoch + 1)

        if epoch % log_every == 0 or epoch == epochs - 1:
            print(f'Epoch {epoch + 1}/{epochs}: loss train {train_loss[epoch]:.6f}, val {val_loss[epoch]:.6f}', flush = True)
            if loss_plot is not None:
                plot_loss(train_loss[:epoch + 1], val_loss[:epoch + 1], loss_plot)

    print(f'Training time {time.time() - start:.1f} s')
    history = dict(train_loss = train_loss, val_loss = val_loss, val_predictions = val_predictions.cpu().numpy())
    return history


def save_checkpoint(model, metadata, path):
    """Save the weights to '<path>.pt' and the metadata (what build_model and inference need) to '<path>.json'."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok = True)
    torch.save(model.state_dict(), f'{path}.pt')
    with open(f'{path}.json', 'w') as f:
        json.dump(metadata, f, indent = 2)


def build_metadata(cfg, before, after, max_delay, window = None, params = None, detectors = None):
    """The checkpoint metadata of a model trained with config cfg: what build_model and inference need (model type
    and its settings, crop, time step, feature normalisation, plugins) and how it was trained (the pair generator and
    its settings). What the pair generator measures (Pairs.fit) is added to it by train_model."""
    model, pairs = components(cfg)
    return {
        'mltiming_version': __version__,
        'model_type': cfg.model_type,
        **cfg.own_settings(model),
        'time_step_ns': cfg.time_step,
        'crossing_threshold': cfg.threshold,
        'before_samples': before,
        'after_samples': after,
        'max_delay_ns': max_delay,
        'pairs': cfg.pairs,
        **cfg.own_settings(pairs),
        'window': 'measured' if window is not None else 'config',
        'baseline_noise': window['noise_sd'] if window is not None else None,
        'normalization_params_min': params[0].tolist() if params is not None else None,
        'normalization_params_max': params[1].tolist() if params is not None else None,
        'plugins': cfg.plugins,
        'detectors': detectors,
        'shared': detectors is not None and len(detectors) > 1,
        'seed': cfg.seed,
        'epochs': cfg.epochs,
    }


def train_model(train_pulses, val_pulses, config = None, name = 'model', output_dir = 'models', figures_dir = None,
                detectors = None, device = None, log_every = 10, test_pulses = None):
    """
    Train one MLTiming model on singles and save it.

    train_pulses, val_pulses: max-normalised pulses of one detector, or of several detectors concatenated (a
    model shared by them): (N, M), or [timed, copy] records (N, M, 2), row i the same event. They are first made
    [timed, copy] records (pairs.Pairs.records): virtual pairs (config.pairs = 'virtual') pair each pulse with
    itself (a recorded copy is ignored); real pairs ('real') with its recorded copy, so they need (N, M, 2). config: a Config (time_step required; load_config checks it). detectors: labels of the
    detectors the pulses come from, stored in the metadata. log_every: epochs between progress lines.
    test_pulses: with config.ctr_every, {label: max-normalised pulses (N, M)} of this detector timed every ctr_every
    epochs and at the last (training is unchanged by it); saved to output_dir/name_test_times.npz (`epochs`, and one
    (epochs, N) array per label), the CTR curve's input (experiment.ctr_curves).
    Pulses that never cross the threshold are left out (with a message); fewer than half crossing is an error.
    The crop and the delays come from the config, or, where it leaves them unset (the default), from
    preprocessing.window_from_singles on the timed channel of train_pulses (for a shared model: on all its
    detectors' pulses). The pair generator then measures what it needs on train_pulses (Pairs.fit; real pairs: the
    copy delay, checked against copy_delay_ns).

    Steps: check_training_pulses, crop_window, the pair generator (fit, draw), pair_features, build_metadata,
    train_loop, save_trained. Saves output_dir/name.pt and name.json, and figures_dir (default
    output_dir/figures)/name_{loss,val_delays,val_error}.png.
    Returns (model, metadata, history), history as train_loop's.
    """
    cfg = config or Config()
    require_time_step(cfg)
    spec, pair_cls = components(cfg)
    for c in (spec, pair_cls):
        c.check(cfg)
    figures_dir = os.path.join(output_dir, 'figures') if figures_dir is None else figures_dir
    if cfg.ctr_every is not None and not test_pulses:
        raise ValueError('ctr_every needs test pulses to time (train_model test_pulses)')
    train_pulses, val_pulses = check_training_pulses(train_pulses, val_pulses, cfg, name)
    set_seed(cfg.seed)
    before, after, max_delay, window = crop_window(train_pulses[:, :, 0], cfg, name)

    # Pairs (pairs.py): measured on the training pulses, then drawn for training and validation
    generator = pair_cls(cfg, before, after, max_delay, name)
    extra = generator.fit(train_pulses)
    train, y_train = generator.draw(train_pulses, 'train')
    val, y_val = generator.draw(val_pulses, 'val')
    source = 'from the config' if window is None else (f"measured: baseline noise {100 * window['noise_sd']:.2f} % of "
                                                         f"the maximum, crop ends at {100 * window['end_level']:.0f} % of the edge")
    print(f'{name}: {len(train_pulses)} training and {len(val_pulses)} validation pulses ({cfg.pairs} pairs). Window '
          f'{before} + {after} samples, delays up to {max_delay:g} ns ({source})', flush = True)

    train, val, params = pair_features(train, val, cfg)
    metadata = build_metadata(cfg, before, after, max_delay, window, params, detectors)
    metadata.update(extra)
    # plugin files relative to the checkpoint: they move together (inference.load_checkpoint)
    metadata['plugins'] = [os.path.relpath(p, os.path.abspath(output_dir)) if p.endswith('.py') else p for p in cfg.plugins]

    train_loader = make_loader(train, y_train, batch_size = cfg.batch_size, shuffle = True)
    val_loader = make_loader(val, y_val, batch_size = len(val), shuffle = False)
    model = build_model(metadata)
    print(f'{cfg.model_type}: {count_parameters(model)} parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr = cfg.learning_rate)

    def redraw():
        pairs, labels = generator.draw(train_pulses, 'train')
        return make_loader(model_features(pairs, metadata), labels, batch_size = cfg.batch_size, shuffle = True)
    os.makedirs(figures_dir, exist_ok = True)
    device = device or default_device()
    scored, on_epoch = test_timer(model, metadata, test_pulses if cfg.ctr_every else None, cfg.ctr_every, cfg.epochs,
                                  device)
    history = train_loop(model, optimizer, train_loader, val_loader, cfg.epochs, device = device,
                         loss_plot = os.path.join(figures_dir, f'{name}_loss.png'), log_every = log_every,
                         redraw = redraw if generator.redraw else None, on_epoch = on_epoch)
    save_trained(model, metadata, history, y_val, name, output_dir, figures_dir)
    times_path = os.path.join(output_dir, f'{name}_test_times.npz')
    if scored is None:
        if os.path.exists(times_path):            # from an earlier training of this model: not these weights
            os.remove(times_path)
    else:
        history['test_epochs'] = np.array(scored['epochs'])
        history['test_times'] = {k: np.array(v, np.float32) for k, v in scored['times'].items()}
        np.savez(times_path, epochs = history['test_epochs'], **history['test_times'])
        print('Saved', times_path)
    return model, metadata, history


def test_timer(model, metadata, test_pulses, every, epochs, device):
    """(scored, on_epoch) for train_loop: on_epoch times test_pulses ({label: (N, M)}) every `every` epochs and at the
    last, into scored = {'epochs': [...], 'times': {label: [(N,), ...]}}. (None, None) without test pulses. The crops
    are made once; timing them uses no random numbers, so training is the same with or without it."""
    if not test_pulses:
        return None, None
    from .inference import model_inputs, model_times
    inputs = {}
    for k, x in test_pulses.items():
        check_pulses(x, f'test pulses {k}')
        inputs[k] = model_inputs(x, metadata)
    scored = {'epochs': [], 'times': {k: [] for k in inputs}}

    def on_epoch(epoch):
        if epoch % every and epoch != epochs:
            return
        scored['epochs'].append(epoch)
        for k, x in inputs.items():
            scored['times'][k].append(model_times(model, metadata, x, device))
    return scored, on_epoch


# ----------------------------------------------------------------------------------------------------------------------
# The steps of train_model
# ----------------------------------------------------------------------------------------------------------------------
def check_training_pulses(train_pulses, val_pulses, cfg, name = 'model'):
    """The training and validation pulses as [timed, copy] records (N, M, 2) for the config's pair generator
    (pairs.Pairs.records), positive and max-normalised (data.check_pulses), and without the pulses whose timed record
    never crosses the threshold (ValueError if fewer than MIN_CROSSING of them cross). Returns (train_pulses,
    val_pulses)."""
    pair_cls = components(cfg)[1]
    out = []
    for split, x in (('training', train_pulses), ('validation', val_pulses)):
        x = pair_cls.records(x, f'{name} ({split})')
        check_pulses(x if pair_cls.recorded_copy else x[:, :, 0], f'{name} ({split})')
        out.append(_crossing(x, cfg.threshold, f'{name} ({split})'))
    return tuple(out)


def crop_window(timed, cfg, name = 'model'):
    """The crop (before, after: samples around the edge sample) and the max pair delay (ns): from the config, or,
    where it leaves them unset, measured on the timed training pulses (preprocessing.window_from_singles); baseline
    samples are added before the crossing if the model type needs a longer crop (min_points). Returns
    (before, after, max_delay, window), window the measurement (None if the config sets all three)."""
    spec = components(cfg)[0]
    window = None
    if None in (cfg.before_ns, cfg.after_ns, cfg.max_delay_ns):
        window = window_from_singles(timed, cfg.time_step, cfg.threshold, baseline_samples = cfg.baseline_samples)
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
    if components(cfg)[0].features == 'crop':
        return train, val, None
    order, method = cfg.setting('moments_order'), cfg.setting('normalization_method')
    train, params = normalize(moments(train, order = order), method = method)
    return train, apply_normalization(moments(val, order = order), params, method = method), params


def save_trained(model, metadata, history, y_val, name, output_dir, figures_dir):
    """Save the checkpoint (output_dir/name.pt and .json), print the last epoch's validation MAE and save the
    validation figures (figures_dir/name_val_{delays,error}.png)."""
    save_checkpoint(model, metadata, os.path.join(output_dir, name))
    print('Saved', os.path.join(output_dir, f'{name}.pt'))
    pred = history['val_predictions'][-1]
    error = (pred[:, 0] - pred[:, 1]) - y_val
    print(f'{name}: validation MAE {np.mean(np.abs(error)):.4f} ns')
    _validation_figures(pred[:, 0] - pred[:, 1], y_val, os.path.join(figures_dir, name))


MIN_CROSSING = 0.5   # train_model stops if fewer than this share of the pulses cross the threshold


def _crossing(pulses, threshold, name):
    """The [timed, copy] records whose timed record crosses `threshold` on a rising edge; the others (no pulse,
    pile-up, a clipped record) are left out with a message. ValueError if fewer than MIN_CROSSING of them cross."""
    ok = np.isfinite(threshold_crossing(pulses[:, :, 0], threshold))
    if ok.mean() < MIN_CROSSING:
        raise ValueError(f'{name}: only {ok.sum()} of {len(ok)} pulses cross the threshold {threshold} on a rising '
                         'edge. Are they positive, baseline-subtracted and normalised to their maximum?')
    if not ok.all():
        print(f'{name}: {(~ok).sum()} of {len(ok)} pulses never cross the threshold {threshold} on a rising edge; '
              'left out', flush = True)
        return pulses[ok]
    return pulses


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
