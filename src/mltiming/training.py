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
from .config import Config, check_pairs, require_time_step
from .data import check_pulses
from .models import CNN_MIN_POINTS, build_model, count_parameters
from .pairs import pair_type
from .preprocessing import (apply_normalization, model_features, moments, normalize, threshold_crossing,  # noqa: F401
                            window_from_singles)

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
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    epochs = np.arange(1, len(train_loss) + 1)
    plt.figure(figsize = (10, 6))
    plt.plot(epochs, np.log10(train_loss), label = 'Training loss', color = 'blue')
    plt.plot(epochs, np.log10(val_loss), label = 'Validation loss', color = 'orange')
    plt.xlabel('Epoch')
    plt.ylabel('log10(loss)')
    plt.legend()
    plt.grid(True)
    plt.savefig(path)
    plt.close()


def train_loop(model, optimizer, train_loader, val_loader, epochs, test_tensor = None, device = None,
               loss_plot = None, log_every = 10, redraw = None):
    """
    Pairwise training of any model of models.build_model. Each batch holds pairs (B, F, 2) and
    labels (B, 1): the model times each member, the loss compares the difference with the label.

    test_tensor: optional single pulses (N_test, F), predicted at every epoch. loss_plot: optional path
    the loss curves are saved to every log_every epochs. redraw: optional function returning a new training
    loader, called before every epoch after the first (pairs drawn again every epoch).

    Returns a dict of numpy arrays: train_loss (epochs,), val_loss (epochs,), val_predictions
    (epochs, N_val, 2) and, with test_tensor, test_predictions (epochs, N_test).
    """
    device = device or default_device()
    model.to(device)
    start = time.time()

    train_loss = np.zeros(epochs)
    val_loss = np.zeros(epochs)
    val_predictions = torch.zeros((epochs, len(val_loader.dataset), 2), device = device)
    if test_tensor is not None:
        test_tensor = test_tensor.to(device)
        test_predictions = torch.zeros((epochs, test_tensor.shape[0]), device = device)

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
            if test_tensor is not None:
                test_predictions[epoch] = model(test_tensor).squeeze(-1)
            running, start_idx = 0.0, 0
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                v0, v1 = model(inputs[..., 0]), model(inputs[..., 1])
                running += pair_loss(v0, v1, labels).item()
                val_predictions[epoch, start_idx:start_idx + len(v0), 0] = v0.squeeze(-1)
                val_predictions[epoch, start_idx:start_idx + len(v0), 1] = v1.squeeze(-1)
                start_idx += len(v0)
            val_loss[epoch] = running / max(1, len(val_loader))

        if epoch % log_every == 0 or epoch == epochs - 1:
            print(f'Epoch {epoch + 1}/{epochs}: loss train {train_loss[epoch]:.6f}, val {val_loss[epoch]:.6f}', flush = True)
            if loss_plot is not None:
                plot_loss(train_loss[:epoch + 1], val_loss[:epoch + 1], loss_plot)

    print(f'Training time {time.time() - start:.1f} s')
    history = dict(train_loss = train_loss, val_loss = val_loss, val_predictions = val_predictions.cpu().numpy())
    if test_tensor is not None:
        history['test_predictions'] = test_predictions.cpu().numpy()
    return history


def save_checkpoint(model, metadata, path):
    """Save the weights to '<path>.pt' and the metadata (what build_model and inference need) to '<path>.json'."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok = True)
    torch.save(model.state_dict(), f'{path}.pt')
    with open(f'{path}.json', 'w') as f:
        json.dump(metadata, f, indent = 2)


def build_metadata(cfg, before, after, max_delay, window = None, params = None, detectors = None):
    """The checkpoint metadata of a model trained with config cfg: what build_model and inference need (model,
    crop, time step, feature normalisation) and how it was trained. A pair generator's own entries (Pairs.fit) are
    added to it by train_model."""
    return {
        'mltiming_version': __version__,
        'model_type': cfg.model_type,
        'architecture': cfg.kan_architecture,
        'num_neurons': cfg.num_neurons,
        'moments_order': cfg.moments_order,
        'time_step_ns': cfg.time_step,
        'crossing_threshold': cfg.threshold,
        'before_samples': before,
        'after_samples': after,
        'max_delay_ns': max_delay,
        'pairs': cfg.pairs,
        'copy_delay_ns': None,
        'copy_delay_measured_ns': None,
        'window': 'measured' if window is not None else 'config',
        'baseline_noise': window['noise_sd'] if window is not None else None,
        'normalization_method': cfg.normalization_method,
        'normalization_params_min': params[0].tolist() if params is not None else None,
        'normalization_params_max': params[1].tolist() if params is not None else None,
        'detectors': detectors,
        'shared': detectors is not None and len(detectors) > 1,
        'seed': cfg.seed,
        'epochs': cfg.epochs,
    }


def train_model(train_pulses, val_pulses, config = None, name = 'model', output_dir = 'Trained_Models',
                figures_dir = 'figures', detectors = None, device = None, log_every = 10):
    """
    Train one MLTiming model on singles and save it.

    train_pulses, val_pulses: max-normalised pulses of one detector, or of several detectors concatenated (a
    model shared by them; virtual pairs only). Virtual pairs (config.pairs = 'virtual'): (N, M). Real pairs
    ('real'): (N, M, 2), the timed channel and its copy, row i the same event. Any other pair generator registered
    in pairs.py: as many records as it declares. config: a Config (time_step required). detectors: labels of the
    detectors the pulses come from, stored in the metadata. log_every: epochs between progress lines.
    Pulses that never cross the threshold are left out (with a message); fewer than half crossing is an error.
    The crop and the delays come from the config, or, where it leaves them unset (the default), from
    preprocessing.window_from_singles on the timed channel of train_pulses (for a shared model: on all its
    detectors' pulses). Real pairs: the copy delay is config.copy_delay_ns (required, one value); it is also
    measured on train_pulses at COPY_DELAY_LEVELS, stored in the metadata, and a warning is given if the two
    disagree or the measured delay depends on the level.

    Saves output_dir/name.pt and name.json, and figures_dir/name_{loss,val_delays,val_error}.png.
    Returns (model, metadata, history), history as train_loop's.
    """
    cfg = config or Config()
    require_time_step(cfg)
    if cfg.model_type == 'KAN' and cfg.kan_architecture[0] != cfg.moments_order:
        raise ValueError(f'The KAN reads {cfg.moments_order} moments (moments_order), but kan_architecture starts with '
                         f'{cfg.kan_architecture[0]} inputs: make them equal.')
    pair_cls = pair_type(check_pairs(cfg.pairs))
    two = pair_cls.records == 2
    for split, x in (('training', train_pulses), ('validation', val_pulses)):
        if two and (np.ndim(x) != 3 or np.shape(x)[2] != 2):
            raise ValueError(f'{cfg.pairs.capitalize()} pairs need two records per detector, (N, M, 2): the timed '
                             f'channel and its copy. The {split} pulses have shape {np.shape(x)}.')
        if not two and np.ndim(x) != 2:
            raise ValueError(f'{cfg.pairs.capitalize()} pairs need one record per detector, (N, M). The {split} pulses '
                             f'have shape {np.shape(x)}: pick one channel, or set pairs to real for (N, M, 2) copies.')
    check_pulses(train_pulses, f'{name} (training)')
    check_pulses(val_pulses, f'{name} (validation)')
    train_pulses = _crossing(train_pulses, two, cfg.threshold, f'{name} (training)')
    val_pulses = _crossing(val_pulses, two, cfg.threshold, f'{name} (validation)')
    timed = train_pulses[:, :, 0] if two else train_pulses
    set_seed(cfg.seed)
    # Crop and delays: measured on the (timed) training pulses unless set in the config
    window = None
    if None in (cfg.before_ns, cfg.after_ns, cfg.max_delay_ns):
        window = window_from_singles(timed, cfg.time_step, cfg.threshold)
    before = window['before'] if cfg.before_ns is None else cfg.before
    after = window['after'] if cfg.after_ns is None else cfg.after
    max_delay = window['max_delay_ns'] if cfg.max_delay_ns is None else cfg.max_delay_ns
    if cfg.model_type == 'CNN' and before + after < CNN_MIN_POINTS:
        print(f'{name}: the CNN needs at least {CNN_MIN_POINTS} samples; {CNN_MIN_POINTS - before - after} more '
              'baseline samples added before the crossing (extra baseline does not hurt timing)', flush = True)
        before = CNN_MIN_POINTS - after

    # Pairs (pairs.py): measured on the training pulses, then drawn for training and validation
    generator = pair_cls(cfg, before, after, max_delay, name)
    extra = generator.fit(train_pulses)
    train, y_train = generator.draw(train_pulses, 'train')
    val, y_val = generator.draw(val_pulses, 'val')

    source = 'from the config' if window is None else (f"measured: baseline noise {100 * window['noise_sd']:.2f} % of "
                                                         f"the maximum, crop ends at {100 * window['end_level']:.0f} % of the edge")
    print(f'{name}: {len(train_pulses)} training and {len(val_pulses)} validation pulses ({cfg.pairs} pairs). Window '
          f'{before} + {after} samples, delays up to {max_delay:g} ns ({source})', flush = True)

    params = None
    if cfg.model_type in ('MLP', 'KAN'):
        train, params = normalize(moments(train, order = cfg.moments_order), method = cfg.normalization_method)
        val = apply_normalization(moments(val, order = cfg.moments_order), params, method = cfg.normalization_method)
    metadata = build_metadata(cfg, before, after, max_delay, window, params, detectors)
    metadata.update(extra)

    train_loader = make_loader(train, y_train, batch_size = cfg.batch_size, shuffle = True)
    val_loader = make_loader(val, y_val, batch_size = len(val), shuffle = False)
    model = build_model(metadata)
    print(f'{cfg.model_type}: {count_parameters(model)} parameters')
    optimizer = torch.optim.AdamW(model.parameters(), lr = cfg.learning_rate)

    os.makedirs(figures_dir, exist_ok = True)
    redraw = None
    if generator.redraw:
        def redraw():
            pairs, labels = generator.draw(train_pulses, 'train')
            return make_loader(model_features(pairs, metadata), labels, batch_size = cfg.batch_size, shuffle = True)
    history = train_loop(model, optimizer, train_loader, val_loader, cfg.epochs, device = device,
                         loss_plot = os.path.join(figures_dir, f'{name}_loss.png'), log_every = log_every,
                         redraw = redraw)
    save_checkpoint(model, metadata, os.path.join(output_dir, name))
    print('Saved', os.path.join(output_dir, f'{name}.pt'))

    pred = history['val_predictions'][-1]
    error = (pred[:, 0] - pred[:, 1]) - y_val
    print(f'{name}: validation MAE {np.mean(np.abs(error)):.4f} ns')
    _validation_figures(pred[:, 0] - pred[:, 1], y_val, os.path.join(figures_dir, name))
    return model, metadata, history


MIN_CROSSING = 0.5   # train_model stops if fewer than this share of the pulses cross the threshold


def _crossing(pulses, two, threshold, name):
    """The pulses whose (timed) record crosses `threshold` on a rising edge; the others (no pulse, pile-up, a
    clipped record) are left out with a message. ValueError if fewer than MIN_CROSSING of them cross."""
    timed = pulses[:, :, 0] if two else pulses
    ok = np.isfinite(threshold_crossing(np.asarray(timed), threshold))
    if ok.mean() < MIN_CROSSING:
        raise ValueError(f'{name}: only {ok.sum()} of {len(ok)} pulses cross the threshold {threshold} on a rising '
                         'edge. Are they positive, baseline-subtracted and normalised to their maximum?')
    if not ok.all():
        print(f'{name}: {(~ok).sum()} of {len(ok)} pulses never cross the threshold {threshold} on a rising edge; '
              'left out', flush = True)
        return pulses[ok]
    return pulses


def _validation_figures(predicted, target, prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.figure()
    plt.hist(predicted, bins = 51, alpha = 0.5, label = 'Predicted delays')
    plt.hist(target, bins = 51, alpha = 0.5, label = 'Target delays')
    plt.xlabel('Delay difference (ns)')
    plt.legend()
    plt.savefig(f'{prefix}_val_delays.png')
    plt.close()
    plt.figure()
    plt.plot(target, predicted - target, 'b.', markersize = 1.5)
    plt.xlabel('Target delay difference (ns)')
    plt.ylabel('Prediction error (ns)')
    plt.savefig(f'{prefix}_val_error.png')
    plt.close()
