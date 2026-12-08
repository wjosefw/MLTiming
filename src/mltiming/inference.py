"""Timestamps from a trained checkpoint, and the coincidence time-of-flight of two detectors."""
import json
import os
import warnings

import numpy as np
import torch

from .config import load_plugins
from .data import same_time_step
from .models import MODELS, build_model
from .preprocessing import crop_pulses, model_features, threshold_crossing


def _checkpoint_paths(path):
    """(weights, metadata) paths of a checkpoint given as 'name', 'name.pt' or 'name.json'.
    Checkpoints saved before MLTiming 0.1 have no extension on the weights file."""
    path = str(path)
    stem = path[:-3] if path.endswith('.pt') else path[:-5] if path.endswith('.json') else path
    weights = f'{stem}.pt' if os.path.isfile(f'{stem}.pt') else stem
    return weights, f'{stem}.json'


def load_checkpoint(path, device = 'cpu'):
    """The model and metadata of a checkpoint saved by training.train_model (path: 'name', 'name.pt' or 'name.json')."""
    weights, metadata_path = _checkpoint_paths(path)
    for p in (weights, metadata_path):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Checkpoint file '{p}' not found: a checkpoint is a weights file and its "
                                    "'.json' metadata, both written by training.")
    with open(metadata_path) as f:
        metadata = json.load(f)
    if metadata['model_type'] not in MODELS and metadata.get('plugins'):
        # a model type registered by a plugin: import it as training did (.py paths are relative to the checkpoint)
        load_plugins(metadata['plugins'], os.path.dirname(os.path.abspath(metadata_path)))
    model = build_model(metadata)
    model.load_state_dict(torch.load(weights, map_location = device, weights_only = True))
    model.to(device).eval()
    return model, metadata


def check_time_step(metadata, time_step):
    """ValueError unless the data's sampling step `time_step` (ns) is the one the model was trained at: a model
    applied to data sampled at another rate reads the wrong samples and returns wrong times, with no other sign."""
    trained = metadata['time_step_ns']
    if not same_time_step(trained, time_step):
        raise ValueError(f'The data are sampled at {time_step:g} ns, the model was trained at {trained:g} ns: '
                         'a model only times data sampled at its own time step.')


def predict(checkpoint, pulses, device = 'cpu', batch_size = 65536, time_step = None):
    """
    Timestamps (ns from the first sample, up to a constant of the model) of one detector's pulses
    (N, M), max-normalised as in training. checkpoint: a path, or the (model, metadata) of
    load_checkpoint. time_step: the sampling step of the pulses (ns); if given, checked against the
    model's (ValueError if they differ). Returns (N,); NaN (with a warning) for pulses that never cross the
    model's threshold.
    """
    model, metadata = load_checkpoint(checkpoint, device) if isinstance(checkpoint, (str, os.PathLike)) else checkpoint
    if time_step is not None:
        check_time_step(metadata, time_step)
    pulses = np.asarray(pulses)
    ok = np.isfinite(threshold_crossing(pulses, metadata['crossing_threshold']))
    if not ok.all():
        warnings.warn(f"{(~ok).sum()} of {len(ok)} pulses never cross the threshold {metadata['crossing_threshold']} "
                      'on a rising edge (no pulse, pile-up, a clipped record): their timestamps are NaN.')
        times = np.full(len(pulses), np.nan)
        if ok.any():
            times[ok] = predict((model, metadata), pulses[ok], device, batch_size)
        return times
    crops, edge = crop_pulses(pulses, metadata['crossing_threshold'], metadata['before_samples'], metadata['after_samples'])
    features = np.asarray(model_features(crops, metadata), dtype = np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(features), batch_size):
            out.append(model(torch.from_numpy(features[i:i + batch_size]).to(device)).squeeze(-1).cpu().numpy())
    # Back on the record: the network's time is up to a constant of its own, so the edge sample is enough
    return np.concatenate(out).astype(np.float64) + metadata['time_step_ns'] * edge


def time_of_flight(checkpoints, pulses_0, pulses_1, device = 'cpu', time_step = None):
    """
    Coincidence time differences t0 - t1 (ns) of two detectors whose rows are the same events.
    checkpoints: one checkpoint (a model shared by both detectors) or one per detector. time_step: as predict.
    Returns (t0, t1, tof).
    """
    if len(pulses_0) != len(pulses_1):
        raise ValueError(f"The two detectors have different numbers of events ({len(pulses_0)} and {len(pulses_1)}): "
                         "coincidence needs row i of both to be the same event.")
    loaded = isinstance(checkpoints, tuple) and len(checkpoints) == 2 and isinstance(checkpoints[1], dict)
    checkpoints = [checkpoints] if loaded or isinstance(checkpoints, (str, os.PathLike)) else list(checkpoints)
    if len(checkpoints) == 1:
        checkpoints = checkpoints * 2
    if len(checkpoints) != 2:
        raise ValueError(f"Give one checkpoint (shared) or two (one per detector), got {len(checkpoints)}.")
    t0 = predict(checkpoints[0], pulses_0, device = device, time_step = time_step)
    t1 = predict(checkpoints[1], pulses_1, device = device, time_step = time_step)
    return t0, t1, t0 - t1
