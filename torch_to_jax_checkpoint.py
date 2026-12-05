"""Reconstruct JAX leaves from named PyTorch tensors for checkpoint audits."""
import numpy as np


def reconstruct_leaf(path, reference, tensors, destinations):
    """Invert the existing JAX-to-Torch mapping with shape and coverage checks."""
    expected = np.asarray(reference)
    target = expected.copy()
    visited = set()
    mapping = list(destinations(path))
    if not mapping:
        raise ValueError('No destinations for ' + repr(path))
    for name, index, transpose in mapping:
        if name not in tensors:
            raise ValueError('Missing tensor ' + name)
        if (name, index) in visited:
            raise ValueError('Duplicate tensor mapping ' + name)
        visited.add((name, index))
        value = tensors[name]
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        if transpose:
            value = value.T
        expected_shape = target.shape if index is None else target[index].shape
        if value.shape != expected_shape or value.dtype != target.dtype:
            raise ValueError('Shape or dtype mismatch for ' + name)
        if index is None:
            target[...] = value
        else:
            target[index] = value
    return target


def reconstruct_tree(template, tensors, destinations):
    """Rebuild dict/tuple/list leaves and reject incomplete tensor coverage."""
    used = set()

    def mapping(path):
        mapped = list(destinations(path))
        for name, _, _ in mapped:
            if name in used:
                raise ValueError('Tensor used by more than one JAX leaf: ' + name)
            used.add(name)
        return mapped

    def visit(value, path):
        if isinstance(value, dict):
            return {key: visit(child, path + (str(key),)) for key, child in value.items()}
        if isinstance(value, tuple):
            return tuple(visit(child, path + (str(index),)) for index, child in enumerate(value))
        if isinstance(value, list):
            return [visit(child, path + (str(index),)) for index, child in enumerate(value)]
        return reconstruct_leaf(path, value, tensors, mapping)

    result = visit(template, ())
    missing = set(tensors) - used
    if missing:
        raise ValueError('Unmapped PyTorch tensors: ' + ', '.join(sorted(missing)[:10]))
    return result


def named_optimizer_state(named_parameters, optimizer_state):
    """Associate saved optimizer parameter IDs with their original model names."""
    names = [name for name, _ in named_parameters]
    ids = [item for group in optimizer_state['param_groups'] for item in group['params']]
    if len(names) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError('Optimizer parameter IDs do not match model parameters')
    states = optimizer_state['state']
    if set(states) != set(ids):
        raise ValueError('Missing or unexpected optimizer state')
    moments = {'mu': {}, 'nu': {}}
    counts = set()
    for name, identifier in zip(names, ids):
        state = states[identifier]
        if not {'step', 'exp_avg', 'exp_avg_sq'} <= state.keys():
            raise ValueError('Incomplete Adam state for ' + name)
        count = state['step']
        if hasattr(count, 'item'):
            count = count.item()
        if int(count) != count or count < 0:
            raise ValueError('Invalid Adam count for ' + name)
        counts.add(int(count))
        moments['mu'][name] = state['exp_avg']
        moments['nu'][name] = state['exp_avg_sq']
    if len(counts) != 1:
        raise ValueError('Adam counts differ across parameters')
    return next(iter(counts)), moments


def convert_checkpoint(saved, model, template, fresh_optimizer_state, destinations):
    """Convert one loaded Torch checkpoint to JAX arrays and Optax Adam state.

    The model must have been constructed with the exact parameter order used
    by the saved Torch optimizer. Callers must verify the model architecture,
    source checkpoint hash, and this ordering against the original runner.
    """
    named_parameters = list(model.named_parameters())
    names = [name for name, _ in named_parameters]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate model parameter names')
    model_state = saved['model']
    if set(model_state) != set(names):
        raise ValueError('Checkpoint model state and model parameter names differ')
    count, moments = named_optimizer_state(named_parameters, saved['optimizer'])
    if int(saved['step']) != count:
        raise ValueError('Checkpoint step and Adam count differ')
    parameters = reconstruct_tree(template, model_state, destinations)
    def zeros(value):
        if isinstance(value, dict):
            return {key: zeros(child) for key, child in value.items()}
        if isinstance(value, tuple):
            return tuple(zeros(child) for child in value)
        if isinstance(value, list):
            return [zeros(child) for child in value]
        return np.zeros_like(value)
    zero_template = zeros(template)
    mu = reconstruct_tree(zero_template, moments['mu'], destinations)
    nu = reconstruct_tree(zero_template, moments['nu'], destinations)
    if not isinstance(fresh_optimizer_state, tuple) or len(fresh_optimizer_state) != 2:
        raise ValueError('Unexpected Optax optimizer state structure')
    adam = fresh_optimizer_state[1]
    if not all(hasattr(adam, key) for key in ('count', 'mu', 'nu', '_replace')):
        raise ValueError('Unexpected Optax Adam state')
    updated = adam._replace(count=np.asarray(count, dtype=np.int32), mu=mu, nu=nu)
    return parameters, (fresh_optimizer_state[0], updated), int(saved['cursor'])
