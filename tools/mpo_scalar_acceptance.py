"""Task-scoped scalar MPO loss gate; this does not establish L2 tensor parity."""
import math
import statistics


LOSS_ATOL = 2e-5
LOSS_RTOL = 2e-4
DEFAULT_WINDOW_SIZE = 50


def evaluate_scalar_mpo(native_loss, candidate_loss, native_nll, candidate_nll,
                        native_grad_norm, candidate_grad_norm,
                        window_size=DEFAULT_WINDOW_SIZE):
    """Evaluate scalar loss agreement and a near-zero plateau criterion.

    Plateau uses the existing scalar loss scale between the last two adjacent
    windows: |late - early| <= LOSS_ATOL + LOSS_RTOL * |early|.
    All series must be paired, finite and at least two windows long.
    """
    series = {
        'native_loss': native_loss,
        'candidate_loss': candidate_loss,
        'native_nll': native_nll,
        'candidate_nll': candidate_nll,
        'native_grad_norm': native_grad_norm,
        'candidate_grad_norm': candidate_grad_norm,
    }
    if not isinstance(window_size, int) or window_size <= 0:
        raise ValueError('window_size must be a positive integer')
    lengths = {len(values) for values in series.values()}
    if len(lengths) != 1:
        raise ValueError('all native/candidate metric series must have equal length')
    steps = lengths.pop()
    if steps < 2 * window_size:
        raise ValueError(f'at least {2 * window_size} paired steps are required')
    if any(not math.isfinite(float(value)) for values in series.values() for value in values):
        raise ValueError('loss, NLL and gradient norm series must all be finite')

    native = [float(value) for value in native_loss]
    candidate = [float(value) for value in candidate_loss]
    deltas = [abs(a - b) for a, b in zip(native, candidate)]
    normalized = [delta / (LOSS_ATOL + LOSS_RTOL * abs(a))
                  for a, delta in zip(native, deltas)]

    early = statistics.mean(native[-2 * window_size:-window_size])
    late = statistics.mean(native[-window_size:])
    candidate_early = statistics.mean(candidate[-2 * window_size:-window_size])
    candidate_late = statistics.mean(candidate[-window_size:])
    native_window_delta = abs(late - early)
    candidate_window_delta = abs(candidate_late - candidate_early)
    native_window_tolerance = LOSS_ATOL + LOSS_RTOL * abs(early)
    candidate_window_tolerance = LOSS_ATOL + LOSS_RTOL * abs(candidate_early)

    plateau = (native_window_delta <= native_window_tolerance
               and candidate_window_delta <= candidate_window_tolerance)
    scalar_parity = max(normalized, default=0.0) <= 1.0
    return {
        'steps': steps,
        'finite': True,
        'plateau': plateau,
        'plateau_window_size': window_size,
        'native_early_mean': early,
        'native_late_mean': late,
        'native_window_delta': native_window_delta,
        'native_window_tolerance': native_window_tolerance,
        'candidate_early_mean': candidate_early,
        'candidate_late_mean': candidate_late,
        'candidate_window_delta': candidate_window_delta,
        'candidate_window_tolerance': candidate_window_tolerance,
        'scalar_parity': scalar_parity,
        'loss_atol': LOSS_ATOL,
        'loss_rtol': LOSS_RTOL,
        'max_loss_abs_delta': max(deltas, default=0.0),
        'max_loss_normalized_error': max(normalized, default=0.0),
        'passed': plateau and scalar_parity,
    }
