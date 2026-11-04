"""Task-local regression; drives the pinned public Swift callback, without model/data."""
from types import SimpleNamespace

from transformers import TrainerControl, TrainerState
from swift.callbacks.early_stop import EarlyStopCallback


def test_pinned_swift_callback_stops_only_after_stable_metric_interval():
    args = SimpleNamespace(early_stop_interval=1, greater_is_better=False)
    callback = EarlyStopCallback(args, trainer=None)
    state = TrainerState()
    control = TrainerControl()

    state.global_step = 1
    state.best_metric = 1.0
    callback.on_save(args, state, control)
    assert control.should_training_stop is False

    state.global_step = 2
    state.best_metric = 1.0
    control.should_training_stop = False
    callback.on_save(args, state, control)
    assert control.should_training_stop is True

    # A strict improvement resets the same callback's stability interval.
    state.global_step = 3
    state.best_metric = 0.8
    control.should_training_stop = False
    callback.on_save(args, state, control)
    assert control.should_training_stop is False

    state.global_step = 4
    state.best_metric = 0.8
    control.should_training_stop = False
    callback.on_save(args, state, control)
    assert control.should_training_stop is True
