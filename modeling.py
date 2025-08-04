# modeling.py
import numpy as np
from darts.metrics import mape
from darts.models import (
    ARIMA,
    AutoARIMA,
    ExponentialSmoothing,
    Prophet,
    Theta,
    NaiveDrift,
    NaiveSeasonal,
    TBATS,
    KalmanForecaster
)

# Map every “no-arg” model in darts to a factory
CORE_MODELS = {
    'arima':                lambda: ARIMA(),
    'autoarima':            lambda: AutoARIMA(),
    'ets':                  lambda: ExponentialSmoothing(),
    'prophet':              lambda: Prophet(),
    'theta':                lambda: Theta(),
    'naive_drift':          lambda: NaiveDrift(),
    'naive_seasonal':       lambda: NaiveSeasonal(),
    'tbats':                lambda: TBATS(),
    'kalman':               lambda: KalmanForecaster(),
}

def backtest(ts, model_ctor, folds=3):
    """Rolling-origin CV returning avg. MAPE."""
    errors = []
    for k in range(1, folds+1):
        train, val = ts.split_before(1 - k/(folds+1))
        m = model_ctor().fit(train)
        pred = m.predict(len(val))
        errors.append(mape(val, pred))
    return np.mean(errors) if errors else float('inf')

def select_best_model(ts):
    """Chooses best among CORE_MODELS by backtest score."""
    scores = {}
    for name, ctor in CORE_MODELS.items():
        score = backtest(ts, ctor)
        print(f"{name:15s} → MAPE {score:.2f}%")
        scores[name] = score
    best = min(scores, key=scores.get)
    print(f"\n>>> Selected: {best} (MAPE {scores[best]:.2f}%) <<<\n")
    model = CORE_MODELS[best]().fit(ts)
    return best, model
