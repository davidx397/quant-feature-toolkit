# ppo.py
import numpy as np

def _ema(x: np.ndarray, length: int) -> np.ndarray:
    """Classic EMA with alpha = 2/(length+1). Seeds with first value."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    alpha = 2.0 / (length + 1.0)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i-1]
    return out

def ppo(close, fast=12, slow=26, signal=9, use_log=False):
    """
    Percentage Price Oscillator (classic):
      PPO line   = 100 * (EMA_fast - EMA_slow) / EMA_slow
      Signal     = EMA(PPO, signal)
      Histogram  = PPO - Signal

    Returns (ppo_line, signal_line, hist) as np.ndarrays with NaNs during warmup.
    """
    c = np.asarray(close, dtype=float)
    if use_log:
        c = np.log(c)

    ema_fast = _ema(c, fast)
    ema_slow = _ema(c, slow)

    denom = np.where(np.abs(ema_slow) < 1e-12, np.nan, ema_slow)
    ppo_line = 100.0 * (ema_fast - ema_slow) / denom
    signal_line = _ema(ppo_line, signal)
    hist = ppo_line - signal_line

    # Warmup NaNs (optional but chart-friendly)
    ppo_line[:slow-1] = np.nan
    signal_line[:slow-1 + signal - 1] = np.nan
    hist[:slow-1 + signal - 1] = np.nan
    return ppo_line, signal_line, hist

# Demo
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    price = 100 + np.cumsum(rng.normal(0, 1, 200))
    ppo_line, sig, hist = ppo(price, fast=12, slow=26, signal=9)
    print("last 5 PPO:", np.round(ppo_line[-5:], 3))
    print("last 5 SIG:", np.round(sig[-5:], 3))
    print("last 5 HIST:", np.round(hist[-5:], 3))
