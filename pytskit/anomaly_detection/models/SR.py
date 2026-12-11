import numpy as np
from .base import BaseDetector

class SpectralResidual(BaseDetector):
    """
    Spectral Residual (SR) anomaly detector.

    This method computes anomalies by:
    1. Transforming the input signal into the frequency domain via FFT.
    2. Applying a moving-average filter on the **log amplitude spectrum**
       to estimate the global trend.
    3. Subtracting this trend to get the **spectral residual**.
    4. Transforming the residual spectrum back to the time domain with IFFT.
    
    Peaks in the resulting SR series correspond to anomalies.

    Original formulation
    --------------------
    - Ren et al., "Time-Series Anomaly Detection Service at Microsoft," KDD 2019.
    - Implementation adapted from Andreas Mueller (Microsoft).

    Parameters
    ----------
    window_size : int, default=100
        Size of the moving-average filter applied to the log amplitude
        spectrum. Larger values produce smoother spectral trends and can
        suppress more global structure at the cost of responsiveness.

    normalize : bool, default=True
        Whether to normalize the input signal to [0, 1] before computing
        the spectral residual. Normalization improves numerical stability
        and makes scores more comparable across different scales.

    Attributes
    ----------
    decision_scores_ : np.ndarray of shape (n_samples,), optional
        The anomaly scores of the data passed to ``fit`` if you choose to
        call ``fit(X)`` and manually set them there. Higher scores indicate
        more anomalous points. Not automatically populated unless you use
        this class in a training-style pipeline.

    threshold_ : float, optional
        Threshold based on the contamination factor if set and processed
        via the parent ``BaseDetector`` utilities. Not used directly in this
        minimal SR implementation.

    labels_ : np.ndarray of shape (n_samples,), optional
        Binary labels (0 for inliers, 1 for outliers) derived from
        ``decision_scores_`` and ``threshold_`` if you choose to integrate
        SR with the full ``BaseDetector`` workflow.
    """

    def __init__(self, window_size: int = 100, normalize: bool = True):
        self.window_size = window_size
        self.normalize = normalize

    def fit(self, X, y=None):
        """
        SR is a non-parametric method — nothing is learned.
        This method exists only for API consistency.

        Parameters
        ----------
        X : np.ndarray
            Input time series. Not used in the current implementation,
            but kept for compatibility with the detector API.

        y : Ignored
            Present only for API consistency with sklearn-style estimators.

        Returns
        -------
        self : SpectralResidual
            The detector itself.
        """
        # If you want to be strict you could compute decision_scores_ here:
        # X = np.asarray(X).ravel()
        # if self.normalize:
        #     X = (X - X.min()) / (X.max() - X.min() + 1e-12)
        # self.decision_scores_ = self._spectral_residual(X)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SR anomaly scores for a 1D time series.

        Parameters
        ----------
        X : np.ndarray of shape (T,) or (T, 1)
            Input time series. If a 2D array is passed, it will be flattened
            via ``ravel()`` and treated as a single univariate sequence.

        Returns
        -------
        sr : np.ndarray of shape (T,)
            Spectral residual anomaly scores. Larger values indicate more
            anomalous points.
        """
        X = np.asarray(X).ravel()

        if self.normalize:
            denom = X.max() - X.min()
            if denom <= 0:
                # Constant signal → no variation, all scores will be ~0
                X = np.zeros_like(X, dtype=float)
            else:
                X = (X - X.min()) / (denom + 1e-12)

        return self._spectral_residual(X)

    def _spectral_residual(self, X: np.ndarray) -> np.ndarray:
        """
        Internal helper to compute the spectral residual transform of a signal.

        Steps
        -----
        1. Compute FFT of the input signal.
        2. Extract amplitude and phase.
        3. Apply a moving-average over the log amplitude (frequency domain).
        4. Subtract the moving-average (trend) from log amplitude.
        5. Reconstruct a complex spectrum from residual+phase and apply IFFT.

        Parameters
        ----------
        X : np.ndarray of shape (T,)
            Normalized 1D input signal.

        Returns
        -------
        sr : np.ndarray of shape (T,)
            Spectral residual magnitude in the time domain.
        """
        # 1) FFT
        fft = np.fft.fft(X)

        # 2) Amplitude and phase decomposition
        amp = np.abs(fft)
        log_amp = np.log(amp + 1e-12)   # avoid log(0)
        phase = np.angle(fft)

        # 3) Split into bias and symmetric frequency components
        bias = log_amp[:1]       # DC component
        sym_freq = log_amp[1:]   # remaining frequencies

        # Keep only the first half of symmetric frequencies (positive freqs)
        freq = sym_freq[: (len(sym_freq) + 1) // 2]

        # 4) Moving-average filter (on log amplitude spectrum)
        w = self.window_size
        if w < 1:
            raise ValueError(f"window_size must be >= 1, got {w}")

        pad_left = (w - 1) // 2

        # Symmetric padding with edge values to keep center alignment
        padded_freq = np.concatenate([
            np.full(pad_left, freq[0]),         # pad left with first value
            freq,                               # main frequency slice
            np.full(w - pad_left - 1, freq[-1]) # pad right with last value
        ])

        # Uniform kernel for moving average
        conv_kernel = np.ones(w) / w
        ma_freq = np.convolve(padded_freq, conv_kernel, mode="valid")

        # 5) Reconstruct full moving-average log spectrum (symmetric)
        ma_log_amp = np.concatenate([
            bias,
            ma_freq,
            (ma_freq[:-1] if len(sym_freq) % 2 == 1 else ma_freq)[::-1],
        ])

        # Ensure dimensions match
        assert ma_log_amp.shape[0] == log_amp.shape[0], \
            "`ma_log_amp` size does not match `log_amp` size."

        # 6) Residual spectrum (log space)
        res_amp = log_amp - ma_log_amp

        # 7) Back to time domain: inverse FFT of exp(residual + j * phase)
        sr = np.abs(np.fft.ifft(np.exp(res_amp + 1j * phase)))
        return sr