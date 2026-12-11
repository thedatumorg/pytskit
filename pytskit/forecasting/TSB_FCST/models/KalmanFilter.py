"""Linear-Gaussian state-space forecaster based on the Kalman recursions.

Model, with hidden state x_t and observation z_t:

    x_t = F x_{t-1} + w_t,   w_t ~ N(0, Q)
    z_t = H x_t     + v_t,   v_t ~ N(0, R)

Reference: R. E. Kalman, "A New Approach to Linear Filtering and Prediction
Problems", Journal of Basic Engineering 82 (1960), 35-45.
"""

import numpy as np


class KalmanFilterModel:
    """Filter a univariate series, then extrapolate its last state.

    Parameters
    ----------
    F : array of shape (n, n)
        State transition matrix.
    B : ignored
        Control matrix. The forecaster has no control input, so it has no effect.
    H : array of shape (1, n)
        Observation matrix.
    Q : array of shape (n, n), optional
        Covariance of the state noise. Identity by default.
    R : array of shape (1, 1), optional
        Covariance of the observation noise. Identity by default.
    P : array of shape (n, n), optional
        Covariance of the initial state. Identity by default.
    x0 : array of shape (n, 1), optional
        Mean of the initial state. Zero by default.
    """

    def __init__(self, F=None, B=None, H=None, Q=None, R=None, P=None, x0=None):
        if F is None or H is None:
            raise ValueError("KalmanFilterModel needs both F and H.")

        self.F = np.asarray(F, dtype=float)
        self.H = np.atleast_2d(np.asarray(H, dtype=float))
        n_obs, n_states = self.H.shape
        if n_obs != 1:
            raise ValueError("KalmanFilterModel handles one observed series: H must have one row.")

        def covariance(value, size):
            return np.eye(size) if value is None else np.asarray(value, dtype=float)

        self.Q = covariance(Q, n_states)
        self.R = covariance(R, n_obs)
        self.state_cov = covariance(P, n_states)
        self.state_mean = (
            np.zeros(n_states) if x0 is None else np.array(x0, dtype=float).reshape(n_states)
        )

    def fit(self, measurements):
        """Run the filter over the series, keeping only the final state."""
        h = self.H[0]
        noise = self.R.item()
        mean, cov = self.state_mean, self.state_cov

        for value in np.asarray(measurements, dtype=float).reshape(-1):
            # Move the state distribution one step ahead.
            mean = self.F @ mean
            cov = self.F @ cov @ self.F.T + self.Q

            # Condition it on the new value. With a single observed series the
            # innovation variance is a scalar, so no matrix has to be inverted.
            cross = cov @ h
            variance = h @ cross + noise
            mean = mean + cross * ((value - h @ mean) / variance)
            cov = cov - np.outer(cross, cross) / variance
            cov = (cov + cov.T) / 2  # keep rounding errors from breaking symmetry

        self.state_mean, self.state_cov = mean, cov
        return self

    def predict(self, horizon):
        """Return the expected next `horizon` observations."""
        forecast = np.empty(horizon)
        mean = self.state_mean
        for step in range(horizon):
            mean = self.F @ mean
            forecast[step] = self.H[0] @ mean
        return forecast
