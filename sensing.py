"""A qubit used as a magnetometer: Ramsey interferometry and GHZ-enhanced sensing.

Physics model (illustrative numbers, close to a rubidium vapour magnetometer):
    - The sensor measures a small field offset dB (nT) relative to a known reference.
    - A spin in a field precesses: phase = 2*pi * GAMMA * dB * t.
    - Dephasing shrinks the coherence of each qubit by exp(-t / T2).

Circuits:
    Ramsey (1 qubit):   H -> Rz(phase) -> [dephasing] -> H -> measure
                        P(0) = (1 + C * cos(phase)) / 2,  C = exp(-t/T2)
    GHZ (N qubits):     H, CNOT chain -> Rz(phase) on every qubit -> [dephasing]
                        -> CNOT chain reversed, H -> measure qubit 0
                        P(0) = (1 + C**N * cos(N * phase)) / 2
    The GHZ state picks up the phase N times faster (Heisenberg scaling) but also
    loses coherence N times faster: that trade-off is the point of the demo.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import phase_damping_error
from scipy.optimize import curve_fit

GAMMA_HZ_PER_NT = 7.0  # gyromagnetic ratio of 87Rb ground state, ~7 Hz/nT

_SIM = AerSimulator()


def phase(db_nt: float, t_s: float) -> float:
    """Phase picked up by one spin in field offset db_nt after time t_s."""
    return 2 * np.pi * GAMMA_HZ_PER_NT * db_nt * t_s


def _dephase(qc: QuantumCircuit, qubit: int, t_s: float, t2_s: float | None) -> None:
    """Append a phase-damping channel that scales coherence by exp(-t/T2)."""
    if t2_s is None:
        return
    lam = 1 - np.exp(-2 * t_s / t2_s)  # off-diagonal factor sqrt(1-lam) = exp(-t/T2)
    if lam > 0:
        qc.append(phase_damping_error(lam).to_instruction(), [qubit])


def sensing_circuit(n_qubits: int, db_nt: float, t_s: float,
                    t2_s: float | None = None, measure: bool = True) -> QuantumCircuit:
    """Ramsey circuit for n_qubits=1, GHZ-enhanced Ramsey for n_qubits>1."""
    qc = QuantumCircuit(n_qubits, 1)
    qc.h(0)
    for q in range(n_qubits - 1):
        qc.cx(q, q + 1)
    qc.barrier(label="field acts")
    for q in range(n_qubits):
        qc.rz(phase(db_nt, t_s), q)
        _dephase(qc, q, t_s, t2_s)
    qc.barrier(label="readout")
    for q in reversed(range(n_qubits - 1)):
        qc.cx(q, q + 1)
    qc.h(0)
    if measure:
        qc.measure(0, 0)
    return qc


def run_sweep(n_qubits: int, db_nt: float, times_s: np.ndarray,
              t2_s: float | None = None, shots: int = 1000,
              seed: int | None = None) -> np.ndarray:
    """Return measured P(0) for every free-evolution time (one circuit per time)."""
    circuits = [sensing_circuit(n_qubits, db_nt, t, t2_s) for t in times_s]
    job = _SIM.run(transpile(circuits, _SIM), shots=shots, seed_simulator=seed)
    result = job.result()
    return np.array([result.get_counts(i).get("0", 0) / shots
                     for i in range(len(circuits))])


def fringe_model(t_s, db_nt, contrast, n_qubits):
    return 0.5 * (1 + contrast * np.cos(n_qubits * phase(db_nt, t_s)))


def fit_field(times_s: np.ndarray, p0: np.ndarray, n_qubits: int,
              db_guess_nt: float) -> float:
    """Fit the fringe and return the estimated field offset (nT).

    The guess stands for the sensor's previous reading: a magnetometer tracks
    small changes, it does not search the whole range from scratch.
    """
    def model(t, db, contrast):
        return fringe_model(t, db, contrast, n_qubits)

    (db_fit, _), _ = curve_fit(model, times_s, p0, p0=[db_guess_nt, 0.8],
                               bounds=([0, 0], [np.inf, 1]))
    return float(db_fit)


def precision_study(db_nt: float, times_s: np.ndarray, t2_s: float | None,
                    shots_per_point: int, repeats: int = 100,
                    seed: int = 7) -> dict[str, np.ndarray]:
    """Repeat the field estimate many times and collect the estimates.

    Fair comparison at equal resources (same number of qubit-measurements):
        - '1 qubit x3 shots': a single Ramsey qubit with 3x the shots
          (same as 3 independent qubits, standard quantum limit)
        - 'GHZ-3': three entangled qubits with 1x the shots
    """
    rng = np.random.default_rng(seed)
    estimates = {"1 qubit, 3x shots": [], "GHZ-3, 1x shots": []}
    for _ in range(repeats):
        s = int(rng.integers(1_000_000))
        p_single = run_sweep(1, db_nt, times_s, t2_s, 3 * shots_per_point, seed=s)
        p_ghz = run_sweep(3, db_nt, times_s, t2_s, shots_per_point, seed=s + 1)
        for key, p, n in (("1 qubit, 3x shots", p_single, 1), ("GHZ-3, 1x shots", p_ghz, 3)):
            try:
                estimates[key].append(fit_field(times_s, p, n, db_nt))
            except RuntimeError:  # fit did not converge: fringe washed out by noise
                estimates[key].append(np.nan)
    return {k: np.array(v) for k, v in estimates.items()}
