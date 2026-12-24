"""Run the Ramsey (1 qubit) and GHZ-3 sensing circuits on a real IBM quantum computer.

On hardware the decoherence is real: each circuit waits with a `delay`, and the
qubits dephase on their own (IBM T2 is ~100 us). The "field" is still emulated as
an Rz phase that grows with the waiting time, at F_HZ hertz per qubit.

Setup (once): create a free IBM Quantum account and save the token on this
machine yourself, never in this file:
    from qiskit_ibm_runtime import QiskitRuntimeService
    QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="...")

Usage:
    python run_ibm.py --fake      # dry run on a noisy simulator of an IBM chip
    python run_ibm.py             # real hardware (uses a few seconds of the free 10 min)
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

F_HZ = 10e3                             # emulated precession frequency per qubit
DELAYS_US = np.linspace(0, 100, 26)     # waiting times (4 us steps: >= 8 points per GHZ fringe)
SHOTS = 1000


def hw_circuit(n_qubits: int, delay_us: float) -> QuantumCircuit:
    qc = QuantumCircuit(n_qubits, 1)
    qc.h(0)
    for q in range(n_qubits - 1):
        qc.cx(q, q + 1)
    for q in range(n_qubits):
        qc.delay(delay_us, q, unit="us")
        qc.rz(2 * np.pi * F_HZ * delay_us * 1e-6, q)
    for q in reversed(range(n_qubits - 1)):
        qc.cx(q, q + 1)
    qc.h(0)
    qc.measure(0, 0)
    return qc


def get_backend(fake: bool):
    if fake:
        from qiskit_aer import AerSimulator
        from qiskit_ibm_runtime.fake_provider import FakeBrisbane
        return AerSimulator.from_backend(FakeBrisbane())
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    return service.least_busy(operational=True, simulator=False, min_num_qubits=3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fake", action="store_true", help="noisy simulator instead of hardware")
    args = parser.parse_args()

    backend = get_backend(args.fake)
    circuits = [hw_circuit(n, d) for n in (1, 3) for d in DELAYS_US]
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend,
                                      scheduling_method="alap")
    isa = pm.run(circuits)

    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    job = sampler.run(isa, shots=SHOTS)
    print("job id:", job.job_id() if callable(getattr(job, "job_id", None)) else "local")
    results = job.result()

    p0 = [results[i].data.c.get_counts().get("0", 0) / SHOTS for i in range(len(circuits))]
    k = len(DELAYS_US)
    out = {
        "backend": getattr(backend, "name", str(backend)),
        "fake": args.fake,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "f_hz": F_HZ, "shots": SHOTS, "delays_us": DELAYS_US.tolist(),
        "p0_single": p0[:k], "p0_ghz3": p0[k:],
    }
    Path("results").mkdir(exist_ok=True)
    tag = "brisbane" if args.fake else out["backend"]
    name = f"results/{'fake' if args.fake else 'ibm'}_{tag}.json"
    Path(name).write_text(json.dumps(out, indent=1))
    print("saved", name)
    for d, a, b in zip(DELAYS_US, out["p0_single"], out["p0_ghz3"]):
        print(f"{d:6.1f} us   1 qubit {a:.3f}   GHZ-3 {b:.3f}")


if __name__ == "__main__":
    main()
