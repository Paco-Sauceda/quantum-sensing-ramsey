# Quantum Sensing Demo 1: a qubit as a magnetometer

Demo for our Quantum Computing presentation (Prof. Glauner, DIT Deggendorf, WS 26/27) on **GPS-free navigation with quantum magnetometers**. It rebuilds the physics inside a quantum magnetometer with qubits in Qiskit, and shows where entanglement helps and where decoherence takes the gain away.

![Entangled qubits pick up the phase 3x faster, and lose it 3x faster](figures/fig3_single_vs_ghz.png)

## What it shows

| Step | Result | Figure |
| --- | --- | --- |
| Ramsey interferometry (H, field phase, H, measure) | Fringe frequency encodes the field; the fading envelope is decoherence (T2) | `fig2_ramsey_two_fields.png` |
| Read the field back by fitting the fringe | 50 nT → 49.4 nT, 150 nT → 150.4 nT | notebook, step 3 |
| 3-qubit GHZ state | Phase builds 3x faster (Heisenberg scaling), coherence fades 3x faster | `fig3_single_vs_ghz.png` |
| Precision at equal resources | No decoherence: GHZ is 1.71x more precise (theory: √3 = 1.73x). T2 ≤ 2 ms: GHZ is worse | `fig4_precision_vs_t2.png` |

**Takeaway:** entanglement gives a real quantum advantage in sensing only while coherence lasts. That is why fielded magnetometers use unentangled atomic ensembles, and why decoherence is the common enemy of quantum computers and quantum sensors.

## Course links

Spin in a magnetic field (slide 142) · Heisenberg uncertainty (162) · decoherence (184, 255) · Hadamard gate (228) · Bloch sphere (232) · NMR quantum computing (294) · quantum sensors and radar (328–331).

## Files

- `demo1_qubit_magnetometer.ipynb`: the demo, executed, with outputs
- `sensing.py`: circuits, noisy simulation, fringe fit, precision study
- `figures.py`: slide-ready figures in one visual style (saved to `figures/`)
- `run_ibm.py`: the same circuits on real IBM hardware, with real dephasing (`--fake` = dry run on a simulated IBM chip)

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter notebook demo1_qubit_magnetometer.ipynb
```

Real hardware: create a free IBM Quantum account, save your own token once with `QiskitRuntimeService.save_account(...)` (never commit it), then run `python run_ibm.py --fake` first and `python run_ibm.py` after. The run takes a few seconds of the free plan's 10 minutes per 28 days.

## Model and assumptions

- Field is a small offset ΔB (nT) from a known reference; phase per qubit = 2π · γ · ΔB · t with γ ≈ 7 Hz/nT (rubidium-87).
- Dephasing is a phase-damping channel that scales coherence by exp(−t/T2) per qubit; GHZ coherence decays as exp(−N·t/T2).
- The fit starts from the previous reading, as a tracking magnetometer would. Numbers are illustrative, not a model of a specific product.
- Simulator: Qiskit 2.6, Qiskit Aer 0.18.
