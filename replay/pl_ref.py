"""Run in venv-pl. usage: pl_ref.py backend n c_dtype diff_method reps theta.json out.json . Same ring ansatz/Hamiltonian as the lane bench, written independently."""
import sys, json, time, subprocess
import numpy as np, pennylane as qml
be, n, cd, dm, reps, thp, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6], sys.argv[7]
th = np.array(json.load(open(thp))['theta']); layers = 2
def smi():
    try: return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).split()[0])
    except Exception: return -1
co = [1.0] * n * 2 + [0.6] * n + [0.35] * n
ops = [qml.PauliX(i) @ qml.PauliX((i + 1) % n) for i in range(n)] + [qml.PauliY(i) @ qml.PauliY((i + 1) % n) for i in range(n)] + [qml.PauliZ(i) @ qml.PauliZ((i + 1) % n) for i in range(n)] + [qml.PauliZ(i) for i in range(n)]
H = qml.Hamiltonian(co, ops)
dev = qml.device(be, wires=n, **({'c_dtype': np.complex64 if cd == 'c64' else np.complex128} if be != 'default.qubit' else {}))
@qml.qnode(dev, diff_method=dm)
def c(p):
    for q in range(n): qml.Hadamard(wires=q)
    for l in range(layers):
        b = l * 3 * n
        for q in range(n): qml.RZ(p[b + q], wires=q)
        for q in range(n): qml.IsingZZ(p[b + n + q], wires=[q, (q + 1) % n])
        for q in range(n): qml.RX(p[b + 2 * n + q], wires=q)
    return qml.expval(H)
p = qml.numpy.array(th, requires_grad=True)
m0 = smi(); ts = []; peak = m0
for _ in range(reps):
    t = time.perf_counter(); v = c(p); g = qml.grad(c)(p); ts.append((time.perf_counter() - t) * 1e3); peak = max(peak, smi())
json.dump(dict(backend=be, n=n, c_dtype=cd, diff=dm, expval=float(v), grad=[float(x) for x in g], median_ms=float(np.median(ts)), nvsmi_before=m0, nvsmi_peak=peak), open(outp, 'w'))
print(be, n, cd, dm, 'ms', round(float(np.median(ts)), 3))
