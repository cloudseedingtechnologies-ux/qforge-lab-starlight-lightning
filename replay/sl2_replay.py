"""Run in lane py_gpu env INSIDE a gpu lease. Starlight-Lightning v2 (lane copy, only TMP_ROOT redirected) vs independent references."""
import sys, os, json, math, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sl2_copy.py: see make_sl2_copy.sh
import numpy as np, torch
import sl2_copy as S
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root; needs W/scratch/ad11/ (mkdir) for theta/ref files
W_REPLAY = W + '/replay'
PLPY = os.environ.get('PL_PYTHON', 'python')  # interpreter with pennylane + lightning.gpu
out = {}
def smi():
    return int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).split()[0])
rng = np.random.default_rng(9090)
for n, cd in ((8, 'c128'), (10, 'c128'), (18, 'c128'), (20, 'c64')):
    th = rng.uniform(-math.pi, math.pi, size=(2 * 3 * n,))
    tp = f'{W}/replay/theta_n{n}.json'; json.dump(dict(theta=th.tolist()), open(tp, 'w'))
    hp = S.group_pauli_by_x(S.heisenberg_ring_terms(n)); td = torch.float32 if cd == 'c64' else torch.float64
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); m0 = smi()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t = time.perf_counter(); evs, g = S.run_ring_ansatz_adjoint_gpu(n, 2, th, [hp], td); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) * 1e3)
    sl = dict(median_ms=float(np.median(ts)), expval=float(evs[0]), torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20, nvsmi_delta_mib=smi() - m0, grad=g[0].tolist())
    torch.cuda.empty_cache()
    res = dict(sl=dict(median_ms=sl['median_ms'], expval=sl['expval'], torch_peak_mib=sl['torch_peak_mib'], nvsmi_delta_mib=sl['nvsmi_delta_mib']))
    refs = []
    if n <= 10: refs = [('default.qubit', 'parameter-shift', 'cpu')]
    else: refs = [('lightning.gpu', 'adjoint', 'gpu'), ('lightning.qubit', 'adjoint', 'cpu')]
    for be, dm, kind in refs:
        op = f'{W}/replay/ref_{be}_n{n}.json'
        env = dict(os.environ); env.pop('PYTHONPATH', None)
        r = subprocess.run([PLPY, '-B', f'{W}/replay/pl_ref.py', be, str(n), cd, dm, '3' if n <= 10 else '5', tp, op], capture_output=True, text=True, env=env)
        if r.returncode: res[be] = dict(error=r.stderr[-300:]); continue
        d = json.load(open(op)); gref = np.array(d['grad'])
        res[be] = dict(diff=dm, median_ms=d['median_ms'], expval_abs_diff=abs(d['expval'] - sl['expval']), grad_max_abs_diff=float(np.max(np.abs(gref - np.array(sl['grad'])))), speedup_ref_over_sl=d['median_ms'] / sl['median_ms'], ref_nvsmi_delta_mib=d['nvsmi_peak'] - d['nvsmi_before'])
    out[f'n{n}_{cd}'] = res; print(n, cd, json.dumps(res), flush=True)
json.dump(out, open(f'{W}/replay/replay_result.json', 'w'), indent=1)
