#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Resumable Temporally Extended Dissipative Blanket Analysis.

Designed for laptop interruption / lid-close scenarios:
- one checkpoint per seed-level job
- re-running the same command skips completed jobs
- --finalize-only rebuilds summaries from partial files
- fixes H < stride history-offset bug
"""
from __future__ import annotations

import argparse, json, math, os, re, shutil, sys, time, traceback
import concurrent.futures
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

@dataclass(frozen=True)
class Config:
    outdir: str
    n_seeds: int = 100
    n_surrogates: int = 1000
    n_boot: int = 5000
    seed0: int = 20260519
    dt: float = 0.01
    total_time: float = 2000.0
    discard_frac: float = 0.20
    mu: float = 0.20
    lambda_S: float = 0.60
    gamma: float = 0.40
    lambda_A: float = 0.60
    kappa: float = 1.00
    alpha: float = 1.00
    rho: float = 0.80
    chi: float = 0.05
    sigma_E: float = 0.50
    sigma_S: float = 0.10
    sigma_I: float = 0.10
    sigma_A: float = 0.10
    delays: Tuple[float, ...] = (0.00, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20, 1.60, 2.00)
    H_times: Tuple[float, ...] = (0.00, 0.05, 0.10, 0.20, 0.40, 0.80, 1.20, 1.60, 2.40, 3.20, 4.00)
    history_stride_times: Tuple[float, ...] = (0.10,)
    q_values: Tuple[float, ...] = (0.50, 0.80)
    ridge_scale: float = 1e-8
    min_shift_frac: float = 0.10
    run_linear: bool = True
    run_tanh: bool = True
    run_controls: bool = True
    run_chi_robustness: bool = True
    run_sensitivity: bool = True
    make_figures: bool = True
    stop_after_jobs: int = 0
    workers: int = 1

class Logger:
    def __init__(self, outdir: Path):
        self.t0 = time.time()
        self.log_path = outdir / 'run.log'
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open('a', encoding='utf-8') as f:
            f.write('\n' + '='*80 + '\n')
            f.write(f"New run started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    def msg(self, s: str):
        line = f"[{time.time()-self.t0:9.1f}s] {s}"
        print(line, flush=True)
        with self.log_path.open('a', encoding='utf-8') as f:
            f.write(line + '\n')

def safe_name(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(s))

def atomic_write_csv(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)

def atomic_write_text(text: str, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)

def f_response(x, mode: str):
    if mode == 'linear': return x
    if mode == 'tanh': return np.tanh(x)
    raise ValueError(mode)

def simulate_sa_model(cfg: Config, tau: float, seed: int, response: str, params: Dict[str, float]):
    p = dict(mu=cfg.mu, lambda_S=cfg.lambda_S, gamma=cfg.gamma, lambda_A=cfg.lambda_A,
             kappa=cfg.kappa, alpha=cfg.alpha, rho=cfg.rho, chi=cfg.chi,
             sigma_E=cfg.sigma_E, sigma_S=cfg.sigma_S, sigma_I=cfg.sigma_I, sigma_A=cfg.sigma_A)
    p.update(params)
    rng = np.random.default_rng(seed)
    n_steps = int(round(cfg.total_time / cfg.dt))
    discard = int(round(cfg.discard_frac * n_steps))
    d = int(round(tau / cfg.dt))
    sq = math.sqrt(cfg.dt)
    E = np.zeros(n_steps + 1); S = np.zeros(n_steps + 1); I = np.zeros(n_steps + 1); A = np.zeros(n_steps + 1)
    eE = rng.standard_normal(n_steps); eS = rng.standard_normal(n_steps); eI = rng.standard_normal(n_steps); eA = rng.standard_normal(n_steps)
    for n in range(n_steps):
        Sd = S[n-d] if n-d >= 0 else S[0]
        E[n+1] = E[n] + (-p['mu']*E[n] + p['chi']*A[n])*cfg.dt + p['sigma_E']*sq*eE[n]
        S[n+1] = S[n] + (-p['lambda_S']*S[n] + p['kappa']*E[n])*cfg.dt + p['sigma_S']*sq*eS[n]
        I[n+1] = I[n] + (-p['gamma']*I[n] + p['alpha']*f_response(Sd, response))*cfg.dt + p['sigma_I']*sq*eI[n]
        A[n+1] = A[n] + (-p['lambda_A']*A[n] + p['rho']*f_response(I[n], response))*cfg.dt + p['sigma_A']*sq*eA[n]
    return E[discard:], S[discard:], I[discard:], A[discard:]

def conditional_covariance(X, Z, ridge_scale):
    X = np.asarray(X, dtype=float); Z = np.asarray(Z, dtype=float)
    if X.ndim == 1: X = X.reshape(-1, 1)
    if Z.ndim == 1: Z = Z.reshape(-1, 1)
    X -= X.mean(0, keepdims=True); Z -= Z.mean(0, keepdims=True)
    n = len(X)
    Sxx = X.T @ X / max(n-1, 1); Sxz = X.T @ Z / max(n-1, 1); Szz = Z.T @ Z / max(n-1, 1)
    tr = float(np.trace(Szz)); dim = Szz.shape[0]
    eps = ridge_scale * tr / dim if tr > 0 else ridge_scale
    return Sxx - Sxz @ np.linalg.solve(Szz + eps*np.eye(dim), Sxz.T)

def gaussian_cmi(Iv, Ev, Z, ridge_scale):
    C = conditional_covariance(np.column_stack([Iv, Ev]), Z, ridge_scale)
    vI = max(float(C[0,0]), 1e-300); vE = max(float(C[1,1]), 1e-300); det = max(float(np.linalg.det(C)), 1e-300)
    val = 0.5 * math.log((vI*vE)/det)
    return max(val, 0.0) if np.isfinite(val) else np.nan

def linear_r2(Ev, Iv, Z):
    y = np.asarray(Ev, dtype=float)
    X = np.column_stack([np.ones(len(y)), Iv, Z])
    XtX = X.T @ X
    tr = float(np.trace(XtX)); eps = 1e-10 * tr / XtX.shape[0] if tr > 0 else 1e-10
    beta = np.linalg.solve(XtX + eps*np.eye(XtX.shape[0]), X.T @ y)
    yh = X @ beta
    denom = float(np.var(y))
    return float(1 - np.var(y-yh)/denom) if denom > 0 else np.nan

def spearman_rank_corr(x: Iterable[float], y: Iterable[float]) -> float:
    xs = pd.Series(np.asarray(list(x), dtype=float)); ys = pd.Series(np.asarray(list(y), dtype=float))
    m = np.isfinite(xs.to_numpy()) & np.isfinite(ys.to_numpy())
    xs = xs[m]; ys = ys[m]
    if len(xs) < 2: return np.nan
    rx = xs.rank(method='average'); ry = ys.rank(method='average')
    if float(rx.std()) == 0 or float(ry.std()) == 0: return np.nan
    return float(rx.corr(ry))

def bootstrap_ci(vals, n_boot, rng):
    arr = np.asarray([v for v in vals if np.isfinite(v)], dtype=float)
    if len(arr) == 0: return np.nan, np.nan
    if len(arr) == 1: return float(arr[0]), float(arr[0])
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    stat = arr[idx].mean(axis=1)
    return float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))

def max_lag_steps(cfg: Config) -> int:
    max_H = max(cfg.H_times) if cfg.H_times else 0.0
    max_delay = max(cfg.delays) if cfg.delays else 0.0
    max_stride = max(cfg.history_stride_times) if cfg.history_stride_times else 0.0
    required = max(max_H, 2.0*max_delay + 0.80) + max_stride
    return int(round(required / cfg.dt))

def make_history_boundary(S, A, H_time, stride_time, maxlag, dt):
    Hs = int(round(H_time / dt)); rs = max(1, int(round(stride_time / dt)))
    n = len(S) - maxlag
    if n <= 50: raise ValueError('Time series too short after maxlag alignment')
    cols = [S[maxlag:maxlag+n], A[maxlag:maxlag+n]]
    offsets: List[int] = []
    if Hs > 0:
        offsets = list(range(rs, Hs+1, rs))
        if (not offsets) or offsets[-1] != Hs:
            offsets.append(Hs)
        offsets = sorted(set(offsets))
        for off in offsets:
            cols.append(S[maxlag-off:maxlag-off+n])
    return np.column_stack(cols), offsets

def make_delay_aligned_boundary(S, A, tau, h_time, maxlag, dt):
    d = int(round(tau/dt)); h = int(round(h_time/dt)); n = len(S) - maxlag
    cols = [S[maxlag:maxlag+n], A[maxlag:maxlag+n]]; offsets = [0]
    for off in range(d+h, d-h-1, -1):
        if off >= 0 and off not in offsets: offsets.append(off)
    for off in offsets:
        if off != 0: cols.append(S[maxlag-off:maxlag-off+n])
    return np.column_stack(cols), offsets

def make_misaligned_boundary(S, A, center_steps, h_steps, maxlag):
    n = len(S) - maxlag
    cols = [S[maxlag:maxlag+n], A[maxlag:maxlag+n]]; offsets = [0]
    for off in range(center_steps+h_steps, center_steps-h_steps-1, -1):
        if off >= 0 and off not in offsets: offsets.append(off)
    for off in offsets:
        if off != 0: cols.append(S[maxlag-off:maxlag-off+n])
    return np.column_stack(cols), offsets

def build_scenarios(cfg: Config):
    s = []
    if cfg.run_linear: s.append(dict(scenario='baseline_linear', kind='primary', response='linear', params={}))
    if cfg.run_tanh: s.append(dict(scenario='baseline_tanh', kind='nonlinear_robustness', response='tanh', params={}))
    if cfg.run_controls:
        s += [dict(scenario='control_no_external_sensory_kappa0', kind='control', response='linear', params={'kappa':0.0}),
              dict(scenario='control_no_sensory_internal_alpha0', kind='control', response='linear', params={'alpha':0.0})]
    if cfg.run_chi_robustness:
        for chi in (0.00, 0.10, 0.30): s.append(dict(scenario=f'robust_chi_{chi:g}', kind='chi_robustness', response='linear', params={'chi':chi}))
    if cfg.run_sensitivity:
        sens = {'gamma':(0.20,0.80),'lambda_S':(0.30,1.20),'lambda_A':(0.30,1.20),'rho':(0.40,1.20),'sigma_I':(0.05,0.20),'sigma_S':(0.05,0.20)}
        for k, vals in sens.items():
            for v in vals: s.append(dict(scenario=f'sensitivity_{k}_{v:g}', kind='sensitivity', response='linear', params={k:float(v)}))
    return s

def build_jobs(cfg: Config):
    jobs = []
    for si, sc in enumerate(build_scenarios(cfg)):
        for ti, tau in enumerate(cfg.delays):
            for ri, stride in enumerate(cfg.history_stride_times):
                for seed_i in range(cfg.n_seeds):
                    seed = cfg.seed0 + 1000000*(si+1) + 10000*(ti+1) + 100*(ri+1) + seed_i
                    jid = f"s{si:02d}_{safe_name(sc['scenario'])}_t{ti:02d}_tau{tau:g}_r{ri:02d}_seed{seed_i:04d}"
                    jobs.append({**sc, 'job_id':jid, 'scenario_index':si, 'tau_index':ti, 'tau':tau, 'stride_index':ri, 'stride_time':stride, 'seed_index':seed_i, 'seed':seed})
    return jobs

def partial_paths(outdir: Path, job_id: str):
    b = outdir / 'partials'
    return {k: b / k / f'{job_id}.csv' for k in ('seed','curve','delay','mis')} | {'done': b/'done'/f'{job_id}.done', 'error': b/'error'/f'{job_id}.txt'}

def analyze_job(cfg: Config, job: Dict[str, object]):
    tau = float(job['tau']); stride = float(job['stride_time']); seed = int(job['seed'])
    params = dict(job['params']); response = str(job['response'])
    E,S,I,A = simulate_sa_model(cfg, tau, seed, response, params)
    maxlag = max_lag_steps(cfg); n = len(E)-maxlag
    Ev = E[maxlag:maxlag+n]; Iv = I[maxlag:maxlag+n]
    Z0,_ = make_history_boundary(S,A,0.0,stride,maxlag,cfg.dt)
    D0 = gaussian_cmi(Iv,Ev,Z0,cfg.ridge_scale); R20 = linear_r2(Ev,Iv,Z0)
    rng = np.random.default_rng(seed+17); seg_n = len(Ev); min_shift = max(1, int(round(cfg.min_shift_frac*seg_n)))
    sur = np.empty(cfg.n_surrogates)
    for j in range(cfg.n_surrogates):
        sh = int(rng.integers(min_shift, seg_n-min_shift)) if seg_n > 2*min_shift+1 else int(rng.integers(1, seg_n))
        sur[j] = gaussian_cmi(Iv, np.roll(Ev, sh), Z0, cfg.ridge_scale)
    D0s95 = float(np.percentile(sur[np.isfinite(sur)],95)) if np.any(np.isfinite(sur)) else np.nan
    curve_rows=[]; dvals=[]; r2vals=[]
    for H in cfg.H_times:
        ZH, offs = make_history_boundary(S,A,H,stride,maxlag,cfg.dt)
        DH = gaussian_cmi(Iv,Ev,ZH,cfg.ridge_scale); R2H = linear_r2(Ev,Iv,ZH)
        dvals.append(DH); r2vals.append(R2H)
        curve_rows.append({**job, 'params_json':json.dumps(params,sort_keys=True), 'H_time':H, 'n_history_points':len(offs), 'Delta_H':DH, 'R2_H':R2H, 'history_offsets_steps':json.dumps(offs)})
    Dmin = float(np.nanmin(dvals)) if np.any(np.isfinite(dvals)) else np.nan
    Hmin = float(cfg.H_times[int(np.nanargmin(dvals))]) if np.any(np.isfinite(dvals)) else np.nan
    red = (D0-Dmin)/D0 if np.isfinite(D0) and D0>0 else np.nan
    rhoH = spearman_rank_corr(cfg.H_times, dvals)
    Hstar = {}
    for q in cfg.q_values:
        cand = [H for H,DH in zip(cfg.H_times,dvals) if H>0 and np.isfinite(DH) and np.isfinite(D0) and DH <= q*D0]
        Hstar[q] = float(min(cand)) if cand else np.nan
    h_times=(0.00,0.05,0.10,0.20,0.40,0.80); delay_rows=[]; bestD=np.inf; besth=np.nan
    for h in h_times:
        Zd, offs = make_delay_aligned_boundary(S,A,tau,h,maxlag,cfg.dt)
        Ddh = gaussian_cmi(Iv,Ev,Zd,cfg.ridge_scale)
        delay_rows.append({**job, 'params_json':json.dumps(params,sort_keys=True), 'h_time':h, 'Delta_dh':Ddh, 'delay_offsets_steps':json.dumps(offs)})
        if np.isfinite(Ddh) and Ddh < bestD: bestD=Ddh; besth=h
    d = int(round(tau/cfg.dt)); max_center = int(round(max(max(cfg.H_times),2.0*max(cfg.delays))/cfg.dt))
    centers = [int(round(x/cfg.dt)) for x in (0.20,0.80,1.60) if int(round(x/cfg.dt)) <= max_center] if d==0 else [c for c in sorted(set([0,max(0,d//2),min(max_center,2*d)])) if c != d]
    mis_rows=[]; bestM=np.inf; bestMc=np.nan; bestMh=np.nan
    for center in centers:
        for h in h_times:
            hs=int(round(h/cfg.dt)); Zm,offs=make_misaligned_boundary(S,A,center,hs,maxlag)
            Dm=gaussian_cmi(Iv,Ev,Zm,cfg.ridge_scale)
            mis_rows.append({**job, 'params_json':json.dumps(params,sort_keys=True), 'center_time':center*cfg.dt, 'h_time':h, 'Delta_misaligned':Dm, 'misaligned_offsets_steps':json.dumps(offs)})
            if np.isfinite(Dm) and Dm < bestM: bestM=Dm; bestMc=center*cfg.dt; bestMh=h
    seed_row={**job, 'params_json':json.dumps(params,sort_keys=True), 'Delta0':D0, 'Delta0_sur95':D0s95, 'instant_fail':bool(np.isfinite(D0) and np.isfinite(D0s95) and D0>D0s95), 'Delta_min':Dmin, 'H_min':Hmin, 'reduction_min':red, 'rho_H':rhoH, 'monotone_decreasing':bool(np.isfinite(rhoH) and rhoH<0), 'R2_0':R20, 'R2_max':float(np.nanmax(r2vals)) if np.any(np.isfinite(r2vals)) else np.nan, 'best_delay_delta':bestD if np.isfinite(bestD) else np.nan, 'best_delay_h':besth, 'best_misaligned_delta':bestM if np.isfinite(bestM) else np.nan, 'best_misaligned_center':bestMc, 'best_misaligned_h':bestMh}
    for q,hs in Hstar.items(): seed_row[f'H_star_q{q:.2f}']=hs
    return pd.DataFrame([seed_row]), pd.DataFrame(curve_rows), pd.DataFrame(delay_rows), pd.DataFrame(mis_rows)


def run_one_job_worker(cfg: Config, job: Dict[str, object], outdir_str: str) -> Dict[str, object]:
    """Worker-safe single-job execution. Writes unique partial files atomically."""
    outdir = Path(outdir_str)
    pp = partial_paths(outdir, job['job_id'])

    if pp['done'].exists() and pp['seed'].exists():
        return {"status": "skipped", "job_id": job["job_id"], "scenario": job["scenario"], "tau": job["tau"], "seed_index": job["seed_index"]}

    # Remove stale incomplete partials for this job only.
    for k in ('seed', 'curve', 'delay', 'mis', 'error'):
        if pp[k].exists():
            try:
                pp[k].unlink()
            except FileNotFoundError:
                pass

    try:
        seed_df, curve_df, delay_df, mis_df = analyze_job(cfg, job)
        atomic_write_csv(seed_df, pp['seed'])
        atomic_write_csv(curve_df, pp['curve'])
        atomic_write_csv(delay_df, pp['delay'])
        atomic_write_csv(mis_df, pp['mis'])
        atomic_write_text('done\n', pp['done'])
        return {"status": "done", "job_id": job["job_id"], "scenario": job["scenario"], "tau": job["tau"], "seed_index": job["seed_index"]}
    except Exception:
        err = traceback.format_exc()
        atomic_write_text(err, pp['error'])
        return {"status": "error", "job_id": job["job_id"], "scenario": job["scenario"], "tau": job["tau"], "seed_index": job["seed_index"], "error": err}


def run_jobs(cfg: Config, logger: Logger):
    outdir = Path(cfg.outdir)
    jobs = build_jobs(cfg)
    total = len(jobs)

    remaining = []
    done_before = 0
    for j in jobs:
        pp = partial_paths(outdir, j['job_id'])
        if pp['done'].exists() and pp['seed'].exists():
            done_before += 1
        else:
            remaining.append(j)

    if cfg.stop_after_jobs and cfg.stop_after_jobs > 0:
        remaining = remaining[:cfg.stop_after_jobs]

    logger.msg(f'Total jobs: {total}; completed before this run: {done_before}; remaining scheduled now: {len(remaining)}')
    logger.msg(f'Workers: {cfg.workers}')

    if not remaining:
        logger.msg('No remaining jobs. Proceeding to aggregation.')
        return

    new_done = 0
    new_error = 0
    new_skipped = 0
    tlast = time.time()

    if cfg.workers <= 1:
        for idx, job in enumerate(remaining, start=1):
            logger.msg(f"Job {idx}/{len(remaining)}: scenario={job['scenario']} tau={job['tau']} stride={job['stride_time']} seed_index={job['seed_index']}")
            result = run_one_job_worker(cfg, job, str(outdir))
            if result["status"] == "done":
                new_done += 1
            elif result["status"] == "skipped":
                new_skipped += 1
            else:
                new_error += 1
                logger.msg(f"ERROR in job {result['job_id']}")
                logger.msg(str(result.get("error", "")))

            if (new_done + new_error + new_skipped) == 1 or (new_done + new_error + new_skipped) % 10 == 0:
                completed = sum(1 for j in jobs if partial_paths(outdir, j['job_id'])['done'].exists())
                logger.msg(
                    f'Checkpoint: completed {completed}/{total}; '
                    f'new_done={new_done}; new_error={new_error}; new_skipped={new_skipped}; '
                    f'last_batch_elapsed={time.time()-tlast:.1f}s'
                )
                tlast = time.time()
        return

    # Parallel execution. Each job writes its own unique partial files, so no shared CSV is written by workers.
    max_workers = max(1, int(cfg.workers))
    logger.msg(f'Parallel execution started with max_workers={max_workers}.')

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        fut_to_job = {ex.submit(run_one_job_worker, cfg, job, str(outdir)): job for job in remaining}
        for i, fut in enumerate(concurrent.futures.as_completed(fut_to_job), start=1):
            job = fut_to_job[fut]
            try:
                result = fut.result()
            except Exception:
                new_error += 1
                logger.msg(f"FATAL worker exception scenario={job['scenario']} tau={job['tau']} seed_index={job['seed_index']}")
                logger.msg(traceback.format_exc())
                continue

            if result["status"] == "done":
                new_done += 1
            elif result["status"] == "skipped":
                new_skipped += 1
            else:
                new_error += 1
                logger.msg(f"ERROR in job {result['job_id']}")
                logger.msg(str(result.get("error", ""))[:4000])

            if i == 1 or i % 10 == 0:
                completed = sum(1 for j in jobs if partial_paths(outdir, j['job_id'])['done'].exists())
                logger.msg(
                    f'Checkpoint: completed {completed}/{total}; '
                    f'scheduled_done={i}/{len(remaining)}; '
                    f'new_done={new_done}; new_error={new_error}; new_skipped={new_skipped}; '
                    f'last_batch_elapsed={time.time()-tlast:.1f}s'
                )
                tlast = time.time()

def read_partial_dir(p: Path):
    files=sorted(p.glob('*.csv'))
    return pd.concat((pd.read_csv(f) for f in files), ignore_index=True) if files else pd.DataFrame()

def aggregate_results(cfg: Config, logger: Logger):
    outdir=Path(cfg.outdir); base=outdir/'partials'
    logger.msg('Reading partial CSVs for aggregation')
    seed=read_partial_dir(base/'seed'); curve=read_partial_dir(base/'curve'); delay=read_partial_dir(base/'delay'); mis=read_partial_dir(base/'mis')
    if seed.empty: raise RuntimeError('No completed seed partials found')
    rng=np.random.default_rng(cfg.seed0+999)
    group_cols=['scenario','kind','response','tau','stride_time']
    metrics=['Delta0','Delta0_sur95','Delta_min','reduction_min','rho_H','R2_0','R2_max','best_delay_delta','best_misaligned_delta']+[f'H_star_q{q:.2f}' for q in cfg.q_values]
    rows=[]
    for keys,g in seed.groupby(group_cols, dropna=False):
        row=dict(zip(group_cols,keys)); row['n_seeds_completed']=len(g); row['instant_fail_rate']=float(np.mean(g['instant_fail'].astype(float))); row['screening_rate']=float(np.mean((g['Delta_min']<g['Delta0']).astype(float))); row['monotone_decreasing_rate']=float(np.mean(g['monotone_decreasing'].astype(float)))
        for m in metrics:
            if m not in g: continue
            vals=g[m].to_numpy(dtype=float); finite=vals[np.isfinite(vals)]
            row[f'{m}_mean']=float(np.mean(finite)) if len(finite) else np.nan; row[f'{m}_median']=float(np.median(finite)) if len(finite) else np.nan
            lo,hi=bootstrap_ci(finite,cfg.n_boot,rng) if len(finite) else (np.nan,np.nan)
            row[f'{m}_ci95_lo']=lo; row[f'{m}_ci95_hi']=hi; row[f'{m}_defined_n']=int(len(finite))
        rows.append(row)
    agg=pd.DataFrame(rows)
    crows=[]
    if not curve.empty:
        for keys,g in curve.groupby(['scenario','kind','response','tau','stride_time','H_time'], dropna=False):
            row=dict(zip(['scenario','kind','response','tau','stride_time','H_time'], keys)); row['n']=len(g)
            for m in ('Delta_H','R2_H'):
                vals=g[m].to_numpy(dtype=float); finite=vals[np.isfinite(vals)]
                row[f'{m}_mean']=float(np.mean(finite)) if len(finite) else np.nan; row[f'{m}_sd']=float(np.std(finite,ddof=1)) if len(finite)>1 else np.nan
            crows.append(row)
    curve_agg=pd.DataFrame(crows)
    rrows=[]
    finite=seed[seed['tau']>0].copy()
    for scenario,g in finite.groupby('scenario', dropna=False):
        row={'scenario':scenario, 'kind':str(g['kind'].iloc[0]), 'response':str(g['response'].iloc[0]), 'n':len(g), 'instant_fail_rate':float(np.mean(g['instant_fail'].astype(float))), 'screening_rate':float(np.mean((g['Delta_min']<g['Delta0']).astype(float))), 'monotone_decreasing_rate':float(np.mean(g['monotone_decreasing'].astype(float))), 'rho_H_mean':float(np.nanmean(g['rho_H'].to_numpy(dtype=float)))}
        row['primary_signature_present']=bool(row['instant_fail_rate']>0.5 and row['screening_rate']>0.5 and row['monotone_decreasing_rate']>0.5 and np.isfinite(row['rho_H_mean']) and row['rho_H_mean']<0)
        rrows.append(row)
    robust=pd.DataFrame(rrows)
    outputs={'seed_level':seed,'history_curve':curve,'delay_aligned_secondary':delay,'misaligned_secondary':mis,'aggregate_by_tau':agg,'history_curve_aggregate':curve_agg,'robustness_summary':robust}
    for name,df in outputs.items(): atomic_write_csv(df,outdir/f'{name}.csv'); logger.msg(f'Wrote {outdir/name}.csv')
    write_report(cfg, outputs, logger)
    return outputs

def md_table(df, max_rows=80):
    if df.empty: return 'No rows.'
    try: return df.head(max_rows).to_markdown(index=False)
    except Exception: return df.head(max_rows).to_csv(index=False)

def write_report(cfg: Config, dfs: Dict[str,pd.DataFrame], logger: Logger):
    outdir=Path(cfg.outdir); seed=dfs['seed_level']; agg=dfs['aggregate_by_tau']; curve=dfs['history_curve_aggregate']; robust=dfs['robustness_summary']
    total=len(build_jobs(cfg)); completed=len(seed)
    lines=['# Resumable Temporally Extended Dissipative Blanket Analysis Report','',f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",'','## Completion','',f'- Completed seed-level jobs: {completed} / {total}',f'- Completion fraction: {completed/total:.3f}','','## Primary criteria','','1. Δ0 > Δ0_sur95.','2. Δ_min < Δ0.','3. ρ_H = corr_rank(H, Δ_H) < 0.','','## Robustness summary','',md_table(robust,100),'','## Baseline aggregate','']
    base=agg[agg['scenario']=='baseline_linear'].copy()
    if not base.empty:
        keep=[c for c in ['tau','stride_time','n_seeds_completed','instant_fail_rate','screening_rate','monotone_decreasing_rate','Delta0_mean','Delta0_sur95_mean','Delta_min_mean','reduction_min_mean','rho_H_mean','H_star_q0.50_mean','H_star_q0.80_mean','R2_0_mean','R2_max_mean'] if c in base]
        lines.append(md_table(base[keep].sort_values(['stride_time','tau']), 120))
    else: lines.append('No baseline rows.')
    lines += ['','## Baseline history curve','']
    bc=curve[curve['scenario']=='baseline_linear'].copy()
    if not bc.empty:
        keep=[c for c in ['tau','stride_time','H_time','Delta_H_mean','Delta_H_sd','R2_H_mean'] if c in bc]
        lines.append(md_table(bc[keep].sort_values(['stride_time','tau','H_time']), 160))
    else: lines.append('No baseline curve rows.')
    lines += ['','## Output files','','- seed_level.csv','- history_curve.csv','- delay_aligned_secondary.csv','- misaligned_secondary.csv','- aggregate_by_tau.csv','- history_curve_aggregate.csv','- robustness_summary.csv','- config.json','- run.log','- partials/']
    atomic_write_text('\n'.join(lines), outdir/'analysis_report.md'); logger.msg(f"Wrote {outdir/'analysis_report.md'}")

def make_figures(cfg: Config, logger: Logger):
    if not cfg.make_figures or plt is None: return
    outdir=Path(cfg.outdir); cp=outdir/'history_curve_aggregate.csv'; ap=outdir/'aggregate_by_tau.csv'
    if not cp.exists() or not ap.exists(): return
    curve=pd.read_csv(cp); agg=pd.read_csv(ap)
    bc=curve[curve['scenario']=='baseline_linear']
    for tau,g in bc.groupby('tau'):
        g=g.sort_values('H_time'); plt.figure(); plt.errorbar(g['H_time'],g['Delta_H_mean'],yerr=g['Delta_H_sd'],marker='o',capsize=3); plt.xlabel('Sensory history depth H'); plt.ylabel('Residual dependence ΔH'); plt.title(f'Baseline linear: τ={tau:g}'); plt.tight_layout(); path=outdir/f'fig_baseline_history_curve_tau_{tau:g}.png'; plt.savefig(path,dpi=200); plt.close(); logger.msg(f'Wrote {path}')

def parse_float_tuple(s):
    if s is None: return None
    vals=tuple(float(x.strip()) for x in s.split(',') if x.strip())
    if not vals: raise ValueError('Empty numeric list')
    return vals

def parse_args():
    p=argparse.ArgumentParser(description='Resumable dissipative blanket analysis')
    p.add_argument('--outdir', default=str(Path.home()/'Desktop'/'dissipative_blanket_resumable_results'))
    p.add_argument('--n-seeds', type=int, default=100); p.add_argument('--n-surrogates', type=int, default=1000); p.add_argument('--n-boot', type=int, default=5000)
    p.add_argument('--total-time', type=float); p.add_argument('--dt', type=float); p.add_argument('--delays'); p.add_argument('--H-times'); p.add_argument('--stride-times')
    p.add_argument('--smoke', action='store_true'); p.add_argument('--quick', action='store_true'); p.add_argument('--baseline-only', action='store_true')
    p.add_argument('--finalize-only', action='store_true'); p.add_argument('--reset', action='store_true'); p.add_argument('--stop-after-jobs', type=int, default=0); p.add_argument('--workers', type=int, default=1); p.add_argument('--no-figures', action='store_true')
    return p.parse_args()

def apply_args(cfg: Config, args):
    d=asdict(cfg); d.update(n_seeds=args.n_seeds,n_surrogates=args.n_surrogates,n_boot=args.n_boot,stop_after_jobs=args.stop_after_jobs,workers=args.workers,make_figures=not args.no_figures)
    if args.total_time is not None: d['total_time']=args.total_time
    if args.dt is not None: d['dt']=args.dt
    if args.delays is not None: d['delays']=parse_float_tuple(args.delays)
    if args.H_times is not None: d['H_times']=parse_float_tuple(args.H_times)
    if args.stride_times is not None: d['history_stride_times']=parse_float_tuple(args.stride_times)
    cfg=Config(**d)
    if args.smoke:
        d=asdict(cfg); d.update(n_seeds=4,n_surrogates=20,n_boot=100,total_time=200.0,dt=0.02,delays=(0.0,0.8,1.6),H_times=(0.0,0.05,0.1,0.2,0.4,0.8,1.6,3.2),history_stride_times=(0.1,),run_linear=True,run_tanh=False,run_controls=False,run_chi_robustness=False,run_sensitivity=False,make_figures=False); cfg=Config(**d)
    if args.quick:
        d=asdict(cfg); d.update(n_seeds=10,n_surrogates=100,n_boot=500,total_time=500.0,dt=0.02,delays=(0.0,0.2,0.8,1.6),H_times=(0.0,0.05,0.1,0.2,0.4,0.8,1.2,1.6,2.4,3.2),history_stride_times=(0.1,),run_linear=True,run_tanh=False,run_controls=True,run_chi_robustness=False,run_sensitivity=False); cfg=Config(**d)
    if args.baseline_only:
        d=asdict(cfg); d.update(run_linear=True,run_tanh=False,run_controls=False,run_chi_robustness=False,run_sensitivity=False); cfg=Config(**d)
    return cfg

def main():
    args=parse_args(); outdir=Path(args.outdir).expanduser().resolve()
    if args.reset and outdir.exists(): shutil.rmtree(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    cfg=apply_args(Config(outdir=str(outdir)), args); cfg=Config(**{**asdict(cfg),'outdir':str(outdir)})
    logger=Logger(outdir); logger.msg('Resumable dissipative blanket analysis started'); logger.msg(f'Output directory: {outdir}'); logger.msg(f'Python: {sys.version.split()[0]}'); logger.msg(f'NumPy: {np.__version__}'); logger.msg(f'Pandas: {pd.__version__}'); logger.msg(f'Config: {json.dumps(asdict(cfg), ensure_ascii=False)}')
    atomic_write_text(json.dumps(asdict(cfg),indent=2,ensure_ascii=False), outdir/'config.json')
    if args.finalize_only:
        aggregate_results(cfg,logger); make_figures(cfg,logger); logger.msg('Finalize-only completed'); return
    run_jobs(cfg,logger); aggregate_results(cfg,logger); make_figures(cfg,logger); logger.msg('Run completed. Re-running the same command skips completed jobs.')

if __name__ == '__main__': main()
