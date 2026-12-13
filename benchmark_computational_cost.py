"""Paired runtime benchmark for ASCOM R2. Run beside original kerr_teukolsky_study.py.
Default 500 primary fits; --pilot 40. --limit-cases allows partial diagnostics only.
Output directory must not already exist. Never overwrites R1 CSVs.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse, csv, hashlib, json, math, platform, random, statistics, subprocess, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import scipy, torch
import kerr_teukolsky_study as k
from threadpoolctl import threadpool_limits, threadpool_info
METHODS=('adam','adam_lbfgs','spectral','spectral_trust_region')
COMMIT='23e62cabe9205fd2c153b398a684c3b1dec2943f'
EXPECTED_BLOB='9a18360b3ab489c97a133817c5994504f27f4983'

def git(*args):
    try: return subprocess.check_output(['git',*args],cwd=Path(k.__file__).parent,stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError): return None

def write(path,rows):
    if not rows:return
    keys=list(dict.fromkeys(key for row in rows for key in row))
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    tmp.replace(path)

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['method'],'all')].append(r);groups[(r['method'],str(r['sigma']))].append(r)
    out=[]
    for (m,s),rs in groups.items():
        ok=[r for r in rs if r['status']=='ok']; ts=[r['elapsed_s'] for r in ok]; es=[r['absolute_error'] for r in ok]; st=[r['matrix_setup_s'] for r in ok if r['matrix_setup_s'] is not None]
        if not ok:out.append(dict(method=m,sigma=s,n_attempted=len(rs),n_success=0));continue
        out.append(dict(method=m,sigma=s,n_attempted=len(rs),n_success=len(ok),mean_s=statistics.mean(ts),sd_s=statistics.stdev(ts) if len(ts)>1 else '',median_s=statistics.median(ts),q1_s=float(np.quantile(ts,.25)),q3_s=float(np.quantile(ts,.75)),MAE=statistics.mean(es),RMSE=math.sqrt(statistics.mean(e*e for e in es)),median_matrix_setup_s=statistics.median(st) if st else '',median_cold_total_s=statistics.median([r['elapsed_s']+(r['matrix_setup_s'] or 0) for r in ok]),median_spectral_objective_calls=statistics.median([r['spectral_objective_calls'] for r in ok]) if m.startswith('spectral') else ''))
    return out

def run(out,pilot,limit,offset):
    source_blob=git('hash-object','--path=kerr_teukolsky_study.py','kerr_teukolsky_study.py')
    if not pilot and source_blob!=EXPECTED_BLOB:
        raise SystemExit('Full benchmark requires the original pinned GitHub source (Git blob '+EXPECTED_BLOB+'). Clone the repository and check out '+COMMIT+' before running.')
    out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    source=Path(k.__file__)
    seeds=[0] if pilot else list(range(5));noise=[0.,.10] if pilot else k.SIGMAS
    cases=[(a,s,seed) for a in k.SPINS for s in noise for seed in seeds]
    random.Random(20261213).shuffle(cases)
    full_count=len(cases);cases=cases[offset:offset+limit] if limit else cases[offset:]
    meta=dict(pilot=pilot,partial=len(cases)!=full_count,case_offset=offset,cases=cases,source_file=source.name,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_commit_expected=COMMIT,source_git_blob=source_blob,expected_git_blob=EXPECTED_BLOB,git_head=git('rev-parse','HEAD'),git_tracked_status=git('status','--porcelain','--untracked-files=no'),source_extracted='extracted copy' in source.read_text(encoding='utf-8')[:400],python=sys.version,platform=platform.platform(),cpu_model=platform.processor(),logical_cpus=os.cpu_count(),torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,threadpools=threadpool_info(),device='CPU',dtype='float64',epochs=800,lbfgs=50,omega=.5,cache_policy='matrix cache prebuilt and timed separately for each spectral fit; eigenpair cache reset before every fit, retained within fit; synthetic data generation excluded; imports and warmup excluded',timing='perf_counter wall time; sequential fits; deterministic randomized order per paired case',seeds=seeds,noise=noise,spins=k.SPINS)
    try:
        meta['cpu_model']=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))
        meta['cpu_quota']=Path('/sys/fs/cgroup/cpu.max').read_text().strip()
        meta['cpu_affinity']=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
    except (OSError,StopIteration):pass
    (out/'environment.json').write_text(json.dumps(meta,indent=2,default=str),encoding='utf-8')
    with (out/'pip_freeze.txt').open('w',encoding='utf-8') as f:subprocess.run([sys.executable,'-m','pip','freeze'],stdout=f,check=True)
    x=np.linspace(-.9,.9,81);omega=.5;y0=k.reference(.5,x,omega,22)
    for m in METHODS:
        if m.startswith('spectral'):k.fit_spectral(x,y0,omega,'bounded' if m=='spectral' else 'trust_region')
        else:k.train(x,y0,0,omega,epochs=800,lbfgs=0 if m=='adam' else 50)
    rows=[]
    for a,s,seed in cases:
        ref=k.reference(a,x,omega,22);y=ref+np.random.default_rng(seed+int(a*1000)+int(s*10000)).normal(0,s,len(x))
        methods=list(METHODS);random.Random(f'{a}-{s}-{seed}-20261213').shuffle(methods)
        for m in methods:
            k.eigenpair.cache_clear();k.galerkin_matrices.cache_clear()
            row=dict(method=m,a_true=a,sigma=s,seed=seed,epochs=800 if not m.startswith('spectral') else '',lbfgs_max=50 if m=='adam_lbfgs' else 0,status='ok',matrix_setup_s=None,spectral_objective_calls=None)
            original=k.reference;calls=[0]
            def counted(*args,**kwargs):
                calls[0]+=1;return original(*args,**kwargs)
            try:
                if m.startswith('spectral'):
                    t=time.perf_counter();k.galerkin_matrices(22);row['matrix_setup_s']=time.perf_counter()-t;k.reference=counted
                t=time.perf_counter()
                if m.startswith('spectral'):result={'a_hat':k.fit_spectral(x,y,omega,'bounded' if m=='spectral' else 'trust_region')}
                else:result=k.train(x,y,seed,omega,epochs=800,lbfgs=0 if m=='adam' else 50)
                row['elapsed_s']=time.perf_counter()-t
                if m.startswith('spectral'):row['spectral_objective_calls']=calls[0];row['eigenpair_cache_hits']=k.eigenpair.cache_info().hits;row['eigenpair_cache_misses']=k.eigenpair.cache_info().misses
                if not all(math.isfinite(v) for v in result.values()):raise FloatingPointError('Nonfinite output')
                row.update(result,absolute_error=abs(result['a_hat']-a))
            except Exception as e:row.update(status='failed',error=repr(e))
            finally:k.reference=original
            rows.append(row);write(out/'runtime_runs.csv',rows);write(out/'runtime_summary.csv',summarize(rows))
            print(f'{len(rows)}/{len(cases)*4} {m} a={a} sigma={s} seed={seed} time={row.get("elapsed_s",0):.6f} status={row["status"]}',flush=True)
    if any(r['status']!='ok' for r in rows):raise SystemExit('One or more fits failed; see recorded rows.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--out',type=Path,default=Path('runtime_full'));p.add_argument('--limit-cases',type=int);p.add_argument('--offset',type=int,default=0);args=p.parse_args()
    with threadpool_limits(limits=1):run(args.out,args.pilot,args.limit_cases,args.offset)
