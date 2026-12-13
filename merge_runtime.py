"""Merge four disjoint CPU-affined benchmark batches without hiding their concurrency."""
import argparse,csv,json,math,hashlib,statistics,random,shutil
from pathlib import Path
from collections import defaultdict
from itertools import product
import numpy as np
METHODS=('adam','adam_lbfgs','spectral','spectral_trust_region')
SPINS=[.2,.3,.5,.7,.9];NOISE=[0.,.01,.03,.05,.1];SEEDS=list(range(5))
BLOB='9a18360b3ab489c97a133817c5994504f27f4983'
def rows_at(path):
    with path.open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def key(r):return r['method'],float(r['a_true']),float(r['sigma']),int(r['seed'])
def summarize(rows):
    out=[]
    for m in METHODS:
        for s in ['all',*NOISE]:
            rs=[r for r in rows if r['method']==m and (s=='all' or float(r['sigma'])==s)]
            t=[float(r['elapsed_s']) for r in rs];e=[float(r['absolute_error']) for r in rs];c=[float(r['elapsed_s'])+float(r['matrix_setup_s'] or 0) for r in rs];setup=[float(r['matrix_setup_s']) for r in rs if r['matrix_setup_s']];calls=[int(r['spectral_objective_calls']) for r in rs if r['spectral_objective_calls']]
            out.append(dict(method=m,sigma=s,n_attempted=len(rs),n_success=len(rs),mean_s=statistics.mean(t),sd_s=statistics.stdev(t),median_s=statistics.median(t),q1_s=float(np.quantile(t,.25)),q3_s=float(np.quantile(t,.75)),MAE=statistics.mean(e),RMSE=math.sqrt(statistics.mean(v*v for v in e)),median_matrix_setup_s=statistics.median(setup) if setup else '',median_cold_total_s=statistics.median(c),median_spectral_objective_calls=statistics.median(calls) if calls else ''))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('runtime_full'));a=p.parse_args();rows=[];metas=[]
    source=a.root/'kerr_teukolsky_study.py';b=source.read_bytes();assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==BLOB,'source Git blob mismatch'
    expected_cases=list(product(SPINS,NOISE,SEEDS));random.Random(20261213).shuffle(expected_cases)
    for i,(offset,n) in enumerate([(0,32),(32,31),(63,31),(94,31)]):
        d=a.root/f'batch_{i}';meta=json.loads((d/'environment.json').read_text());rr=rows_at(d/'runtime_runs.csv');assert len(rr)==n*4,(i,len(rr));assert meta['source_git_blob']==BLOB and meta['source_sha256']==hashlib.sha256(b).hexdigest();assert meta['cpu_affinity']==[i],meta.get('cpu_affinity');assert meta['case_offset']==offset and meta['epochs']==800 and meta['lbfgs']==50 and meta['omega']==.5
        assert meta['cases']==[list(v) for v in expected_cases[offset:offset+n]],'batch cases mismatch'
        assert {key(r) for r in rr}=={(m,*c) for c in expected_cases[offset:offset+n] for m in METHODS}
        for r in rr:
            assert r['status']=='ok',r
            assert all(math.isfinite(float(r[k])) for k in ['a_hat','absolute_error','elapsed_s'])
            assert float(r['elapsed_s'])>0 and .001<=float(r['a_hat'])<=.99
            assert abs(float(r['absolute_error'])-abs(float(r['a_hat'])-float(r['a_true'])))<1e-14
            if r['method'].startswith('spectral'):
                assert float(r['matrix_setup_s'])>0 and int(r['spectral_objective_calls'])>0
            else:
                assert int(r['epochs'])==800 and int(r['lbfgs_max'])==(50 if r['method']=='adam_lbfgs' else 0)
            r['batch']=i;r['cpu_core']=i
        rows+=rr;metas.append(meta)
    expected={(m,a,s,seed) for m in METHODS for a in SPINS for s in NOISE for seed in SEEDS};assert len(rows)==len(expected)==500 and {key(r) for r in rows}==expected
    for k in ['cpu_model','python','torch','numpy','scipy','source_sha256','cpu_quota']:
        assert len({str(m[k]) for m in metas})==1,k
    a.out.mkdir(exist_ok=False,parents=True);write(a.out/'runtime_runs.csv',rows);write(a.out/'runtime_summary.csv',summarize(rows));meta=dict(metas[0]);meta.update(pilot=False,partial=False,cases=[list(v) for v in expected_cases],cpu_affinity=[0,1,2,3],parallel_batches=4,timing='Wall-clock perf_counter; four concurrently launched independent single-threaded CPU-affined batches; sequential fits and randomized method order within each case; startup and warm-up excluded; resource contention may affect timings',batch_layout=[{'cpu_core':i,'case_offset':m['case_offset'],'n_cases':len(m['cases'])} for i,m in enumerate(metas)],source_checkout=False,source_provenance='Full source reconstructed from pinned GitHub connector content and verified byte-for-byte by matching Git blob SHA-1; no direct git clone was possible.');(a.out/'environment.json').write_text(json.dumps(meta,indent=2));(a.out/'environment_batches.json').write_text(json.dumps(metas,indent=2));
    shutil.copyfile(a.root/'batch_0'/'pip_freeze.txt',a.out/'pip_freeze.txt')
    print('Verified 500 unique successful fits and 4 batch environments')
if __name__=='__main__':main()
