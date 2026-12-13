"""Compare against the 500 original R1 predictions exported from the pinned CSV.
Reference values were rounded to 10 decimal places; differences have at most 5e-11
reference quantization uncertainty. For an exact comparison use --r1-csv with the original file.
"""
import argparse,csv,hashlib,statistics,math
from pathlib import Path
from itertools import product
KEYS=['method','a_true','sigma','seed']
def key(r):return r['method'],float(r['a_true']),float(r['sigma']),int(r['seed'])
def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def main():
    p=argparse.ArgumentParser();p.add_argument('--runtime',type=Path,required=True);p.add_argument('--r1-csv',type=Path);p.add_argument('--rounded',type=Path,default=Path(__file__).with_name('r1_rounded_predictions.txt'));a=p.parse_args();rows=read(a.runtime/'runtime_runs.csv');methods=['adam','adam_lbfgs','spectral','spectral_trust_region'];cases=list(product([.2,.3,.5,.7,.9],[0.,.01,.03,.05,.1],range(5)))
    if a.r1_csv:
        raw=a.r1_csv.read_bytes();blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest();assert blob=='42950ce3a6c48ec1f49fb0a32b2dc63ca1a73106','Original CSV blob mismatch'
        ref={key(r):float(r['a_hat']) for r in read(a.r1_csv) if r['method'] in methods};precision='original full precision'
    else:
        ls=a.rounded.read_text().splitlines();ref={}
        for i in range(0,len(ls),2):
            v=list(map(int,ls[i+1].split()));assert len(v)==125
            ref.update({(ls[i],*c):j/1e10 for c,j in zip(cases,v)})
        precision='R1 predictions rounded to 1e-10; max reference rounding error 5e-11'
    assert len(rows)==len(ref)==500 and {key(r) for r in rows}==set(ref)
    out=[]
    for r in rows:
        k=key(r);actual=float(r['a_hat']);old=ref[k];out.append(dict(zip(KEYS,k),a_hat_R1=old,a_hat_R2=actual,absolute_difference=abs(actual-old)))
    with (a.runtime/'r1_comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    lines=['Reference: https://github.com/stmenzi/kerr-spin-inference-pinn/blob/23e62cabe9205fd2c153b398a684c3b1dec2943f/kerr_core.csv','R1 blob 42950ce3a6c48ec1f49fb0a32b2dc63ca1a73106',precision,'Comparison of predicted spin, not proof of bitwise identity of all results.']
    for m in methods:
        d=[r['absolute_difference'] for r in out if r['method']==m];lines.append(f'{m}: n={len(d)} mean_abs_diff={statistics.mean(d):.12g} max_abs_diff={max(d):.12g} count_gt_1e-6={sum(v>1e-6 for v in d)}')
    (a.runtime/'r1_comparison.txt').write_text('\n'.join(lines)+'\n');print('\n'.join(lines))
if __name__=='__main__':main()
