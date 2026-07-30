"""R6 - closed-form additive writer test, on the ACTUAL round-1 dictionaries."""
import numpy as np, scipy.io as sio, json, csv, time, hashlib, platform
t0=time.time()
AB=sio.loadmat('X3_memory_block/AB_export.mat')

def dictionary(A,B):
    r,Mc=A.shape[0],A.shape[1]
    D=np.empty((r*r,Mc),dtype=complex)
    for p in range(Mc): D[:,p]=np.outer(A[:,p],B[p,:]).ravel()
    return D

def pinv_rt(D):
    U,s,Vh=np.linalg.svd(D,full_matrices=False)
    tol=max(D.shape)*np.finfo(float).eps*s[0]
    k=int((s>tol).sum())
    return (Vh[:k].conj().T*(1/s[:k]))@U[:,:k].conj().T, k, s

def elu1(x): return np.where(x.real>0,x,np.exp(np.clip(x.real,-30,0))-1+0j)

def make_prompts(rng,r,dm,T,n,kind,Wk,Wv):
    out=[]
    for _ in range(n):
        if kind=='gaussian': Z=rng.normal(size=(T,dm))
        elif kind=='heavy_tail': Z=rng.standard_t(3,size=(T,dm))
        else:
            base=rng.normal(size=(max(1,T//4),dm)); Z=base[rng.integers(0,len(base),T)]+0.1*rng.normal(size=(T,dm))
        K=elu1(Z@Wk); V=Z@Wv
        terms=[np.outer(K[j],V[j]) for j in range(T)]
        out.append((terms,sum(terms)))
    return out

rows=[]; res={}
for r in (16,32):
    for fam,(Ak,Bk) in {'trained_AoA':(f'A_r{r}',f'B_r{r}'),'random':(f'A_r{r}_random',f'B_r{r}_random')}.items():
        A,B=AB[Ak],AB[Bk]
        D=dictionary(A,B); Dp,k,s=pinv_rt(D)
        cond=s[0]/s[k-1]
        for T in (4,16,64,256):
            for kind in ('gaussian','heavy_tail','repeated'):
                rng=np.random.default_rng(20260729+r+T+hash(kind)%1000)
                dm=4*r; Wk=rng.normal(size=(dm,r))/np.sqrt(dm); Wv=rng.normal(size=(dm,r))/np.sqrt(dm)
                P=make_prompts(rng,r,dm,T,60,kind,Wk,Wv)
                rec=[];add=[];amp=[];q8=[];we=[]
                for terms,S in P:
                    m=Dp@S.ravel()                                   # closed form, whole state
                    msum=sum(Dp@t.ravel() for t in terms)            # closed form, per-token then summed
                    Srec=(A*m)@B ; Sadd=(A*msum)@B
                    nS=np.linalg.norm(S)
                    rec.append(np.linalg.norm(Srec-S)/nS)
                    add.append(np.linalg.norm(Sadd-S)/nS)
                    amp.append(np.linalg.norm(msum)/nS)
                    # practical: 8-bit uniform quantisation of m, and 1% write error
                    sc=np.abs(msum).max()
                    mq=(np.round(msum.real/sc*127)+1j*np.round(msum.imag/sc*127))*sc/127
                    q8.append(np.linalg.norm((A*mq)@B-S)/nS)
                    mw=msum*(1+0.01*(rng.normal(size=msum.shape)+1j*rng.normal(size=msum.shape)))
                    we.append(np.linalg.norm((A*mw)@B-S)/nS)
                g=lambda a:(float(np.mean(a)),float(np.std(a)/np.sqrt(len(a))*1.96))
                rows.append(dict(experiment='R6',r=r,family=fam,context_length=T,prompt_type=kind,n_prompts=len(P),
                    dict_rank=k,dict_cond=float(cond),
                    closed_form_rel_err=g(rec)[0],closed_form_ci=g(rec)[1],
                    additive_rel_err=g(add)[0],additive_ci=g(add)[1],
                    coef_amplification=g(amp)[0],
                    quant8_rel_err=g(q8)[0],write_err1pct_rel_err=g(we)[0]))
        res[f'dict_rank_r{r}_{fam}']=k; res[f'dict_cond_r{r}_{fam}']=float(cond)

for r in (16,32):
    for fam in ('trained_AoA','random'):
        sub=[x for x in rows if x['r']==r and x['family']==fam]
        res[f'additive_err_r{r}_{fam}_mean']=float(np.mean([x['additive_rel_err'] for x in sub]))
        res[f'additive_err_r{r}_{fam}_max']=float(np.max([x['additive_rel_err'] for x in sub]))
        res[f'quant8_err_r{r}_{fam}_mean']=float(np.mean([x['quant8_rel_err'] for x in sub]))
        res[f'write1pct_err_r{r}_{fam}_mean']=float(np.mean([x['write_err1pct_rel_err'] for x in sub]))
        res[f'coef_amp_r{r}_{fam}_mean']=float(np.mean([x['coef_amplification'] for x in sub]))

with open('R6_closed_form_writer/data.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
json.dump(dict(experiment='R6_closed_form_writer',
    status='ran',
    hypothesis='A shared additive writer g(z)=D^+ vec(phi(k)v^T) exists in closed form; R2 measured a learnability failure, not a structural one.',
    falsifier='If the closed-form additive writer gives relative error comparable to R2 (0.74-0.93), the additive rule really is structurally inadequate and R2 stands.',
    config=dict(source_dictionaries='X3_memory_block/AB_export.mat',r_list=[16,32],
        families=['trained_AoA','random'],context_lengths=[4,16,64,256],
        prompt_types=['gaussian','heavy_tail','repeated'],n_prompts_per_cell=60,
        d_model='4*r',feature_map='elu1',pinv='rank-truncated, tol=max(shape)*eps*s0',seed=20260729),
    results=res,
    units={'*_rel_err':'relative Frobenius','coef_amplification':'||m||/||S||','dict_cond':'dimensionless'},
    runtime_s=time.time()-t0,
    comparison_R2={'arm_A_r16':0.738,'arm_A_r32':0.909,'arm_C_r16':0.762,'arm_C_r32':0.887},
    numpy_version=np.__version__,platform=platform.platform()),
    open('R6_closed_form_writer/summary.json','w'),indent=1)

print(f"{'r':>3} {'family':12s} {'T':>4} {'closed-form':>12} {'additive':>10} {'|m|/|S|':>9} {'8-bit':>8} {'1% write':>9}")
for x in rows:
    if x['prompt_type']!='gaussian': continue
    print(f"{x['r']:>3} {x['family']:12s} {x['context_length']:>4} {x['closed_form_rel_err']:12.3e} "
          f"{x['additive_rel_err']:10.3e} {x['coef_amplification']:9.3g} {x['quant8_rel_err']:8.4f} {x['write_err1pct_rel_err']:9.4f}")
print("\nSUMMARY vs R2 (R2 arm A: 0.738 r16 / 0.909 r32; arm C: 0.762 / 0.887)")
for r in (16,32):
    for fam in ('trained_AoA','random'):
        print(f"  r={r} {fam:12s} additive closed-form err = {res[f'additive_err_r{r}_{fam}_mean']:.3e} "
              f"(max {res[f'additive_err_r{r}_{fam}_max']:.3e})   8-bit {res[f'quant8_err_r{r}_{fam}_mean']:.4f}   "
              f"1%write {res[f'write1pct_err_r{r}_{fam}_mean']:.4f}")
