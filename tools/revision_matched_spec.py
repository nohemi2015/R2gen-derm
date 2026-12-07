"""Exploratory comparison at matched test specificity (Supplementary Material S6, Table S11).
For each seed, the fine-tuned classifier of the same seed is evaluated at the generator's test specificity
(sensitivity read from the test ROC curve by linear interpolation); values are averaged over seeds.
Lesion-clustered bootstrap (10,000 resamples) recomputes the generator specificity and the matched
classifier sensitivity in every resample. Also reports the validation-Youden threshold applied to test.

Usage (from the repository root): python tools/revision_matched_spec.py
Output: paper_results/revision_stats/bootstrap_10000/matched_spec_bootstrap.csv"""
import re, numpy as np, pandas as pd
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R=ROOT+'/paper_results/ham10000_desc2/'
SYN={'akiec':['akiec','actinic keratos','intraepithelial carcinoma','bowen'],'bcc':['bcc','basal cell carcinoma'],
'bkl':['bkl','benign keratosis','seborrheic keratosis','keratosis-like'],'df':['df','dermatofibroma'],'mel':['mel','melanoma'],
'nv':['nv','nevus','nevi','naevus'],'vasc':['vasc','vascular lesion','hemangioma','angioma']}
def find_class(text):
    t=' '+str(text).lower()+' '; hits=[]
    for c,ws in SYN.items():
        for w in ws:
            tail='(?![a-z])' if (len(w)<=5 and ' ' not in w) else ''
            for m in re.finditer(r'(?<![a-z]){}{}'.format(re.escape(w),tail),t): hits.append((m.start(),c))
    return min(hits)[1] if hits else None
MAL={'akiec','bcc','mel'}
NAME={'actinic keratoses and intraepithelial carcinoma':'akiec','basal cell carcinoma':'bcc','benign keratosis-like lesions':'bkl','dermatofibroma':'df','melanocytic nevi':'nv','melanoma':'mel','vascular lesions':'vasc'}
def gen(run, sub='test'):
    d=pd.read_csv(R+run+'/'+sub+'/predictions.csv'); d['y']=d['gt'].map(find_class); d['p']=d.pred.map(find_class); return d.set_index('id')
def probs(seed, sub='test'):
    d=pd.read_csv(R+f'clf_probs_s{seed}/{sub}/probs_dx.csv').set_index('id'); d.columns=[NAME[c] for c in d.columns]; return d
import pandas as pd, numpy as np
G=pd.read_csv(ROOT+'/data/splits/isic2018_test_lesion_groups.csv').set_index('id').group
OP=pd.read_csv(ROOT+'/paper_results/revision_stats/bootstrap_10000/clf_operating_point.csv')
ids=probs(0).index; grp=G.reindex(ids).values; assert not pd.isna(grp).any()
ug,inv=np.unique(grp,return_inverse=True); nL=len(ug)
y=gen('vitl_rm_mcln_s0').y.reindex(ids); ym=y.isin(MAL).values
S=[probs(s)[['akiec','bcc','mel']].sum(axis=1).values for s in range(3)]
def genm(run): 
    return [gen(f'{run}_s{s}' if '/' not in run else run.format(s)).p.reindex(ids).isin(MAL).values for s in range(3)]
def wsens_spec(pm,w):
    return (w*(pm&ym)).sum()/(w*ym).sum(), (w*(~pm&~ym)).sum()/(w*~ym).sum()
def sens_at_spec(score,w,spec):
    # weighted ROC, linear interpolation of TPR at FPR=1-spec (as sklearn roc_curve + np.interp)
    o=np.argsort(-score,kind='mergesort'); sc=score[o]; wp=(w*ym)[o]; wn=(w*~ym)[o]
    tp=np.cumsum(wp); fp=np.cumsum(wn)
    last=np.r_[sc[1:]!=sc[:-1],True]
    tpr=np.r_[0,tp[last]/tp[-1]]; fpr=np.r_[0,fp[last]/fp[-1]]
    return np.interp(1-spec,fpr,tpr)
def stats(w, gens):
    out={}
    for name,pms in gens.items():
        d=[];gs=[];cs=[];gp=[]
        for s in range(3):
            se,sp=wsens_spec(pms[s],w); c=sens_at_spec(S[s],w,sp)
            gs.append(se);gp.append(sp);cs.append(c);d.append(c-se)
        out[name+'_gen_sens']=np.mean(gs); out[name+'_gen_spec']=np.mean(gp); out[name+'_clf_sens']=np.mean(cs); out[name+'_diff']=np.mean(d)
    ls=[];lp=[]
    for s in range(3):
        se,sp=wsens_spec(S[s]>=OP.thr[s],w); ls.append(se);lp.append(sp)
    out['locked_sens']=np.mean(ls); out['locked_spec']=np.mean(lp)
    return out
gens={'default':genm('vitl_rm_mcln'),'youden':[gen(f'vitl_rm_mcln_s{s}','test_youden').p.reindex(ids).isin(MAL).values for s in range(3)],
      'basewide':genm('vitl_basewide')}
w0=np.ones(len(ids)); est=stats(w0,gens)
rng=np.random.default_rng(2026); B=10000; rows=[]
for b in range(B):
    cnt=np.bincount(rng.integers(0,nL,nL),minlength=nL); rows.append(stats(cnt[inv].astype(float),gens))
bt=pd.DataFrame(rows)
res=pd.DataFrame({'value':pd.Series(est),'lo':bt.quantile(.025),'hi':bt.quantile(.975)})
print((res*100).round(1)); res.to_csv(ROOT+'/paper_results/revision_stats/bootstrap_10000/matched_spec_bootstrap.csv')
