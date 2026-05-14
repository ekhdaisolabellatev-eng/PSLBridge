import torch
import numpy as np
from sklearn.model_selection import KFold
from src.training.trainer import train_model
from configs.config import K_FOLDS, N_RUNS, SAVE_DIR

def run_kfold(dataset, samples, dev, ModelClass, mkwargs,
              k=K_FOLDS, n_runs=N_RUNS):
    n   = len(samples)
    np.random.seed(42)
    idx = np.random.permutation(n)
    sp  = int(0.8*n)
    tv  = idx[:sp].tolist()
    te  = idx[sp:].tolist()
 
    all_test_accs=[]; all_preds=[]; all_labels=[]
 
    for run in range(n_runs):
        kf = KFold(n_splits=k, shuffle=True, random_state=run)
        best_run_val=0.; best_run_test=0.
        best_run_preds=[]; best_run_labels=[]
 
        for fold,(tri,vli) in enumerate(kf.split(tv)):
            ti=[tv[i] for i in tri]; vi=[tv[i] for i in vli]
            print(f"\n── K-fold Run {run+1}/{n_runs}  Fold {fold+1}/{k} "
                  f"| train={len(ti)} val={len(vi)} test={len(te)} ──")
            va,ta,preds,labs,model,_ = train_model(
                ModelClass, mkwargs, dataset, ti, vi, te, dev,
                run_name=f"kf_r{run+1}f{fold+1}")
            if va>best_run_val:
                best_run_val=va; best_run_test=ta
                best_run_preds=preds; best_run_labels=labs
                torch.save(model.state_dict(),
                           f"{SAVE_DIR}/best_kf_run{run+1}.pth")
 
        all_test_accs.append(best_run_test)
        all_preds=best_run_preds; all_labels=best_run_labels
 
    m,s=np.mean(all_test_accs),np.std(all_test_accs)
    print(f"\n{'='*55}")
    print(f"K-FOLD RESULT  :  {m:.4f} ± {s:.4f}")
    print(f"Run accs       :  {[f'{a:.3f}' for a in all_test_accs]}")
    print(f"{'='*55}")
    return m,s,all_preds,all_labels

def run_loso(dataset, samples, dev, ModelClass, mkwargs):
    signers = sorted(set(s['id'].split('_')[0] for s in samples))
    accs={}; all_preds=[]; all_labels=[]
 
    for sg in signers:
        tr=[i for i,s in enumerate(samples) if s['id'].split('_')[0]!=sg]
        te=[i for i,s in enumerate(samples) if s['id'].split('_')[0]==sg]
        val_n=max(1,int(0.1*len(tr)))
        np.random.shuffle(tr)
        vi=tr[:val_n]; ti=tr[val_n:]
 
        print(f"\n── LOSO  test={sg} ({len(te)} samples) ──")
        va,ta,preds,labs,model,_ = train_model(
            ModelClass, mkwargs, dataset, ti, vi, te, dev, run_name=f"loso_{sg}")
        accs[sg]=ta; all_preds+=preds; all_labels+=labs
        torch.save(model.state_dict(),f"{SAVE_DIR}/loso_{sg}.pth")
        print(f"  {sg} → {ta:.4f}")
 
    vals=list(accs.values())
    m,s=np.mean(vals),np.std(vals)
    print(f"\n{'='*55}")
    print("LOSO Per-Signer:")
    for k,v in accs.items(): print(f"  {k}: {v:.4f}")
    print(f"LOSO Mean      : {m:.4f} ± {s:.4f}")
    print(f"{'='*55}")
    return m,s,accs,all_preds,all_labels