import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Subset, DataLoader
from configs.config import LR, MOMENTUM, WEIGHT_DECAY, WARMUP_EP, EPOCHS, BATCH_SIZE, SAVE_DIR

class WarmupCosine:
    def __init__(self, opt, warmup, total, base_lr):
        self.opt=opt; self.warmup=warmup; self.total=total; self.base_lr=base_lr; self.ep=0
    def step(self):
        self.ep+=1
        if self.ep<=self.warmup:
            lr = self.base_lr*self.ep/self.warmup
        else:
            p  = (self.ep-self.warmup)/(self.total-self.warmup)
            lr = self.base_lr*0.5*(1+np.cos(np.pi*p))
        for g in self.opt.param_groups: g['lr']=lr
        return lr

class TrainLogger:
    def __init__(self):
        self.tr_loss=[]; self.tr_acc=[]; self.vl_acc=[]; self.lrs=[]
        self.times=[]
 
    def log(self, tl, ta, va, lr, elapsed):
        self.tr_loss.append(tl); self.tr_acc.append(ta)
        self.vl_acc.append(va);  self.lrs.append(lr)
        self.times.append(elapsed)
 
    def plot(self, title="Training curves", save_path=None):
        eps = range(1, len(self.tr_loss)+1)
        fig, axes = plt.subplots(1,3, figsize=(15,4))
 
        axes[0].plot(eps, self.tr_loss,'b-o',ms=3,lw=1.5,label='Train loss')
        axes[0].set_title("Training Loss"); axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss"); axes[0].grid(True,alpha=0.3); axes[0].legend()
 
        axes[1].plot(eps, self.tr_acc,'g-o',ms=3,lw=1.5,label='Train acc')
        axes[1].plot(eps, self.vl_acc,'r-o',ms=3,lw=1.5,label='Val acc')
        axes[1].set_title("Accuracy"); axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy"); axes[1].grid(True,alpha=0.3); axes[1].legend()
        if self.vl_acc:
            best_ep = np.argmax(self.vl_acc)+1
            axes[1].axvline(best_ep,color='orange',linestyle='--',
                            label=f'Best ep={best_ep} ({max(self.vl_acc):.3f})')
            axes[1].legend()
 
        axes[2].plot(eps, self.lrs,'purple',lw=1.5)
        axes[2].set_title("Learning Rate (warmup+cosine)")
        axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("LR")
        axes[2].grid(True,alpha=0.3)
 
        plt.suptitle(title, fontweight='bold')
        plt.tight_layout()
        if save_path: fig.savefig(save_path,dpi=130,bbox_inches='tight')
        plt.show(); plt.close(fig)
 
    def summary(self):
        print(f"  Best val acc : {max(self.vl_acc):.4f}  @ epoch {np.argmax(self.vl_acc)+1}")
        print(f"  Final train  : {self.tr_acc[-1]:.4f}")
        print(f"  Total time   : {sum(self.times):.1f}s  "
              f"({np.mean(self.times):.1f}s/epoch)")

def train_epoch(model, loader, opt, crit, dev):
    model.train()
    tl=tc=tn=0
    for j,b,y in loader:
        j,b,y=j.to(dev),b.to(dev),y.to(dev)
        out=model(j,b); loss=crit(out,y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        tl+=loss.item()*y.size(0)
        tc+=(out.argmax(1)==y).sum().item()
        tn+=y.size(0)
    return tl/tn, tc/tn

@torch.no_grad()
def eval_epoch(model, loader, crit, dev):
    model.eval()
    tl=tc=tn=0; preds=[]; labs=[]
    for j,b,y in loader:
        j,b,y=j.to(dev),b.to(dev),y.to(dev)
        out=model(j,b); loss=crit(out,y)
        tl+=loss.item()*y.size(0)
        tc+=(out.argmax(1)==y).sum().item()
        tn+=y.size(0)
        preds.extend(out.argmax(1).cpu().tolist())
        labs.extend(y.cpu().tolist())
    return tl/tn, tc/tn, preds, labs

def train_model(ModelClass, kwargs, dataset, tr_idx, vl_idx, te_idx,
                dev, run_name="run"):
    model = ModelClass(**kwargs).to(dev)
    opt   = torch.optim.SGD(model.parameters(),lr=LR,
                             momentum=MOMENTUM,weight_decay=WEIGHT_DECAY,nesterov=True)
    sched = WarmupCosine(opt, WARMUP_EP, EPOCHS, LR)
    crit  = nn.CrossEntropyLoss()
    log   = TrainLogger()
 
    tr_set = Subset(dataset, tr_idx); tr_set.dataset.augment=True
    vl_set = Subset(dataset, vl_idx); vl_set.dataset.augment=False
    te_set = Subset(dataset, te_idx)
 
    tl = DataLoader(tr_set,BATCH_SIZE,shuffle=True, num_workers=2,pin_memory=True)
    vl = DataLoader(vl_set,BATCH_SIZE,shuffle=False,num_workers=2,pin_memory=True)
    el = DataLoader(te_set,BATCH_SIZE,shuffle=False,num_workers=2,pin_memory=True)
 
    best_acc=0.; best_state=None
 
    for ep in range(1, EPOCHS+1):
        t0=time.time()
        lr=sched.step()
        tr_l,tr_a = train_epoch(model,tl,opt,crit,dev)
        vl_l,vl_a,_,_ = eval_epoch(model,vl,crit,dev)
        elapsed=time.time()-t0
        log.log(tr_l,tr_a,vl_a,lr,elapsed)
 
        if vl_a>best_acc:
            best_acc=vl_a
            best_state={k:v.cpu().clone() for k,v in model.state_dict().items()}
 
        if ep==1 or ep%5==0 or ep==EPOCHS:
            print(f"  [{run_name}] ep={ep:3d}/{EPOCHS}  "
                  f"lr={lr:.5f}  tr_loss={tr_l:.3f}  "
                  f"tr_acc={tr_a:.3f}  val_acc={vl_a:.3f}  "
                  f"best={best_acc:.3f}  t={elapsed:.1f}s")
 
    log.plot(title=f"Training — {run_name}",
             save_path=f"{SAVE_DIR}/train_curves_{run_name}.png")
    log.summary()
 
    model.load_state_dict({k:v.to(dev) for k,v in best_state.items()})
    _,te_a,preds,labs = eval_epoch(model,el,crit,dev)
    print(f"  [{run_name}] TEST acc = {te_a:.4f}")
 
    tr_set.dataset.augment=False
    return best_acc, te_a, preds, labs, model, log