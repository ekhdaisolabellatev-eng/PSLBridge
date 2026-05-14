import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

def plot_cm(labels, preds, nc, title="", save_path=None):
    cm = confusion_matrix(labels, preds, labels=range(nc))
    fig,ax = plt.subplots(figsize=(max(8,nc//2), max(7,nc//2)))
    sns.heatmap(cm, ax=ax, cmap='Blues', fmt='d',
                xticklabels=range(nc), yticklabels=range(nc),
                linewidths=0.2, annot=(nc<=20))
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {title}")
    plt.tight_layout()
    if save_path: fig.savefig(save_path,dpi=130,bbox_inches='tight')
    plt.show(); plt.close(fig)

def plot_f1(labels, preds, nc, title="", save_path=None):
    p,r,f,_ = precision_recall_fscore_support(
        labels, preds, labels=range(nc), zero_division=0)
    fig,axes = plt.subplots(1,3,figsize=(15,4))
    for ax,vals,name,col in zip(axes,[p,r,f],
                                ['Precision','Recall','F1'],
                                ['steelblue','orange','green']):
        bars=ax.bar(range(nc),vals,color=col,alpha=0.8,edgecolor='k',lw=0.3)
        ax.axhline(vals.mean(),color='r',linestyle='--',
                   label=f'mean={vals.mean():.3f}')
        ax.set_title(f"{name} per class  ({title})")
        ax.set_xlabel("Class"); ax.set_ylabel(name)
        ax.set_ylim(0,1.05); ax.legend(); ax.grid(True,alpha=0.3)
    plt.tight_layout()
    if save_path: fig.savefig(save_path,dpi=130,bbox_inches='tight')
    plt.show(); plt.close(fig)
    return p,r,f

def plot_loso_vs_kfold(kf_mean, kf_std, loso_accs, save_path=None):
    sig=list(loso_accs.keys()); vals=list(loso_accs.values())
    loso_mean=np.mean(vals); loso_std=np.std(vals)
    fig,axes=plt.subplots(1,2,figsize=(14,5))
 
    colours=['#3498db']*len(sig)
    axes[0].bar(sig, vals, color=colours, edgecolor='k', lw=0.5)
    axes[0].axhline(loso_mean,color='green',linestyle='--',lw=2,
                    label=f'LOSO mean={loso_mean:.3f}±{loso_std:.3f}')
    axes[0].axhline(kf_mean, color='red',  linestyle='--',lw=2,
                    label=f'K-fold mean={kf_mean:.3f}±{kf_std:.3f}')
    axes[0].set_title("LOSO Per-Signer vs K-Fold Mean")
    axes[0].set_ylabel("Accuracy"); axes[0].set_ylim(0,1)
    axes[0].legend(fontsize=9); axes[0].grid(True,alpha=0.3)
 
    gap=kf_mean-loso_mean
    ax2=axes[1]
    categories=['K-Fold\n(optimistic)','LOSO\n(realistic)']
    heights=[kf_mean, loso_mean]
    errs=[kf_std, loso_std]
    bars=ax2.bar(categories,heights,color=['#e74c3c','#2ecc71'],
                  yerr=errs,capsize=8,edgecolor='k',lw=0.8)
    ax2.set_ylim(0,1); ax2.set_ylabel("Accuracy")
    ax2.set_title(f"K-Fold vs LOSO  (gap = {gap:.3f})")
    ax2.grid(True,alpha=0.3)
    for bar,h in zip(bars,heights):
        ax2.text(bar.get_x()+bar.get_width()/2, h+0.02,
                 f'{h:.3f}', ha='center', fontsize=11, fontweight='bold')
    ax2.annotate('', xy=(1,loso_mean), xytext=(0,kf_mean),
                 arrowprops=dict(arrowstyle='<->',color='navy',lw=2))
    ax2.text(0.5,(kf_mean+loso_mean)/2,f'gap={gap:.3f}',
             ha='center',va='center',fontsize=10,color='navy',
             transform=ax2.get_yaxis_transform())
 
    plt.suptitle("Novel Contribution: K-Fold vs LOSO Accuracy",
                 fontweight='bold',fontsize=13)
    plt.tight_layout()
    if save_path: fig.savefig(save_path,dpi=130,bbox_inches='tight')
    plt.show(); plt.close(fig)

def plot_ablation(results, save_path=None):
    names=list(results.keys()); accs=list(results.values())
    colours=['#95a5a6','#3498db','#e67e22','#2ecc71'][:len(names)]
    fig,ax=plt.subplots(figsize=(9,5))
    bars=ax.bar(names,accs,color=colours,edgecolor='k',lw=0.8)
    ax.set_ylabel("Test Accuracy"); ax.set_ylim(0,1)
    ax.set_title("Ablation Study — Component Contribution")
    ax.grid(True,alpha=0.3,axis='y')
    for bar,h in zip(bars,accs):
        ax.text(bar.get_x()+bar.get_width()/2, h+0.01,
                f'{h:.3f}',ha='center',fontweight='bold')
    plt.xticks(rotation=15,ha='right')
    plt.tight_layout()
    if save_path: fig.savefig(save_path,dpi=130,bbox_inches='tight')
    plt.show(); plt.close(fig)