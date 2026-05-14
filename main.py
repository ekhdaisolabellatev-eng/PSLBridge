import os
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from configs.config import (ANNO_FILE, DEBUG, DEBUG_CLASSES, NUM_CLASSES, 
                            SAVE_DIR, DATA_PATH, DEVICE)
from src.data.dataset import WLPSLDataset
from src.data.loader import load_sequence
from src.data.preprocess import normalize, sample_frames, joint_features, bone_features
from src.models.model import EfficientSignB0, STGCNBaseline
from src.models.graph import A_joints, A_bones
from src.training.trainer import train_model
from src.evaluation.evaluator import run_kfold, run_loso
from src.evaluation.metrics import plot_cm, plot_f1, plot_loso_vs_kfold, plot_ablation
from src.utils.visualisation import (vis_dataset_stats, vis_skeleton, vis_raw_vs_normalised, 
                                     vis_temporal_motion, vis_joint_vs_bone)
from src.utils.export import export_model
from src.utils.mappings import save_class_mapping

def main():
    wall_start=time.time()
    print("\n"+"="*60)
    print("STEP 1 — Load annotations")
    print("="*60)
    with open(ANNO_FILE) as f:
        lines=f.readlines()[1:]
    all_samples=[]
    for line in lines:
        p=line.strip().split()
        if len(p)==4:
            all_samples.append({'id':p[0],'class':int(p[1]),
                                 'start':int(p[2]),'end':int(p[3])})
    if DEBUG:
        samples=[s for s in all_samples if s['class'] in DEBUG_CLASSES]
        remap={c:i for i,c in enumerate(sorted(DEBUG_CLASSES))}
        for s in samples: s['class']=remap[s['class']]
        print(f"DEBUG mode — using classes {DEBUG_CLASSES}")
    else:
        samples=all_samples
    print(f"Samples: {len(samples)}  |  Classes: {NUM_CLASSES}")
 
    print("\n"+"="*60)
    print("STEP 2 — Dataset statistics")
    print("="*60)
    vis_dataset_stats(samples, save_path=f"{SAVE_DIR}/dataset_stats.png")
 
    print("\n"+"="*60)
    print("STEP 3 — Pre-load dataset")
    print("="*60)
    dataset=WLPSLDataset(samples, DATA_PATH, augment=False)
 
    print("\n"+"="*60)
    print("STEP 4 — Visualise one sample pipeline")
    print("="*60)
    s0   = samples[0]
    raw  = load_sequence(os.path.join(DATA_PATH, s0['id']))
    norm = normalize(raw)
    samp = sample_frames(norm, random_start=False)
 
    print(f"Sample  : {s0['id']}  class={s0['class']}")
    print(f"Raw seq : {raw.shape}   range [{raw.min():.3f}, {raw.max():.3f}]")
    print(f"Norm seq: {norm.shape}  range [{norm.min():.3f}, {norm.max():.3f}]")
    print(f"Sampled : {samp.shape}")
 
    vis_skeleton(samp, frame_idx=0,
                 title=f"Skeleton — {s0['id']} (frame 0)",
                 save_path=f"{SAVE_DIR}/skeleton_frame0.png")
    vis_skeleton(samp, frame_idx=32,
                 title=f"Skeleton — {s0['id']} (frame 32, mid)",
                 save_path=f"{SAVE_DIR}/skeleton_frame32.png")
    vis_raw_vs_normalised(raw[:samp.shape[0]], norm[:samp.shape[0]],
                          save_path=f"{SAVE_DIR}/raw_vs_norm.png")
    vis_temporal_motion(samp, joint_idx=15,
                        save_path=f"{SAVE_DIR}/temporal_motion.png")
 
    jf=joint_features(samp)
    bf=bone_features(samp)
    print(f"\nJoint tensor: {jf.shape}  range [{jf.min():.3f}, {jf.max():.3f}]")
    print(f"Bone tensor : {bf.shape}  range [{bf.min():.3f}, {bf.max():.3f}]")
    vis_joint_vs_bone(jf, bf,
                      save_path=f"{SAVE_DIR}/joint_vs_bone_streams.png")
 
    fig,ax=plt.subplots(figsize=(7,6))
    sns.heatmap(A_joints.cpu().numpy(), ax=ax, cmap='Blues',
                xticklabels=False, yticklabels=False, linewidths=0)
    ax.set_title("Normalised Adjacency Matrix A (65×65 joints)")
    plt.tight_layout()
    plt.savefig(f"{SAVE_DIR}/adjacency_matrix.png",dpi=130)
    plt.show(); plt.close()
 
    print("\n"+"="*60)
    print("STEP 5 — Model architecture")
    print("="*60)
    m_eff=EfficientSignB0(NUM_CLASSES,A_joints,A_bones).to(DEVICE)
    m_bas=STGCNBaseline(NUM_CLASSES,A_joints).to(DEVICE)
    p_eff=sum(p.numel() for p in m_eff.parameters())
    p_bas=sum(p.numel() for p in m_bas.parameters())
    print(f"EfficientSign B0 params : {p_eff:,}  ({p_eff/1e6:.3f}M)")
    print(f"STGCNBaseline params    : {p_bas:,}  ({p_bas/1e6:.3f}M)")
    print(f"Param reduction         : {(1-p_eff/p_bas)*100:.1f}%")
 
    print("\n"+"="*60)
    print("STEP 6 — ST-GCN Baseline (sanity check ~52%)")
    print("="*60)
    np.random.seed(42)
    perm=np.random.permutation(len(samples))
    sp=int(0.8*len(perm))
    tv=perm[:sp].tolist(); te=perm[sp:].tolist()
    vi=tv[:int(0.1*len(tv))]; ti=tv[int(0.1*len(tv)):]
 
    bkw={'num_classes':NUM_CLASSES,'A':A_joints}
    _,base_acc,base_p,base_l,_,_ = train_model(
        STGCNBaseline,bkw,dataset,ti,vi,te,DEVICE,run_name="baseline_stgcn")
    print(f"\nBaseline test acc: {base_acc:.4f}  (paper: 0.5256)")
    plot_cm(base_l,base_p,NUM_CLASSES,"STGCNBaseline",
            f"{SAVE_DIR}/cm_baseline.png")
    plot_f1(base_l,base_p,NUM_CLASSES,"STGCNBaseline",
            f"{SAVE_DIR}/f1_baseline.png")
 
    print("\n"+"="*60)
    print("STEP 7 — K-Fold CV: Efficient-Sign B0")
    print("="*60)
    ekw={'num_classes':NUM_CLASSES,'A_joint':A_joints,'A_bone':A_bones}
    kf_mean,kf_std,kf_preds,kf_labs = run_kfold(
        dataset,samples,DEVICE,EfficientSignB0,ekw)
    plot_cm(kf_labs,kf_preds,NUM_CLASSES,"EfficientSign_B0_Kfold",
            f"{SAVE_DIR}/cm_kfold.png")
    p_k,r_k,f_k=plot_f1(kf_labs,kf_preds,NUM_CLASSES,"EfficientSign_B0",
                          f"{SAVE_DIR}/f1_kfold.png")
    print(f"\nK-Fold  mean F1: {f_k.mean():.4f}")
 
    print("\n"+"="*60)
    print("STEP 8 — LOSO Evaluation (novel contribution)")
    print("="*60)
    loso_m,loso_s,loso_accs,lo_preds,lo_labs = run_loso(
        dataset,samples,DEVICE,EfficientSignB0,ekw)
    plot_cm(lo_labs,lo_preds,NUM_CLASSES,"EfficientSign_B0_LOSO",
            f"{SAVE_DIR}/cm_loso.png")
    plot_f1(lo_labs,lo_preds,NUM_CLASSES,"LOSO",
            f"{SAVE_DIR}/f1_loso.png")
    plot_loso_vs_kfold(kf_mean,kf_std,loso_accs,
                        f"{SAVE_DIR}/kfold_vs_loso.png")
 
    print("\n"+"="*60)
    print("STEP 9 — Ablation study")
    print("="*60)
    abl={}
    _,abl['ST-GCN\nBaseline'],_,_,_,_ = train_model(
        STGCNBaseline,bkw,dataset,ti,vi,te,DEVICE,run_name="abl_base")
    _,abl['Efficient-Sign\nB0 (full)'],_,_,_,_ = train_model(
        EfficientSignB0,ekw,dataset,ti,vi,te,DEVICE,run_name="abl_full")
    plot_ablation(abl, f"{SAVE_DIR}/ablation.png")
 
    print("\n"+"="*60)
    print("STEP 10 — Export model for Android")
    print("="*60)
    ckpt=f"{SAVE_DIR}/best_kf_run1.pth"
    if os.path.exists(ckpt):
        m=EfficientSignB0(NUM_CLASSES,A_joints.cpu(),A_bones.cpu())
        m.load_state_dict(torch.load(ckpt,map_location='cpu'))
        export_model(m, f"{SAVE_DIR}/efficient_sign_b0.ptl")
    save_class_mapping(NUM_CLASSES)
 
    wall=time.time()-wall_start
    print("\n"+"="*60)
    print("FINAL SUMMARY")
    print("="*60)
    print(f"Mode              : {'DEBUG 5 classes' if DEBUG else 'FULL 52 classes'}")
    print(f"Baseline acc      : {base_acc:.4f}  (paper ~0.5256)")
    print(f"K-Fold acc        : {kf_mean:.4f} ± {kf_std:.4f}")
    print(f"LOSO acc          : {loso_m:.4f} ± {loso_s:.4f}")
    print(f"K-Fold vs LOSO gap: {kf_mean-loso_m:.4f}")
    print(f"Total wall time   : {wall/60:.1f} min")
    print(f"Outputs saved to  : {SAVE_DIR}")
    print("="*60)
 
    print("\nGenerated files:")
    if os.path.exists(SAVE_DIR):
        for f in sorted(os.listdir(SAVE_DIR)):
            sz=os.path.getsize(os.path.join(SAVE_DIR,f))
            print(f"  {f:<45}  {sz/1e3:6.1f} KB")

if __name__ == "__main__":
    main()