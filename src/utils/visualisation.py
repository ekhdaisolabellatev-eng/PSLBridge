import numpy as np
import matplotlib.pyplot as plt
from src.data.skeleton import (ALL_EDGES, N_JOINTS, N_BODY, LH_OFF, RH_OFF, 
                               LH_EDGES, RH_EDGES, JOINT_NAMES, N_BONES)
from configs.config import NUM_CLASSES, T_FRAMES

def vis_skeleton(seq_norm, frame_idx=0, title="MediaPipe Skeleton",
                 save_path=None):
    frame = seq_norm[frame_idx]   
    x, y  = frame[:,0], frame[:,1]
 
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
 
    ax = axes[0]
    ax.set_facecolor('#1a1a2e')
    ax.set_title("Full Skeleton (65 joints)", color='white', fontsize=10)
    for v1,v2 in ALL_EDGES:
        if v1 < N_JOINTS and v2 < N_JOINTS:
            ax.plot([x[v1],x[v2]], [y[v1],y[v2]], 'c-', lw=1, alpha=0.6)
    ax.scatter(x[:N_BODY],  y[:N_BODY],  c='yellow', s=20, zorder=5, label='Body')
    ax.scatter(x[LH_OFF:LH_OFF+21], y[LH_OFF:LH_OFF+21],
               c='lime', s=20, zorder=5, label='Left hand')
    ax.scatter(x[RH_OFF:], y[RH_OFF:], c='red', s=20, zorder=5, label='Right hand')
    ax.legend(fontsize=7, facecolor='#1a1a2e', labelcolor='white')
    ax.set_aspect('equal'); ax.invert_yaxis()
    ax.tick_params(colors='white'); ax.spines[:].set_color('white')
 
    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    ax2.set_title("Hands Close-Up", color='white', fontsize=10)
    for v1,v2 in LH_EDGES+RH_EDGES:
        ax2.plot([x[v1],x[v2]], [y[v1],y[v2]], 'c-', lw=1.5, alpha=0.7)
    ax2.scatter(x[LH_OFF:LH_OFF+21], y[LH_OFF:LH_OFF+21],
                c='lime', s=40, zorder=5)
    ax2.scatter(x[RH_OFF:], y[RH_OFF:], c='red', s=40, zorder=5)
    ax2.set_aspect('equal'); ax2.invert_yaxis()
    ax2.tick_params(colors='white'); ax2.spines[:].set_color('white')
 
    ax3 = axes[2]
    ax3.set_title("Coordinate Distribution (x & y)", color='black', fontsize=10)
    ax3.hist(x, bins=30, alpha=0.6, color='steelblue', label='x')
    ax3.hist(y, bins=30, alpha=0.6, color='tomato',    label='y')
    ax3.axvline(0, color='k', linestyle='--', lw=1)
    ax3.legend(); ax3.set_xlabel("Normalised coordinate")
    ax3.set_ylabel("Count")
 
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches='tight')
    plt.show(); plt.close(fig)

def vis_temporal_motion(seq_norm, joint_idx=15, save_path=None):
    x_traj = seq_norm[:, joint_idx, 0]
    y_traj = seq_norm[:, joint_idx, 1]
    vel    = np.sqrt(np.diff(x_traj)**2 + np.diff(y_traj)**2)
 
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=False)
    T = len(x_traj)
 
    axes[0].plot(range(T), x_traj, 'steelblue', lw=2, label='x')
    axes[0].plot(range(T), y_traj, 'tomato',    lw=2, label='y')
    axes[0].set_title(f"Joint {joint_idx} ({JOINT_NAMES[joint_idx]}) trajectory")
    axes[0].set_ylabel("Normalised coord"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
 
    axes[1].plot(range(T-1), vel, 'purple', lw=2)
    axes[1].set_title("Velocity (frame-to-frame distance)")
    axes[1].set_ylabel("Speed"); axes[1].grid(True, alpha=0.3)
 
    axes[2].imshow(seq_norm[:,:,0].T, aspect='auto', cmap='coolwarm',
                   origin='lower', interpolation='nearest')
    axes[2].set_title("X-coordinates heatmap (all 65 joints over time)")
    axes[2].set_xlabel("Frame"); axes[2].set_ylabel("Joint index")
    plt.colorbar(axes[2].images[0], ax=axes[2], fraction=0.02)
 
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches='tight')
    plt.show(); plt.close(fig)

def vis_raw_vs_normalised(raw_seq, norm_seq, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    for i, (data, lbl) in enumerate([(raw_seq, 'Raw (MediaPipe)'),
                                      (norm_seq, 'Normalised')]):
        flat = data[:,:,0].flatten()
        axes[i][0].hist(flat, bins=40, color='steelblue', alpha=0.8)
        axes[i][0].set_title(f"{lbl} — X distribution")
        axes[i][0].set_xlabel("Value")
        axes[i][0].axvline(flat.mean(), color='r', linestyle='--',
                           label=f'mean={flat.mean():.2f}')
        axes[i][0].legend()
 
        axes[i][1].imshow(data[:,:,0].T, aspect='auto', cmap='viridis',
                          origin='lower')
        axes[i][1].set_title(f"{lbl} — X heatmap over time")
        axes[i][1].set_xlabel("Frame"); axes[i][1].set_ylabel("Joint")
    plt.suptitle("Raw vs Normalised Coordinates", fontweight='bold')
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches='tight')
    plt.show(); plt.close(fig)

def vis_joint_vs_bone(joint_feat, bone_feat, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
 
    axes[0][0].imshow(joint_feat[0], aspect='auto', cmap='RdBu_r',
                      origin='lower', interpolation='nearest')
    axes[0][0].set_title("Joint stream — X coords (2,T,65)[0]")
    axes[0][0].set_xlabel("Joint index"); axes[0][0].set_ylabel("Frame")
    plt.colorbar(axes[0][0].images[0], ax=axes[0][0], fraction=0.02)
 
    axes[0][1].imshow(joint_feat[1], aspect='auto', cmap='RdBu_r',
                      origin='lower', interpolation='nearest')
    axes[0][1].set_title("Joint stream — Y coords (2,T,65)[1]")
    axes[0][1].set_xlabel("Joint index"); axes[0][1].set_ylabel("Frame")
    plt.colorbar(axes[0][1].images[0], ax=axes[0][1], fraction=0.02)
 
    axes[1][0].imshow(bone_feat[0], aspect='auto', cmap='YlOrRd',
                      origin='lower', interpolation='nearest')
    axes[1][0].set_title(f"Bone stream — Length (2,T,{N_BONES})[0]")
    axes[1][0].set_xlabel("Bone index"); axes[1][0].set_ylabel("Frame")
    plt.colorbar(axes[1][0].images[0], ax=axes[1][0], fraction=0.02)
 
    axes[1][1].imshow(bone_feat[1], aspect='auto', cmap='hsv',
                      origin='lower', interpolation='nearest')
    axes[1][1].set_title(f"Bone stream — Angle (2,T,{N_BONES})[1]")
    axes[1][1].set_xlabel("Bone index"); axes[1][1].set_ylabel("Frame")
    plt.colorbar(axes[1][1].images[0], ax=axes[1][1], fraction=0.02)
 
    plt.suptitle("Two Input Feature Streams for Efficient-Sign B0",
                 fontweight='bold', fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches='tight')
    plt.show(); plt.close(fig)

def vis_dataset_stats(samples, save_path=None):
    classes  = [s['class'] for s in samples]
    signers  = [s['id'].split('_')[0] for s in samples]
    lengths  = [s['end'] - s['start'] + 1 for s in samples]
 
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
 
    cls_counts = np.bincount(classes, minlength=NUM_CLASSES)
    axes[0].bar(range(len(cls_counts)), cls_counts, color='steelblue', edgecolor='k', lw=0.3)
    axes[0].set_title("Class Distribution (samples per sign)")
    axes[0].set_xlabel("Class index"); axes[0].set_ylabel("Count")
    axes[0].axhline(cls_counts.mean(), color='r', linestyle='--',
                    label=f'mean={cls_counts.mean():.1f}')
    axes[0].legend()
 
    from collections import Counter
    sc = Counter(signers)
    axes[1].bar(sc.keys(), sc.values(), color='orange', edgecolor='k')
    axes[1].set_title("Samples per Signer")
    axes[1].set_xlabel("Signer"); axes[1].set_ylabel("Count")
 
    axes[2].hist(lengths, bins=30, color='green', alpha=0.8, edgecolor='k')
    axes[2].axvline(T_FRAMES, color='r', linestyle='--',
                    label=f'T={T_FRAMES} (sample target)')
    axes[2].set_title("Raw Sequence Length Distribution")
    axes[2].set_xlabel("Frames"); axes[2].set_ylabel("Count")
    axes[2].legend()
 
    plt.suptitle(f"WLPSL Dataset Statistics  (n={len(samples)})",
                 fontweight='bold', fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=130, bbox_inches='tight')
    plt.show(); plt.close(fig)