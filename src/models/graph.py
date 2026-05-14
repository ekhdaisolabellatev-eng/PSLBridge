import torch
import numpy as np
from configs.config import DEVICE
from src.data.skeleton import N_JOINTS, N_BONES, ALL_EDGES

def build_adj(n, edges):
    A = np.zeros((n,n), dtype=np.float32)
    for v1,v2 in edges:
        if v1<n and v2<n:
            A[v1,v2] = A[v2,v1] = 1.
    np.fill_diagonal(A, 1.)
    deg = A.sum(1)
    d   = np.where(deg>0, 1/np.sqrt(deg), 0.)
    D   = np.diag(d)
    return torch.tensor(D @ A @ D, dtype=torch.float32)
 
A_joints = build_adj(N_JOINTS, ALL_EDGES).to(DEVICE)
A_bones  = torch.eye(N_BONES,  dtype=torch.float32).to(DEVICE)