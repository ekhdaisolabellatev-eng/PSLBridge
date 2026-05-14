import torch
import torch.nn as nn
import torch.nn.functional as F
from configs.config import DROPOUT, NUM_CLASSES, DEVICE, T_FRAMES
from src.data.skeleton import N_JOINTS, N_BONES
from src.models.graph import A_joints, A_bones

class SGCN(nn.Module):
    def __init__(self, ci, co, A):
        super().__init__()
        self.register_buffer('A', A)
        self.conv = nn.Conv2d(ci, co, 1)
        self.bn   = nn.BatchNorm2d(co)
    def forward(self, x):
        x = torch.einsum('bctv,vw->bctw', x, self.A)
        return self.bn(self.conv(x))

class SandglassTC(nn.Module):
    def __init__(self, ch, k=9):
        super().__init__()
        mid = ch*2
        self.net = nn.Sequential(
            nn.Conv2d(ch, mid, 1),
            nn.Conv2d(mid, mid, (k,1), padding=(k//2,0), groups=mid),
            nn.Conv2d(mid, ch, 1),
            nn.BatchNorm2d(ch),
        )
    def forward(self, x): return self.net(x)

class STJA(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        mid = max(ch//r, 1)
        self.compress = nn.Sequential(
            nn.Conv2d(ch, mid, 1), nn.BatchNorm2d(mid), nn.Hardswish())
        self.t_fc = nn.Conv2d(mid, ch, 1)
        self.s_fc = nn.Conv2d(mid, ch, 1)
    def forward(self, x):
        t = self.compress(x.mean(3, keepdim=True))
        s = self.compress(x.mean(2, keepdim=True))
        return x * torch.sigmoid(self.t_fc(t)) * torch.sigmoid(self.s_fc(s))

class GCNBlock(nn.Module):
    def __init__(self, ci, co, A, depth=1):
        super().__init__()
        self.sgcn = SGCN(ci, co, A)
        self.tcs  = nn.ModuleList([SandglassTC(co) for _ in range(depth)])
        self.att  = STJA(co)
        self.act  = nn.SiLU()
        self.res  = nn.Sequential(nn.Conv2d(ci,co,1),
                                   nn.BatchNorm2d(co)) if ci!=co else nn.Identity()
    def forward(self, x):
        r = self.res(x)
        x = self.act(self.sgcn(x))
        for tc in self.tcs: x = self.act(tc(x))
        return self.act(self.att(x) + r)

class InitialBlock(nn.Module):
    def __init__(self, ci, co, A):
        super().__init__()
        self.sgcn = SGCN(ci, co, A)
        self.tc   = SandglassTC(co, k=9)
        self.bn   = nn.BatchNorm2d(co)
        self.act  = nn.ReLU()
    def forward(self, x):
        x = self.act(self.sgcn(x))
        return self.act(self.bn(self.tc(x)))

class EfficientSignB0(nn.Module):
    def __init__(self, num_classes, A_joint, A_bone):
        super().__init__()
        self.init_j  = InitialBlock(2, 64, A_joint)
        self.gcn_j1  = GCNBlock(64, 64, A_joint, depth=0)
        self.gcn_j2  = GCNBlock(64, 64, A_joint, depth=0)
        self.init_b  = InitialBlock(2, 64, A_bone)
        self.gcn_b1  = GCNBlock(64, 64, A_bone, depth=0)
        self.gcn_b2  = GCNBlock(64, 64, A_bone, depth=0)
        self.fusion  = nn.Sequential(nn.Conv2d(128,64,1),
                                      nn.BatchNorm2d(64), nn.SiLU())
        self.post1   = GCNBlock(64, 128, A_joint, depth=1)
        self.post2   = GCNBlock(128,128, A_joint, depth=1)
        self.pool    = nn.AdaptiveAvgPool2d((1,1))
        self.drop    = nn.Dropout(DROPOUT)
        self.fc      = nn.Conv2d(128, num_classes, 1)
 
    def forward(self, j, b):
        j = self.gcn_j2(self.gcn_j1(self.init_j(j)))
        b = self.gcn_b2(self.gcn_b1(self.init_b(b)))
        Vj,Vb = j.shape[3], b.shape[3]
        if Vb<Vj: b = F.pad(b,(0,Vj-Vb))
        elif Vj<Vb: j = F.pad(j,(0,Vb-Vj))
        x = self.post2(self.post1(self.fusion(torch.cat([j,b],1))))
        x = self.drop(self.pool(x))
        return self.fc(x).squeeze(-1).squeeze(-1)

class STGCNBaseline(nn.Module):
    def __init__(self, num_classes, A):
        super().__init__()
        self.bn0 = nn.BatchNorm1d(2*N_JOINTS)
        ch = [2,32,64,64,64,128,128,128,256,256]
        self.layers = nn.ModuleList(
            [GCNBlock(ch[i],ch[i+1],A,depth=1) for i in range(len(ch)-1)])
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.fc   = nn.Linear(256, num_classes)
    def forward(self, j, b=None):
        B,C,T,V = j.shape
        x = self.bn0(j.reshape(B,C*V,T)).reshape(B,C,T,V)
        for l in self.layers: x = l(x)
        return self.fc(self.pool(x).reshape(B,-1))

def _shape_test():
    m = EfficientSignB0(NUM_CLASSES, A_joints, A_bones).to(DEVICE)
    dj = torch.randn(2,2,T_FRAMES,N_JOINTS).to(DEVICE)
    db = torch.randn(2,2,T_FRAMES,N_BONES).to(DEVICE)
    out = m(dj,db)
    p   = sum(p.numel() for p in m.parameters())
    print(f"Model output : {out.shape}  params={p:,}")