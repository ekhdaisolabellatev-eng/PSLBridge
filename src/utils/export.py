import os
import torch
from configs.config import T_FRAMES
from src.data.skeleton import N_JOINTS, N_BONES

def export_model(model, save_path):
    model.eval().cpu()
    dj=torch.randn(1,2,T_FRAMES,N_JOINTS)
    db=torch.randn(1,2,T_FRAMES,N_BONES)
    try:
        traced=torch.jit.trace(model,(dj,db))
        from torch.utils.mobile_optimizer import optimize_for_mobile
        opt=optimize_for_mobile(traced)
        opt._save_for_lite_interpreter(save_path)
    except Exception as e:
        print(f"Mobile export note: {e}")
        traced=torch.jit.trace(model,(dj,db))
        traced.save(save_path.replace('.ptl','.pt'))
    sz=os.path.getsize(save_path.replace('.ptl','.pt')
                        if not os.path.exists(save_path) else save_path)/1e6
    print(f"Saved: {save_path}  ({sz:.2f} MB)")