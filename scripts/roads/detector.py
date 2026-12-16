"""Convolutional pavement detector, initialized from scratch on each split."""
import math
import warnings
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from road_features import LABELS, SIZE, GRID, NCHAN

MEAN=np.array([136,128,128, 6,6,12,10, 5,5,5,5, 9,9,150,122,12],np.float32)
SCALE=np.array([50,10,10, 8,8,15,12, 6,6,6,6, 12,12,50,50,15],np.float32)
# Fixed reference dimensions (in feature grid cells) for the four defect shapes.
ANCHOR=np.array([[3.5,6.0],[8.0,1.6],[8.0,7.5],[3.3,2.0]],np.float32)
OFF=np.maximum(ANCHOR*.18,1.)
N=len(LABELS)
ARCH='contrast_resnet_384_v1'


def get_gpu():
    import torch_directml as dml
    warnings.filterwarnings('error',message=r'.*fall back to run on the CPU.*')
    if not dml.is_available():
        raise RuntimeError('No DirectML GPU. CPU training is disabled.')
    name=dml.device_name(0).strip('\x00')
    if 'basic render' in name.lower() or 'warp' in name.lower():
        raise RuntimeError('Software graphics adapter not allowed')
    device=dml.device(0)
    if device.type!='privateuseone':
        raise RuntimeError('Expected hardware DirectML device')
    return device,name


def block(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.BatchNorm2d(b),nn.ReLU())


class Residual(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.body=nn.Sequential(block(width,width),nn.Conv2d(width,width,3,padding=1,bias=False),
                                nn.BatchNorm2d(width))
        nn.init.constant_(self.body[-1].weight,0.45)

    def forward(self,x):
        return F.relu(self.body(x)+x)


class Detector(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.net=nn.Sequential(block(NCHAN,width),Residual(width),Residual(width),
                               Residual(width),Residual(width),block(width,width))
        self.output=nn.Conv2d(width,5*N,1)
        nn.init.normal_(self.output.weight,std=.015)
        nn.init.zeros_(self.output.bias)
        with torch.no_grad():
            self.output.bias[:N].fill_(-3.1)
    def forward(self,x):
        return self.output(self.net(x))


def target(boxes):
    """Class-specific center neighborhoods. A cell shared by two boxes uses the closer center."""
    t=np.zeros((5*N, GRID, GRID),np.float32)
    for cls,x,y,u,v in boxes:
        cx,cy=(x+u)*GRID*.5,(y+v)*GRID*.5
        w,h=(u-x)*GRID,(v-y)*GRID
        rx,ry=min(3.2,max(1.05,w*.3)),min(3.2,max(1.05,h*.3))
        lw,lh=math.log(w/ANCHOR[cls,0]),math.log(h/ANCHOR[cls,1])
        for iy in range(max(0,int(cy-ry)),min(GRID,int(cy+ry)+1)):
            for ix in range(max(0,int(cx-rx)),min(GRID,int(cx+rx)+1)):
                dx,dy=cx-ix-.5,cy-iy-.5
                d2=(dx/rx)**2+(dy/ry)**2
                if d2>1:
                    continue
                q=math.exp(-1.25*d2)
                if q>t[cls,iy,ix]:
                    t[cls::N,iy,ix]=[q,dx/OFF[cls,0],dy/OFF[cls,1],lw,lh]
    return t


def normalize(x):
    return np.ascontiguousarray(((x.astype(np.float32)-MEAN)/SCALE).clip(-4,5).transpose(0,3,1,2))


def loss(p,t):
    logits=p[:,:N]
    q=t[:,:N]
    mask=(q>0).float()
    # Offsets and log side lengths have comparable scales, even for narrow cracks.
    diff=p[:,N:]-t[:,N:]
    ae=(diff*diff+.0025).sqrt()-.05
    reg=(ae[:,:N]+ae[:,N:2*N])*.65 + ae[:,2*N:3*N]+ae[:,3*N:]
    # A poor box should not be ranked above a geometrically accurate box.
    score=q*(.20+.80*torch.exp(-.85*reg.detach()))
    probability=logits.sigmoid()
    weight=q + .7*(1.-mask)*probability*probability
    classification=weight*(F.softplus(logits)-logits*score)
    return (classification+.42*q*reg).sum()/(q.sum()+.001)


class AdamW:
    """Use DML tensor primitives throughout, avoiding aten::lerp.Scalar_out."""
    def __init__(self,model):
        self.items=[(p,torch.zeros_like(p),torch.zeros_like(p)) for p in model.parameters()]
        self.stepno=0

    @torch.no_grad()
    def step(self,lr):
        self.stepno+=1
        b1,b2=.9,.999
        eta=lr/(1.-b1**self.stepno)
        s=math.sqrt(1.-b2**self.stepno)
        for p,m,v in self.items:
            g=p.grad
            if g is None or g.device.type!='privateuseone':
                raise RuntimeError('Missing DirectML gradient')
            m.mul_(b1).add_(g,alpha=1.-b1)
            v.mul_(b2).addcmul_(g,g,value=1.-b2)
            p.mul_(1.-lr*.001).addcdiv_(m,v.sqrt().div_(s).add_(1e-8),value=-eta)


def decode(p):
    """Decode and score on the host after GPU inference using the same top-80 limit as before."""
    p=p.detach().cpu()
    conf=p[:,:N].sigmoid()
    scores,indices=conf.flatten(1).topk(256)
    cls=indices//(GRID*GRID)
    pos=indices%(GRID*GRID)
    offsets=p[:,N:].reshape(len(p),4,-1).gather(2,indices[:,None,:].expand(-1,4,-1)).transpose(1,2)
    centers=torch.stack((pos%GRID,pos//GRID),dim=-1)+.5
    xy=(centers+offsets[:,:,:2]*torch.from_numpy(OFF)[cls])/GRID
    wh2=offsets[:,:,2:].clamp(-3,2.3).exp()*torch.from_numpy(ANCHOR)[cls]/(2*GRID)
    bounds=torch.cat((xy-wh2,xy+wh2),dim=-1).clamp(0,1)
    results=[]
    for b,s,c in zip(bounds,scores,cls):
        ok=(b[:,2]>b[:,0]) & (b[:,3]>b[:,1]) & (s>=.0005)
        b,s,c=b[ok],s[ok],c[ok]
        keep=batched_nms(b,s,c,.45)[:80]
        results.append((b[keep],s[keep],c[keep]))
    return results
