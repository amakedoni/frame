"""Road detector, target encoding and the loss used in the road study."""
from dataclasses import dataclass
from hashlib import sha256
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from .research_data import LABELS, SEED

N = len(LABELS)
MEAN=np.array([136,128,128,6,6,12,10,5,5,5,5,9,9,150,122,12],np.float32)
SCALE=np.array([50,10,10,8,8,15,12,6,6,6,6,12,12,50,50,15],np.float32)
REFERENCE=np.array([[3.5,6.0],[8.0,1.6],[8.0,7.5],[3.3,2.0]],np.float32)


@dataclass(frozen=True)
class Settings:
    label: str
    size: int = 384
    grid: int = 32
    width: int = 48
    steps: int = 512
    batch: int = 64
    lr: float = .003
    kernels: str = 'fixed'
    anchors: str = 'scaled'
    rare: str = 'equal'
    augmentation: str = 'standard'
    variant: str = 'single'
    objective: str = 'smooth'
    decay: float = .001
    seed: int = SEED
    sample_limit: int = 0
    warmup: int = 28
    region: str = "cells"
    weighting: str = "uniform"
    detail: bool = False


def block(a,b,k=3,stride=1,dilation=1):
    return nn.Sequential(nn.Conv2d(a,b,k,stride=stride,padding=k//2*dilation,dilation=dilation,bias=False),
                         nn.BatchNorm2d(b),nn.ReLU())


class Residual(nn.Module):
    def __init__(self,width,dilation=1):
        super().__init__()
        self.body=nn.Sequential(block(width,width,dilation=dilation),
                                nn.Conv2d(width,width,3,padding=1,bias=False),nn.BatchNorm2d(width))
        nn.init.constant_(self.body[-1].weight,.45)

    def forward(self,x):
        return F.relu(self.body(x)+x)


def initialize_output(output):
    nn.init.normal_(output.weight, std=0.015)
    nn.init.zeros_(output.bias)
    with torch.no_grad():
        output.bias[:N].fill_(-3.1)


class Detector(nn.Module):
    """The two-scale r13 detector."""

    def __init__(self, width, channels=16):
        super().__init__()
        self.stem = nn.Sequential(block(channels, width), Residual(width), Residual(width))
        self.context = nn.Sequential(block(width, width, stride=2), Residual(width), Residual(width))
        self.fuse = block(2 * width, width, k=1)
        self.net = nn.Sequential(Residual(width), Residual(width), block(width, width))
        self.output = nn.Conv2d(width, 5 * N, kernel_size=1)
        initialize_output(self.output)

    def forward(self, features):
        main = self.stem(features)
        context = self.context(main)
        context = F.interpolate(context, size=main.shape[-2:], mode="nearest")
        combined = self.fuse(torch.cat((main, context), dim=1))
        return self.output(self.net(combined))


class _AlternativeDetector(nn.Module):
    def __init__(self,width,variant='single',channels=16):
        super().__init__()
        self.stem=nn.Sequential(block(channels,width),Residual(width),Residual(width))
        self.variant=variant
        dilation=2 if variant=='dilated' else 1
        tail=[Residual(width,dilation),Residual(width)]
        if variant=='deep':
            tail.extend([Residual(width),Residual(width)])
        self.net=nn.Sequential(*tail,block(width,width))
        if variant=='decoupled':
            self.class_head=nn.Sequential(block(width,width),nn.Conv2d(width,N,1))
            self.box_head=nn.Sequential(block(width,width),nn.Conv2d(width,4*N,1))
            with torch.no_grad():
                for output in (self.class_head[-1],self.box_head[-1]):
                    nn.init.normal_(output.weight,std=.015)
                    nn.init.zeros_(output.bias)
                self.class_head[-1].bias.fill_(-3.1)
        else:
            self.output=nn.Conv2d(width,5*N,1)
            initialize_output(self.output)

    def forward(self,x):
        x=self.stem(x)
        x=self.net(x)
        if self.variant=='decoupled':
            return torch.cat((self.class_head(x),self.box_head(x)),dim=1)
        return self.output(x)


def weight_hash(model):
    hasher=sha256()
    for name,value in model.state_dict().items():
        hasher.update(name.encode())
        hasher.update(value.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def new_r13(settings, channels):
    torch.manual_seed(settings.seed)
    return Detector(settings.width, channels)


def new_detector(settings, channels):
    if settings.variant == "pyramid":
        return new_r13(settings, channels)
    torch.manual_seed(settings.seed)
    return _AlternativeDetector(settings.width, settings.variant, channels)


def anchors_for(settings, base_rows):
    grid=settings.grid
    if settings.anchors=='scaled':
        return REFERENCE*(grid/32.)
    by_class=[[] for _ in LABELS]
    for targets in base_rows:
        for cls,x,y,u,v in targets:
            by_class[cls].append(((u-x)*grid,(v-y)*grid))
    assert all(by_class)
    return np.array([np.median(wh,axis=0) for wh in by_class],dtype=np.float32)


class Targets:
    def __init__(self,grid,anchor,region="cells"):
        self.grid,self.anchor=grid,anchor
        self.radius_scale=grid/32 if region=="relative" else 1.
        self.offset=np.maximum(anchor*.18,grid/32)

    def encode(self,boxes):
        grid=self.grid
        t=np.zeros((5*N,grid,grid),np.float32)
        for cls,x,y,u,v in boxes:
            cx,cy=(x+u)*grid*.5,(y+v)*grid*.5
            w,h=(u-x)*grid,(v-y)*grid
            lo,hi=1.05*self.radius_scale,3.2*self.radius_scale
            rx,ry=min(hi,max(lo,w*.3)),min(hi,max(lo,h*.3))
            lw,lh=math.log(w/self.anchor[cls,0]),math.log(h/self.anchor[cls,1])
            for iy in range(max(0,int(cy-ry)),min(grid,int(cy+ry)+1)):
                for ix in range(max(0,int(cx-rx)),min(grid,int(cx+rx)+1)):
                    dx,dy=cx-ix-.5,cy-iy-.5
                    d2=(dx/rx)**2+(dy/ry)**2
                    if d2<=1:
                        q=math.exp(-1.25*d2)
                        if q>t[cls,iy,ix]:
                            t[cls::N,iy,ix]=[q,dx/self.offset[cls,0],dy/self.offset[cls,1],lw,lh]
        return t

    def decode(self,p,topk=256,max_det=80,nms_iou=.45,confidence=.0005):
        grid=self.grid
        p=p.detach().cpu()
        conf=p[:,:N].sigmoid()
        scores,indices=conf.flatten(1).topk(topk)
        cls=indices//(grid*grid)
        pos=indices%(grid*grid)
        offsets=p[:,N:].reshape(len(p),4,-1).gather(2,indices[:,None,:].expand(-1,4,-1)).transpose(1,2)
        centers=torch.stack((pos%grid,pos//grid),dim=-1)+.5
        xy=(centers+offsets[:,:,:2]*torch.from_numpy(self.offset)[cls])/grid
        wh2=offsets[:,:,2:].clamp(-3,2.3).exp()*torch.from_numpy(self.anchor)[cls]/(2*grid)
        bounds=torch.cat((xy-wh2,xy+wh2),dim=-1).clamp(0,1)
        results=[]
        for b,s,c in zip(bounds,scores,cls):
            ok=(b[:,2]>b[:,0]) & (b[:,3]>b[:,1]) & (s>=confidence)
            b,s,c=b[ok],s[ok],c[ok]
            keep=batched_nms(b,s,c,nms_iou)[:max_det]
            results.append((b[keep],s[keep],c[keep]))
        return results


def box_error(predicted_boxes, target_boxes):
    difference = predicted_boxes - target_boxes
    errors = (difference * difference + 0.0025).sqrt() - 0.05
    x_error, y_error, width_error, height_error = errors.split(N, dim=1)
    return (x_error + y_error) * 0.65 + width_error + height_error


def loss_terms(logits, quality, target_score, geometry_error):
    foreground = (quality > 0).float()
    probability = logits.sigmoid()
    weight = quality + 0.7 * (1.0 - foreground) * probability * probability
    classification = weight * (F.softplus(logits) - logits * target_score)
    return classification + 0.42 * quality * geometry_error


def smooth_loss(prediction, target):
    logits, quality = prediction[:, :N], target[:, :N]
    geometry_error = box_error(prediction[:, N:], target[:, N:])
    target_score = quality * (0.20 + 0.80 * torch.exp(-0.85 * geometry_error.detach()))
    return loss_terms(logits, quality, target_score, geometry_error).sum() / (quality.sum() + 0.001)


def regress_iou(p,t,anchors,offsets):
    ax,ay=anchors
    ox,oy=offsets
    px,py=p[:,N:2*N]*ox,p[:,2*N:3*N]*oy
    tx,ty=t[:,N:2*N]*ox,t[:,2*N:3*N]*oy
    pw,ph=p[:,3*N:4*N].clamp(-3,2.3).exp()*ax,p[:,4*N:].clamp(-3,2.3).exp()*ay
    tw,th=t[:,3*N:4*N].exp()*ax,t[:,4*N:].exp()*ay
    left=torch.maximum(px-pw*.5,tx-tw*.5)
    right=torch.minimum(px+pw*.5,tx+tw*.5)
    top=torch.maximum(py-ph*.5,ty-th*.5)
    bottom=torch.minimum(py+ph*.5,ty+th*.5)
    inter=(right-left).clamp_min(0)*(bottom-top).clamp_min(0)
    iou=inter/(pw*ph+tw*th-inter+1e-6)
    cw=torch.maximum(px+pw*.5,tx+tw*.5)-torch.minimum(px-pw*.5,tx-tw*.5)
    ch=torch.maximum(py+ph*.5,ty+th*.5)-torch.minimum(py-ph*.5,ty-th*.5)
    diou=1-iou+((px-tx).square()+(py-ty).square())/(cw.square()+ch.square()+1e-6)
    return iou,diou


class Objective:
    def __init__(self,kind,transform,device,class_weights):
        self.kind=kind
        self.class_weights=None
        if class_weights is not None:
            self.class_weights=torch.as_tensor(class_weights,dtype=torch.float32).view(1,-1,1,1).to(device)
        self.anchors=[torch.from_numpy(a.copy()).view(1,-1,1,1).to(device) for a in transform.anchor.T]
        self.offsets=[torch.from_numpy(a.copy()).view(1,-1,1,1).to(device) for a in transform.offset.T]

    def __call__(self,p,t):
        if self.kind == "smooth" and self.class_weights is None:
            return smooth_loss(p, t)

        logits, q = p[:, :N], t[:, :N]
        reg = box_error(p[:, N:], t[:, N:])
        score = q * (0.20 + 0.80 * torch.exp(-0.85 * reg.detach()))
        if self.kind=='diou':
            iou,diou=regress_iou(p,t,self.anchors,self.offsets)
            score=q*(.15+.85*iou.detach())
            reg=.55*reg+.9*diou
        combined = loss_terms(logits, q, score, reg)
        if self.class_weights is None:
            return combined.sum()/(q.sum()+.001)
        return (combined*self.class_weights).sum()/((q*self.class_weights).sum()+.001)


def normalize(x):
    mean,scale=MEAN,SCALE
    if x.shape[-1]==20:
        mean=np.concatenate((MEAN,np.full(4,136,dtype=np.float32)))
        scale=np.concatenate((SCALE,np.full(4,50,dtype=np.float32)))
    return np.ascontiguousarray(((x.astype(np.float32)-mean)/scale).clip(-4,5).transpose(0,3,1,2))


class AdamW:
    def __init__(self,model,decay):
        self.items=[(p,torch.zeros_like(p),torch.zeros_like(p)) for p in model.parameters()]
        self.stepno=0
        self.decay=decay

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
            p.mul_(1.-lr*self.decay).addcdiv_(m,v.sqrt().div_(s).add_(1e-8),value=-eta)
