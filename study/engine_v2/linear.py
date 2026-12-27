"""Tile-local BF16 dequantization. No whole dequantized parameter or external GEMM workspace."""
from .quant import GROUP
import numpy as np
import torch
from torch import nn
import triton
import triton.language as tl

TILE = (1, 512, 4)
assert GROUP == 128


@triton.jit
def _tile(Q,S,n,k0,K:tl.constexpr,B:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    j=k0+tl.arange(0,BK)
    z=tl.load(Q+n[:,None]*K+j[None,:]).to(tl.float32)
    g=k0//128+tl.arange(0,BK//128)
    scale=tl.load(S+n[:,None]*(K//128)+g[None,:]).to(tl.float32)
    return tl.reshape(tl.reshape(z,(BN,BK//128,128))*scale[:,:,None],(BN,BK)).to(tl.bfloat16)
@triton.jit
def _vector(X,Q,S,Y,K:tl.constexpr,B:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr):
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    accum=tl.full((BN,BK),0.,tl.float32)
    for k in range(0,K,BK):
        x=tl.load(X+k+tl.arange(0,BK)).to(tl.float32)
        w=_tile(Q,S,n,k,K,B,BN,BK)
        accum+=w.to(tl.float32)*x[None,:]
    tl.store(Y+n,tl.sum(accum,axis=1).to(tl.bfloat16))

@triton.jit
def _matrix(X,Q,S,Y,M,N,K:tl.constexpr,B:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr):
    # BK=128 also covers exactly one packed group per row.
    n=tl.program_id(0)*BN+tl.arange(0,BN)
    m=tl.program_id(1)*BM+tl.arange(0,BM)
    accum=tl.full((BM,BN),0.,tl.float32)
    for k in range(0,K,128):
        x=tl.load(X+m[:,None]*K+k+tl.arange(0,128)[None,:],mask=m[:,None]<M,other=0.)
        w=_tile(Q,S,n,k,K,B,BN,128)
        accum=tl.dot(x,tl.trans(w),accum)
    tl.store(Y+m[:,None]*N+n[None,:],accum.to(tl.bfloat16),mask=m[:,None]<M)

class PackedLinear(nn.Module):
    def __init__(self,n,k,b,device="cuda:0"):
        super().__init__()
        assert b==8 and n in (512,2048,4096,6144,8192,9216) and k in (512,2048,4096,6144)
        self.in_features=k
        self.out_features=n
        self.bits=b
        self.bias=None
        self.register_buffer("code",torch.empty((n,k),dtype=torch.int8,device=device))
        self.register_buffer("scale",torch.empty((n,k//128),dtype=torch.float16,device=device))
        self.register_buffer("_prototype",torch.empty(0,dtype=torch.bfloat16,device=device),persistent=False)
        self.filled=False
    @property
    def weight(self):
        # The frozen tower uses weight.dtype and weight.new_zeros to construct BF16 KV caches.
        return self._prototype
    def install(self,p,s):
        assert not self.filled and np.isfinite(s).all() and s.min()>0 and p.min()>=-127
        for to,src in ((self.code,p),(self.scale,s)):
            a=torch.from_numpy(src)
            assert a.shape==to.shape and a.dtype==to.dtype and a.is_contiguous()
            to.copy_(a)
        self.filled=True
        return self
    def nbytes(self):return self.code.nbytes+self.scale.nbytes
    def apply_kernel(self,x,bn=1,bk=512,warps=4):
        k=self.in_features
        n=self.out_features
        assert self.filled and x.dtype==torch.bfloat16 and x.device==self.code.device==self.scale.device
        assert x.ndim in (2,3) and x.shape[-1]==k and x.numel()%k==0
        m=x.numel()//k
        assert 1<=m<=32
        x=x.contiguous()
        y=torch.empty((*x.shape[:-1],n),dtype=torch.bfloat16,device=x.device)
        if m==1:
            assert n%bn==k%bk==0 and bk%128==0
            _vector[(n//bn,)](x,self.code,self.scale,y,k,self.bits,bn,bk,num_warps=warps,num_stages=1)
        else:
            bm=32 if m>16 else 16
            _matrix[(n//64,triton.cdiv(m,bm))](x,self.code,self.scale,y,m,n,k,self.bits,bm,64,num_warps=4,num_stages=3)
        return y
    def forward(self,x):return self.apply_kernel(x,*TILE)
