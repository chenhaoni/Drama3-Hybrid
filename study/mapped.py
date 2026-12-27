"""Mapped, immutable FP8 banks for one sequential decode stream on CUDA device 0.

The four tables retain their original tensor formats. Only the device aliases
returned by CUDA, or live on-device tensor addresses, enter the address table.
The owning context must outlive all graphs using it. Never serialize addresses.
"""
from lab.env import verify
from lab.plan import BANK, EXPERT, GIB
from lab.compact import FIELDS
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import ctypes as C
from pathlib import Path
import psutil
import torch
import triton
import triton.language as tl
from fish_speech.models.text2semantic.fish_omni import fp8_moe

FIELD_BYTES=(2097152,512,1048576,256)
TOP=8


@triton.jit
def _gather8(ids,table,w13,s13,w2,s2, BLOCK:tl.constexpr):
    # All stores are in top-k order. CPU and CUDA sources share the same LUT.
    tile=tl.program_id(0)
    slot=tl.program_id(1)
    index=tl.load(ids+slot).to(tl.int32)
    addr=table+index*4
    if tile<262144//BLOCK:
        src=tl.load(addr).to(tl.pointer_type(tl.int64))
        off=tile*BLOCK+tl.arange(0,BLOCK)
        data=tl.load(tl.multiple_of(src, 2)+off,cache_modifier=".cg")
        tl.store(w13+slot*262144+off,data)
    elif tile<393216//BLOCK:
        src=tl.load(addr+2).to(tl.pointer_type(tl.int64))
        off=(tile-262144//BLOCK)*BLOCK+tl.arange(0,BLOCK)
        data=tl.load(tl.multiple_of(src, 2)+off,cache_modifier=".cg")
        tl.store(w2+slot*131072+off,data)
    else:
        gate=tl.load(addr+1).to(tl.pointer_type(tl.int64))
        down=tl.load(addr+3).to(tl.pointer_type(tl.int64))
        g=tl.arange(0,64)
        d=tl.arange(0,32)
        tl.store(s13+slot*64+g,tl.load(gate+g))
        tl.store(s2+slot*32+d,tl.load(down+d))


class CudaPins:
    """Register existing CPU weight storage without copying multi-GiB banks."""
    def __init__(self):
        if torch.cuda.current_device()!=0:
            raise RuntimeError("Single CUDA device 0 only")
        dll=Path(torch.__file__).resolve().parent/"lib"/"cudart64_12.dll"
        self.lib=C.WinDLL(str(dll))
        api=self.lib
        api.cudaHostRegister.argtypes=[C.c_void_p,C.c_size_t,C.c_uint]
        api.cudaHostUnregister.argtypes=[C.c_void_p]
        api.cudaHostGetDevicePointer.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_uint]
        api.cudaGetErrorString.argtypes=[C.c_int]
        api.cudaGetErrorString.restype=C.c_char_p
        self.registered=[]
        self.hold=[]
        self.mapped_bytes=0

    def check(self,code,op):
        if code:
            reason=self.lib.cudaGetErrorString(code)
            self.lib.cudaGetLastError()
            raise RuntimeError(f"{op} failed with {code}: {reason!r}")

    def address(self,t):
        if not t.is_contiguous() or t.data_ptr()%16:
            raise ValueError("Unaligned or non-contiguous expert storage")
        if t.is_cuda:
            if t.device.index!=0:
                raise ValueError("Different CUDA device")
            self.hold.append(t)
            return t.data_ptr()
        if t.device.type!="cpu" or not t.nbytes:
            raise ValueError("Expected a non-empty CPU tensor")
        if not t.is_pinned():
            if t.nbytes < 1024*1024:
                # Small scale tensors may share heap pages with other allocations.
                t=t.pin_memory()
            else:
                self.check(self.lib.cudaHostRegister(t.data_ptr(),t.nbytes,2),"cudaHostRegister")
                self.registered.append(t)
        self.hold.append(t)
        alias=C.c_void_p()
        self.check(self.lib.cudaHostGetDevicePointer(C.byref(alias),t.data_ptr(),0),"cudaHostGetDevicePointer")
        if not alias.value or alias.value%16:
            raise ValueError("Invalid mapped pointer")
        self.mapped_bytes+=t.nbytes
        return alias.value

    def table(self,bank):
        table=torch.empty((BANK,4),dtype=torch.int64,device="cpu")
        hot=getattr(bank,"hot",{})
        if hot:
            if not hasattr(bank,"cold_index"):
                raise ValueError("Need disjoint CPU/GPU storage")
            rows=bank.rows
        else:
            rows=[(False,i) for i in range(BANK)]
        for field,(key,n) in enumerate(zip(FIELDS,FIELD_BYTES,strict=True)):
            bases=[]
            tensors=[getattr(bank,key)]+([hot[key]] if hot else [])
            for t in tensors:
                if t[0].nbytes!=n or t.nbytes!=len(t)*n:
                    raise ValueError(f"{key} layout changed")
                bases.append(self.address(t))
            if any(j<0 or j>=len(tensors[gpu]) for gpu,j in rows):
                raise ValueError("Invalid row index")
            table[:,field]=torch.tensor([bases[gpu]+j*n for gpu,j in rows],dtype=torch.int64,device="cpu")
        return table.cuda()

    def close(self):
        torch.cuda.synchronize()
        errors=[]
        while self.registered:
            x=self.registered.pop()
            rc=self.lib.cudaHostUnregister(x.data_ptr())
            if rc:
                errors.append(rc)
        self.hold.clear()
        if errors:
            self.check(errors[0],"cudaHostUnregister")


class Scratch:
    """One decode scratch area, shared in stream order across layers."""
    def __init__(self,block=128):
        if block not in (128,256,512,1024,2048):
            raise ValueError(block)
        self.block=block
        self.buffer=torch.empty(TOP*EXPERT,dtype=torch.uint8,device="cuda:0")
        chunks=self.buffer.split([TOP*k for k in FIELD_BYTES])
        self.raw=[a.view(torch.int64) for a in chunks]
        shapes=((8,1024,2048),(8,8,16),(8,2048,512),(8,16,4))
        dtypes=(torch.float8_e4m3fn,torch.float32)*2
        self.staged=tuple(a.view(t).view(*shape) for a,t,shape in zip(chunks,dtypes,shapes,strict=True))
        self.fixed=torch.arange(8,dtype=torch.int32,device="cuda:0").view(1,8)

    def gather(self,ids,table):
        if ids.shape!=(1,8) or not ids.is_contiguous() or ids.dtype!=torch.int64 or ids.device!=table.device:
            raise ValueError("Only contiguous single-row topk indices from this GPU")
        _gather8[(393216//self.block+1,8)](ids,table,*self.raw,BLOCK=self.block,num_warps=4)
        return self.staged


class Mapped:
    def __init__(self,model,block=128):
        verify()
        if not model.slot_plan["split_storage"]:
            raise ValueError("This adapter requires split storage")
        self.model=model
        self.pins=CudaPins()
        self.scratch=Scratch(block)
        self.tables={}

    def __enter__(self):
        try:
            if psutil.virtual_memory().available<8*GIB:
                raise RuntimeError("Insufficient system memory to register the loaded expert banks safely")
            for layer in self.model.backbone.model.layers:
                bank=layer.mlp.experts
                if not bank.w13_weight.is_cuda:
                    self.tables[bank]=self.pins.table(bank)
            if self.pins.mapped_bytes!=self.model.slot_plan["actual_cpu_expert_bytes"]:
                raise RuntimeError("Host bank size mismatch")
            torch.cuda.synchronize()
            return self
        except BaseException:
            self.pins.close()
            raise

    def __exit__(self,*args):
        self.pins.close()

    def forward(self,original,table):
        def one(x,ids,weights):
            if x.shape[0]!=1:
                return original(x,ids,weights)
            staged=self.scratch.gather(ids,table)
            return fp8_moe.fp8_moe_forward(x,self.scratch.fixed,weights,*staged)
        return one

    @contextmanager
    def routing(self):
        with ExitStack() as stack:
            for e,table in self.tables.items():
                stack.enter_context(patch.object(e,"forward",self.forward(e.forward,table)))
            yield
