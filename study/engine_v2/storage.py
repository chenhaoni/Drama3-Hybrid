"""Windows A (OS cache) or B2 (unbuffered, bounded LRU) backing. No prefetch."""
from contextlib import ExitStack
from collections import OrderedDict
import ctypes as C
import mmap
import os
from time import perf_counter_ns as now
import hashlib

from .cache import stamp
from .layout import PACK_SIZE, STRIDE, PAGE
from lab.plan import EXPERT
import numpy as np
from study.mapped import CudaPins, torch

K = C.WinDLL("kernel32", use_last_error=True)
D, B, P, L, Z = C.c_uint32, C.c_int32, C.c_void_p, C.c_int64, C.c_size_t
PD = C.POINTER(D)


def api(name, out, *args):
    f = getattr(K, name)
    f.restype, f.argtypes = out, list(args)
    return f


def check(ok):
    if not ok:
        raise C.WinError(C.get_last_error())
    return ok


close = api("CloseHandle", B, P)
storage=api("GetFileInformationByHandleEx",B,P,D,P,D)
open_file=api("CreateFileW",P,C.c_wchar_p,D,D,P,D,D,P)
seek=api("SetFilePointerEx",B,P,L,P,D)
readfile=api("ReadFile",B,P,P,D,PD,P)
virtual=api("VirtualAlloc",P,P,Z,D,D)
release=api("VirtualFree",B,P,Z,D)
class Arena:
    def __init__(self,size):self.size=size
    def __enter__(self):
        self.base=check(virtual(None,self.size,0x3000,4))
        assert not self.base%65536
        return self
    def __exit__(self,*args):
        check(release(self.base,0,0x8000))
        self.base=0

class Direct:
    def __init__(self, path):
        self.path=path
        self.handle=None
        self.n=D()
    def __enter__(self):
        h=open_file(str(self.path),0x80000000,1,None,3,0x20000000|0x80,None)
        if not h or h==P(-1).value:raise C.WinError(C.get_last_error())
        self.handle=h
        try:
            s=(D*7)()
            check(storage(h,16,C.byref(s),C.sizeof(s)))
            a=D()
            check(storage(h,17,C.byref(a),4))
            self.info=dict(zip(("logical","atomic","performance","effective","flags","sector_offset","partition_offset"),s,strict=True))
            self.info["device_alignment"]=a.value+1
            self.align=max(PAGE,s[0],s[1],s[2],s[3],a.value+1)
            assert self.align<=65536 and (self.align&(self.align-1))==0
            assert STRIDE%s[0]==0 and PACK_SIZE%self.align==0
            self.pitch=(STRIDE+self.align-1)//self.align*self.align
            self.info.update(align=self.align,pitch=self.pitch,access="read",flags_open=0x20000080)
            return self
        except BaseException:
            self.__exit__()
            raise
    def into(self,offset,ptr,length=STRIDE):
        assert self.handle and not ptr%self.align and 0<=offset<=PACK_SIZE-length
        assert not offset%self.info["logical"] and not length%self.info["logical"]
        check(seek(self.handle,offset,None,0))
        check(readfile(self.handle,ptr,length,C.byref(self.n),None))
        if self.n.value!=length:raise IOError("Short unbuffered read")
    def __exit__(self,*args):
        check(close(self.handle))
        self.handle=None



class Storage:
    """No lookahead. A cache entry persists across requests once inference starts."""
    def __init__(self,path,plan):
        self.path=path
        mode,warm,g=plan.mode,plan.warm_slots,plan.cache_budget
        self.mode=mode
        self.device=None
        self.aligned=mode=="B2"
        self.pitch=EXPERT
        self.align=16
        self.cache=OrderedDict()
        self.stack=ExitStack()
        assert bool(g)==(mode=="B2")
        self.warm=warm
        self.budget=g
        self.limit=plan.lru_slots
        self.size=self.limit*STRIDE
        if g:assert self.size+warm*STRIDE<=self.budget<self.size+(warm+1)*STRIDE and self.limit>0
    def __enter__(self):
        try:
            if self.aligned:
                self.device=self.stack.enter_context(Direct(self.path))
                self.align=self.device.align
                self.pitch=self.device.pitch
            if self.limit:self.area=self.stack.enter_context(Arena(self.size))
            return self
        except BaseException:
            self.stack.close()
            raise
    def info(self):
        return dict(mode=self.mode,pitch=self.pitch,align=self.align,row_bytes=STRIDE if self.device else EXPERT,
                    direct=self.device.info if self.device else None,capacity=self.limit,cache_bytes=self.size,
                    budget=self.budget,expert_bytes=self.warm*STRIDE+self.size)
    def __exit__(self,*args):
        self.cache.clear()
        self.stack.close()
    def fetch(self,r,offset,j,data):
        if not self.device:
            start=now()
            fp=r.view.file
            fp.seek(offset)
            part=r.window[j*EXPERT:(j+1)*EXPERT]
            if fp.readinto(part)!=EXPERT:raise IOError("Short buffered read")
            data["read_ns"]+=now()-start
            data["reads"]+=1
            return
        dest=r.cpu[j]
        if self.limit:
            slot=self.cache.get(offset)
            if slot is not None:
                self.cache.move_to_end(offset)
                start=now()
                C.memmove(dest,self.area.base+slot*STRIDE,STRIDE)
                data["copy_ns"]+=now()-start
                data["hits"]+=1
                data["copies"]+=1
                return
        start=now()
        self.device.into(offset,dest)
        data["read_ns"]+=now()-start
        data["reads"]+=1
        if self.limit:
            slot=len(self.cache)
            if slot==self.limit:
                _,slot=self.cache.popitem(last=False)
                data["evictions"]+=1
            assert 0<=slot<self.limit
            start=now()
            C.memmove(self.area.base+slot*STRIDE,dest,STRIDE)
            data["copy_ns"]+=now()-start
            data["copies"]+=1
            self.cache[offset]=slot
    def reset_after_capture(self):
        z=len(self.cache)
        self.cache.clear()
        return z



class ColdView:
    def __init__(self,path,layout):
        self.path=path
        self.layout=layout
        self.original=stamp(path)
        self.api=CudaPins()
        self.stack=ExitStack()
        self.base=self.alias=self.count=0
        self.registered=False
        self.file=None
    def __enter__(self):
        try:
            self.file=self.stack.enter_context(self.path.open("rb",buffering=0))
            assert os.fstat(self.file.fileno()).st_size==PACK_SIZE
            mm=self.stack.enter_context(mmap.mmap(self.file.fileno(),0,access=mmap.ACCESS_READ))
            assert not np.frombuffer(mm,dtype=np.uint8,count=1).flags.writeable
            self.base=int(np.frombuffer(mm,dtype=np.uint8,count=1).ctypes.data)
            assert self.base and not self.base%65536
            self.begin=self.base+self.layout.warm_offset
            self.enable(self.layout.warm_slots)
            return self
        except BaseException:
            self.disable()
            self.stack.close()
            raise
    def enable(self,count):
        assert self.base and not self.count and not self.registered and type(count) is int and 0<=count==self.layout.warm_slots
        if not count:return
        size=count*STRIDE
        assert size%PAGE==0
        attrs=C.c_int()
        attr=self.api.lib.cudaDeviceGetAttribute
        attr.argtypes=[C.POINTER(C.c_int),C.c_int,C.c_int]
        self.api.check(attr(C.byref(attrs),113,0),"cudaDevAttrHostRegisterReadOnlySupported")
        if not attrs.value:raise RuntimeError("CUDA runtime lacks read-only registration")
        self.api.check(self.api.lib.cudaHostRegister(self.begin,size,0x02|0x08),"cudaHostRegister(mapped, read-only)")
        self.registered=True
        v=C.c_void_p()
        self.api.check(self.api.lib.cudaHostGetDevicePointer(C.byref(v),self.begin,0),"cudaHostGetDevicePointer")
        assert v.value and v.value%16==0
        self.alias=v.value
        self.count=count
    def disable(self):
        if self.registered:
            torch.cuda.synchronize()
            self.api.check(self.api.lib.cudaHostUnregister(self.begin),"cudaHostUnregister")
            self.registered=False
            self.alias=0
            self.count=0
    def __exit__(self,*args):
        self.disable()
        self.stack.close()
        self.base=0
        assert stamp(self.path)==self.original

def copy_sample(view,idx):
    # Read a registered device alias, never the CPU pointer.
    assert view.registered and 0<=idx<view.count
    io=view.file
    io.seek(view.layout.warm_offset+idx*STRIDE)
    ref=io.read(EXPERT)
    out=torch.empty(EXPERT,dtype=torch.uint8,device="cuda")
    api=view.api
    f=api.lib.cudaMemcpy
    f.argtypes=[C.c_void_p,C.c_void_p,C.c_size_t,C.c_int]
    api.check(f(out.data_ptr(),view.alias+idx*STRIDE,EXPERT,3),"cudaMemcpy(D2D from registered alias)")
    torch.cuda.synchronize()
    dest=out.cpu().numpy().tobytes()
    assert ref==dest
    return dict(row=idx,sha256=hashlib.sha256(dest).hexdigest(),bytes=EXPERT)
