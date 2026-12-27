"""Direct multirow prefill. Keep the upstream 32-row chunk boundaries."""
from lab.env import verify
from study.common import torch
from study.mapped import _gather8, FIELD_BYTES
from lab.compact import FIELDS
from lab.plan import BANK, EXPERT
from study.mapped import Mapped

CHUNK = 32


def evict_pool(reader):
    """Drop eager storage after synchronization. Graph scratch is separately owned."""
    pool = reader.pool
    if type(pool.capacity) is not int or pool.capacity < 0 or reader.active:
        raise ValueError("Invalid or active staging pool")
    pool.gpu.clear()
    pool.host.clear()
    pool.capacity = 0


class FullRouter(Mapped):
    def __enter__(self):
        super().__enter__()
        try:
            if not self.tables:
                # Decode requires a live mapping even at 100% GPU residency.
                bank = self.model.backbone.model.layers[0].mlp.experts
                self.tables[bank] = self.pins.table(bank)
            return self
        except BaseException:
            self.pins.close()
            raise

from contextlib import contextmanager, ExitStack
from unittest.mock import patch
from fish_speech.models.text2semantic.fish_omni import fp8_moe

def zero():
    return dict(calls=0,experts_transferred=0,bytes_transferred=0)

def split_layout(bank,ids):
    # This is the original CPU route deduplication and cold-first remap, with no CPU weight gather.
    values,inv=torch.unique(ids.detach().cpu(),sorted=True,return_inverse=True)
    if not 1<=len(values)<=BANK or int(values[0])<0 or int(values[-1])>=BANK:
        raise ValueError("Invalid routed expert index")
    if not hasattr(bank,"hot"):
        return values,inv,len(values)
    slots=bank.slot[values]
    resident=slots>=0
    hot=values[resident]
    cold=values[~resident]
    n=len(cold)
    if n==0:
        return values,slots[inv],0
    if not len(hot):
        return values,inv,n
    remap=torch.empty_like(values)
    remap[~resident]=torch.arange(n,device="cpu")
    remap[resident]=torch.arange(n,len(values),device="cpu")
    return torch.cat((cold,hot)),remap[inv],n

def layer_order(banks,tables,pool):
    actual=tuple(i for i,bank in enumerate(banks) if bank in tables)
    expected=tuple(i for i,bank in enumerate(banks) if not bank.w13_weight.is_cuda)
    if (actual!=expected or len(tables)!=len(actual) or len(set(banks))!=len(banks)
            or any(banks[i].staging_pool is not pool for i in actual)):
        raise ValueError("Inconsistent offloaded-layer address table or staging pool")
    return actual

class BatchReader:
    """One reader per live mapping. The staging pool only exists on CUDA."""
    def __init__(self,router,*,block=128):
        if block not in (128,256,512,1024,2048):
            raise ValueError("Unsupported gather block width")
        self.router=router
        self.pool=router.model.offload_pool
        self.block=block
        self.banks=[layer.mlp.experts for layer in router.model.backbone.model.layers]
        self.active_layers=layer_order(self.banks,{b:t for b,t in router.tables.items() if not b.w13_weight.is_cuda},self.pool)
        if self.pool.capacity!=0 or self.pool.host or self.pool.gpu:
            raise RuntimeError("Start with a fresh staging pool")
        self.stream=torch.cuda.current_stream()
        self.active=False
        self.reset()

    def reset(self):
        self.logic=zero()
        self.calls=0
        self.gathers=0
        self.all_unique=0
        self.largest=0
        self.row_log=[]
        self.host_selects=0

    def pool_info(self):
        return dict(capacity=self.pool.capacity,
                    gpu_bytes=sum(z.nbytes for z in self.pool.gpu.values()),
                    host_bytes=sum(z.nbytes for z in self.pool.host.values()))

    def grow(self,bank,count):
        p=self.pool
        if not 1<=count<=BANK: raise ValueError("Invalid number of unique rows")
        if count<=p.capacity:
            return
        layout=tuple((tuple(getattr(bank,k).shape[1:]),getattr(bank,k).dtype) for k in FIELDS)
        if p.shape_signature not in (None,layout): raise ValueError("Expert layout changed")
        p.shape_signature=layout
        p.capacity=max(8,1<<(count-1).bit_length())
        p.gpu.clear()
        p.host.clear()
        for k,sz in zip(FIELDS,FIELD_BYTES,strict=True):
            tensor=getattr(bank,k)
            if tensor[0].nbytes!=sz: raise ValueError("FP8 field size mismatch")
            shape=(p.capacity,*tensor.shape[1:])
            p.gpu[k]=torch.empty(shape,dtype=tensor.dtype,device=p.device)

    def gather_n(self,bank,table,rows):
        # Only indices produced and bounds-checked by split_layout enter this inner loop.
        if rows.device.type!="cpu" or rows.ndim!=1 or rows.dtype!=torch.long or not rows.is_contiguous():
            raise ValueError("Expected contiguous CPU global row numbers")
        count=rows.numel()
        if not 1<=count<=BANK or int(rows.min())<0 or int(rows.max())>=BANK:
            raise ValueError("Requested row outside mapped bank")
        if table is not self.router.tables[bank] or table.shape!=(BANK,4) or not self.router.pins.hold:
            raise RuntimeError("Invalid or inactive address table")
        self.grow(bank,count)
        staged=tuple(self.pool.gpu[k][:count] for k in FIELDS)
        raw=tuple(t.view(torch.int64).view(-1) for t in staged)
        idx=rows.to(table.device,non_blocking=True)
        # The existing kernel uses program_id(1), so its slot count is a launch-time grid dimension.
        _gather8[(393216//self.block+1,count)](idx,table,*raw,BLOCK=self.block,num_warps=4)
        return staged

    def replacement(self,layer,bank,table,detail):
        def forward(x,ids,weights):
            if (not self.active or ids.dtype!=torch.int64 or x.ndim!=2 or ids.shape!=(len(x),8)
                    or ids.device!=table.device or x.device!=table.device or weights.shape!=ids.shape
                    or not 1<=len(x)<=CHUNK or layer!=self.active_layers[self.calls%len(self.active_layers)]):
                raise ValueError("Unexpected prefill dispatch")
            rows,local,cold=split_layout(bank,ids)
            remap=local.to(table.device,non_blocking=True)
            count=len(rows)
            if cold:
                stage=self.gather_n(bank,table,rows)
                self.logic["calls"]+=1
                self.logic["experts_transferred"]+=cold
                self.logic["bytes_transferred"]+=cold*EXPERT
                self.gathers+=1
            else:
                stage=tuple(bank.hot[k] for k in FIELDS)
            self.calls+=1
            self.all_unique+=count
            self.largest=max(self.largest,count)
            if detail:
                self.row_log.append([layer,len(x),count,cold])
            return fp8_moe.fp8_moe_forward(x,remap,weights,*stage)
        return forward

    @contextmanager
    def select(self,direct,detail=False):
        if self.active or torch.cuda.current_stream()!=self.stream or (self.active_layers and not self.router.pins.hold):
            raise RuntimeError("Expected a single live request stream")
        if not direct:
            raise RuntimeError("No host staging in direct-only runs")
        self.reset()
        idx=torch.index_select
        def count_host(source,*args,**kwargs):
            if source.device.type=="cpu" and "out" in kwargs:
                self.host_selects+=1
                if direct:
                    raise RuntimeError("Unexpected CPU gather in direct prefill")
            return idx(source,*args,**kwargs)
        with ExitStack() as stack:
            if detail:
                stack.enter_context(patch.object(torch,"index_select",count_host))
            if direct:
                for i in self.active_layers:
                    bank=self.banks[i]
                    f=self.replacement(i,bank,self.router.tables[bank],detail)
                    stack.enter_context(patch.object(bank,"forward",f))
                self.active=True
            try:
                yield
            finally:
                self.active=False

    def report(self,direct,detail=False):
        p=self.pool_info()
        assert p["gpu_bytes"]==p["capacity"]*EXPERT
        assert p["host_bytes"]==0
        return dict(direct=bool(direct),block=self.block,logical=self.logic.copy(),
                    layers=self.calls,active=list(self.active_layers) if detail else None,gathers=self.gathers,unique=self.all_unique,largest=self.largest,
                    per_layer=self.row_log if detail else None,cpu_selects=self.host_selects if detail else None,
                    pool=p)
