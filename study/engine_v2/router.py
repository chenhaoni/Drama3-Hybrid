"""One 64-row pinned window shared serially by prefill and segmented decode."""
import hashlib
import struct
from contextlib import contextmanager, ExitStack
from time import perf_counter_ns as now
from unittest.mock import patch

from .cache import ORDINAL, RANK
from .layout import FKEYS, SIZES, OFFSETS, STRIDE, PACK_SIZE, WINDOW
from .prefill import BatchReader, torch
from lab.plan import BANK, EXPERT, placement
from study.mapped import Scratch, _gather8, FIELD_BYTES
from fish_speech.models.text2semantic.fish_omni import fp8_moe

assert SIZES == FIELD_BYTES and WINDOW >= 8


def bucket():
    return dict(reads=0,read_ns=0,hits=0,copies=0,copy_ns=0,evictions=0,route_ns=0)

def empty_stats():
    return dict(selected=0,hot=0,warm=0,file=0,batches=0,layers=0,miss_layers=0,frames=0,miss_frames=0)


class _RouteBase:
    def addresses(self):
        return tuple(v.data_ptr() for v in (self.table,self.scratch.buffer,self.range,self.ids,self.work,self.host,
            self.scratch.fixed))+tuple(t.data_ptr() for bank in self.banks for t in getattr(bank,"hot",{}).values())+(self.view.alias,self.alias)
    def stable(self):
        assert self.fixed==self.addresses() and self.view.base and self.pins.hold
        assert self.view.count==self.warm
    def describe(self):
        self.stable()
        return dict(warm=self.warm,registered_bytes=self.warm*STRIDE,registered_payload=self.warm*EXPERT,
            split=self.direct,window=WINDOW,window_bytes=self.work.nbytes,control_bytes=self.ids.nbytes+self.host.nbytes,
            decode_window=8*EXPERT,tracked=len(self.fixed),scratch_gpu=self.scratch.buffer.nbytes)
    def reset(self):
        self.pf=empty_stats()
        self.dec=empty_stats()
        self.frame_miss=False
        self.decoded=bytearray()
        self.prefill=hashlib.sha256()
        self.pre_rows=[]

    def decode_rows(self,layer):
        # The preceding ID-copy graph has completed, so work and host pointers may be overwritten.
        values=self.idarray.tolist()
        assert len(set(values))==8 and layer==self.dec["layers"]%40
        self.decoded.extend(bytes(values))
        cold=self.route(layer,values,self.dec)
        self.dec["layers"]+=1
        self.dec["miss_layers"]+=int(cold>0)
        self.frame_miss|=bool(cold)
        if layer==39:
            self.dec["frames"]+=1
            self.dec["miss_frames"]+=int(self.frame_miss)
            self.frame_miss=False
    def decode_layer(self,i):
        def forward(x,ids,weights):
            assert ids.shape==weights.shape==(1,8) and ids.dtype==torch.long and ids.is_cuda and ids.is_contiguous()
            self.ids.copy_(ids,non_blocking=True)
            if self.decode is not None:
                self.decode.boundary(i)
            else:
                torch.cuda.current_stream().synchronize()
                self.decode_rows(i)
            self.table[:8].copy_(self.host[:8],non_blocking=True)
            staged=self.scratch.gather(self.range[:8].view(1,8),self.table)
            return fp8_moe.fp8_moe_forward(x,self.scratch.fixed,weights,*staged)
        return forward
    @contextmanager
    def routing(self):
        with ExitStack() as stack:
            for i,bank in enumerate(self.banks):
                stack.enter_context(patch.object(bank,"forward",self.decode_layer(i)))
            yield
    def close(self):
        torch.cuda.synchronize()
        self.stable()
        self.window.release()
        self.pins.close()



class Router(_RouteBase):
    def __init__(self,model,view,store):
        layout=view.layout
        warm=layout.warm_slots
        hot_ids=placement(layout.gpu_slots,RANK)
        self.backing=store
        self.model=model
        self.view=view
        assert warm==view.count and view.base
        self.warm=warm
        self.banks=[l.mlp.experts for l in model.backbone.model.layers]
        assert len(self.banks)==40
        self.pins=view.api
        self.scratch=Scratch(128)
        self.range=torch.arange(WINDOW,dtype=torch.long,device="cuda")
        self.table=torch.empty((WINDOW,4),dtype=torch.int64,device="cuda")
        self.tables={bank:self.table for bank in self.banks}
        pitch=store.pitch
        space=WINDOW*pitch
        extra=store.align-1 if store.device else 0
        self.raw=torch.empty(space+extra,dtype=torch.uint8,device="cpu",pin_memory=True)
        self.skip=(-self.raw.data_ptr())%store.align
        self.work=self.raw[self.skip:self.skip+space].view(WINDOW,pitch)
        assert not self.work.data_ptr()%store.align and self.work.is_pinned() and self.work.is_contiguous()
        self.cpu=tuple(self.work.data_ptr()+i*pitch for i in range(WINDOW))
        assert not any(t%store.align for t in self.cpu)
        self.host=torch.empty((WINDOW,4),dtype=torch.long,device="cpu",pin_memory=True)
        self.ids=torch.empty((1,8),dtype=torch.long,device="cpu",pin_memory=True)
        self.window=memoryview(self.work.numpy()).cast("B")
        self.ptrs=self.host.numpy()
        self.idarray=self.ids.numpy()[0]
        self.alias=self.pins.address(self.work)
        assert self.pins.mapped_bytes==self.work.nbytes and not self.pins.registered
        self.windows=[tuple(self.alias+i*pitch+o for o in OFFSETS) for i in range(WINDOW)]
        self.layers=[]
        counts=[0,0,0]
        for i,bank in enumerate(self.banks):
            hot=getattr(bank,"hot",{})
            assert list(getattr(bank,"hot_ids",()))==hot_ids[i]
            assert all(getattr(bank,k).is_meta for k in FKEYS)
            hotmap={e:j for j,e in enumerate(hot_ids[i])}
            src=[]
            for e in range(BANK):
                if e in hotmap:
                    row=hotmap[e]
                    entry=(0,tuple(hot[k][row].data_ptr() for k in FKEYS))
                else:
                    kind,offset=layout.source(ORDINAL[i*BANK+e])
                    if kind=="warm":
                        assert view.alias
                        entry=(1,tuple(view.alias+offset+off for off in OFFSETS))
                    else:
                        assert kind=="file"
                        entry=(2,offset)
                if entry[0]!=2:
                    assert all(a>0 and a%16==0 for a in entry[1])
                counts[entry[0]]+=1
                src.append(entry)
            self.layers.append(src)
        assert counts==[layout.gpu_slots,warm,layout.cold_slots]
        self.direct=counts
        self.decode=None
        self.fixed=self.addresses()
        self.reset()

    def describe(self):
        q=super().describe()
        q.update(storage=self.backing.info(),skip=self.skip,allocated=self.raw.nbytes,
            decode_window=8*self.backing.pitch)
        return q
    def reset(self):
        super().reset()
        self.stats=dict(pf=bucket(),dec=bucket(),sync_ns=0,launch_ns=0,rows_ns=0,frames=0,syncs=0,
                        cache_start=len(self.backing.cache))
    def route(self,layer,values,data):
        begin=now()
        metrics=self.stats["pf" if data is self.pf else "dec"]
        n=len(values)
        assert 1<=n<=WINDOW
        row=self.layers[layer]
        backing=self.backing
        cold=hot=warm=0
        for j,e in enumerate(values):
            assert 0<=e<BANK
            kind,source=row[e]
            if kind==2:
                assert self.view.layout.end*STRIDE<=source<=PACK_SIZE-STRIDE
                backing.fetch(self,source,cold,metrics)
                source=self.windows[cold]
                cold+=1
            elif kind==1:
                warm+=1
            else:
                hot+=1
            self.ptrs[j]=source
        data["selected"]+=n
        data["hot"]+=hot
        data["warm"]+=warm
        data["file"]+=cold
        data["batches"]+=1
        metrics["route_ns"]+=now()-begin
        return cold

    def instrument(self,segments):
        assert segments.r is self and not segments.steps
        def replay():
            stream=torch.cuda.current_stream()
            assert stream==segments.owner and len(segments.nodes)==41 and self.decode is None
            stats=self.stats
            t=now()
            for i in range(40):
                segments.nodes[i].replay()
                u=now()
                stream.synchronize()
                v=now()
                self.decode_rows(i)
                x=now()
                stats["launch_ns"]+=u-t
                stats["sync_ns"]+=v-u
                stats["rows_ns"]+=x-v
                segments.syncs+=1
                t=now()
            segments.nodes[40].replay()
            stats["launch_ns"]+=now()-t
            stats["syncs"]+=40
            stats["frames"]+=1
            segments.steps+=1
        segments.replay=replay
    def report_timing(self):
        z=self.stats
        for key,x in (("pf",self.pf),("dec",self.dec)):
            b=z[key]
            assert x["file"]==b["reads"]+b["hits"]
            assert b["copies"]==(x["file"] if self.backing.limit else 0)
            assert b["route_ns"]>=b["read_ns"]+b["copy_ns"]
            b["read_bytes"]=b["reads"]*(STRIDE if self.backing.device else EXPERT)
            b["copy_bytes"]=b["copies"]*STRIDE
        assert z["frames"]==self.dec["frames"] and z["syncs"]==z["frames"]*40
        assert z["rows_ns"]>=z["dec"]["route_ns"]
        z["cache_end"]=len(self.backing.cache)
        assert z["cache_end"]<=self.backing.limit
        return z

class Reader(BatchReader):
    def reset(self):
        super().reset()
        self.router.reset()
    def gather_n(self,bank,table,rows):
        # split_layout just copied this layer's IDs to CPU synchronously, protecting the shared window.
        i=self.active_layers[self.calls%len(self.active_layers)]
        assert self.banks[i] is bank and table is self.router.table and self.stream==torch.cuda.current_stream()
        assert rows.device.type=="cpu" and rows.dtype==torch.long and rows.ndim==1 and rows.is_contiguous()
        values=rows.tolist()
        n=len(values)
        assert len(set(values))==n and 1<=n<=BANK
        self.grow(bank,n)
        ys=tuple(self.pool.gpu[k][:n] for k in FKEYS)
        r=self.router
        cold=0
        for start in range(0,n,WINDOW):
            if start:self.stream.synchronize()
            seq=values[start:start+WINDOW]
            count=len(seq)
            cold+=r.route(i,seq,r.pf)
            r.table[:count].copy_(r.host[:count],non_blocking=True)
            out=tuple(t[start:start+count].view(torch.int64).view(-1) for t in ys)
            _gather8[(393216//self.block+1,count)](r.range[:count],r.table,*out,BLOCK=self.block,num_warps=4)
        r.pf["layers"]+=1
        r.pf["miss_layers"]+=int(cold>0)
        r.prefill.update(struct.pack("<HH",i,n)+bytes(values))
        r.pre_rows.append([i,n,cold])
        return ys
    def report(self,direct,detail=False):
        result=super().report(direct,detail)
        r=self.router
        r.stable()
        assert r.pf["warm"]+r.pf["file"]==result["logical"]["experts_transferred"]
        assert r.pf["layers"]==result["gathers"]
        assert r.dec["frames"]*40==r.dec["layers"] and r.dec["frames"]*320==len(r.decoded)
        result["tiers"]=dict(prefill=r.pf.copy(),decode=r.dec.copy(),decoded_sha=hashlib.sha256(r.decoded).hexdigest(),
            prefill_sha=r.prefill.hexdigest(),prefill_rows=r.pre_rows.copy())
        return result
