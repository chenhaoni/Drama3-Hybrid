"""Forty CPU routing boundaries. The 41 graph bodies reuse one pool in order."""
from contextlib import contextmanager
import gc
from unittest.mock import patch

from .router import torch
from study import graphs, validation


class Segments:
    """One graph up to route 0, 39 between consecutive routes, and the final tail."""
    def __init__(self,r):
        self.r=r
        self.nodes=[]
        self.handle=torch.cuda.graph_pool_handle()
        self.capturing=None
        self.steps=0
        self.syncs=0
        self.owner=torch.cuda.current_stream()
    def start(self):
        assert self.capturing is None
        g=torch.cuda.CUDAGraph()
        g.capture_begin(pool=self.handle)
        self.capturing=g
    def end(self):
        g=self.capturing
        self.capturing=None
        g.capture_end()
        assert g.pool()==self.handle
        self.nodes.append(g)
    def boundary(self,i):
        assert i==len(self.nodes)
        self.end()
        self.start()
    def record(self,body):
        assert self.r.decode is None
        self.r.decode=self
        try:
            self.start()
            body()
            self.end()
        finally:
            self.r.decode=None
            if self.capturing is not None:self.end()
        assert len(self.nodes)==41
    def pool(self):
        return self.handle
    def replay(self):
        stream=torch.cuda.current_stream()
        assert stream==self.owner and len(self.nodes)==41 and self.r.decode is None
        for i in range(40):
            self.nodes[i].replay()
            stream.synchronize()
            self.r.decode_rows(i)
            self.syncs+=1
        self.nodes[40].replay()
        self.steps+=1

class LayerDecode(graphs.Decode):
    def capture(self):
        if self.invalid or self.body_graph is not None or not self.router.pins.hold:
            raise RuntimeError("Need a fresh router")
        self.router.stable()
        graphs.generate.ensure_drama3_caches(self.m,self.limit)
        self.cache_marker=self.m.backbone.model.layers[0].linear_attn.conv_state
        stream=torch.cuda.Stream(device=self.device)
        with self._capture_mode(),torch.random.fork_rng(devices=[0]):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self._warmup_input()
                    self.backbone()
                    self.tower()
                self._warmup_input()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            assert self.router.dec["frames"]==2
            self.router.reset()
            gc.collect()
            torch.cuda.empty_cache()
            self.body_graph=Segments(self.router)
            with torch.cuda.stream(stream):
                self.body_graph.record(self.backbone)
            self.head_graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.head_graph,stream=stream):
                self.tower()
            self.checks=[]
        self.router.stable()
        return self

@contextmanager
def captured(router,r,observe):
    with patch.object(validation,"Decode",LayerDecode):
        with validation.captured(router,r,"D",observe=observe) as g:
            assert isinstance(g,LayerDecode)
            assert len(g.body_graph.nodes)==41
            r["graph_shape"]=dict(body=41,head=1,shared_body_pool=True,layer_sync=40,stream_count=1)
            yield g
            b=g.body_graph
            assert b.steps*40==b.syncs and len(b.nodes)==41
            r["graph_replay"]=dict(body_frames=b.steps,layer_syncs=b.syncs,launches=b.steps*41)
            router.stable()
