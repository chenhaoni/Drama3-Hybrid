"""CPU-only policy, file ABI, precision, prefix and lifetime contracts."""
from dataclasses import FrozenInstanceError
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lab.plan import GIB, SLOTS, EXPERT
from study.engine_v2 import plan, FP8, W8
from study.engine_v2.layout import Layout, STRIDE, PACK_SIZE, PAGE, FKEYS, SIZES, OFFSETS
from study.engine_v2.cache import RANK, ORDINAL, inventory
from study.engine_v2.meter import bdf, node_index, select_adapter
from study.engine_v2 import prefix, quant
from study.engine_v2.prefill import evict_pool, split_layout, CHUNK
from study.engine_v2.linear import TILE
import torch


class Policy(unittest.TestCase):
    def test_tiers(self):
        for tier, ram, precision, gpu, mode, warm in (
            (24,64,FP8,2141,"full",0), (16,64,FP8,1458,"full",0),
            (12,32,FP8,776,"A",1792), (8,32,W8,0,"A",3072),
            (8,64,W8,0,"full",0), (16,32,FP8,1458,"A",1792)
        ):
            with self.subTest(tier=tier, ram=ram):
                p = plan(tier*GIB, ram*GIB, ram*GIB)
                self.assertEqual((p.tier,p.precision,p.gpu_slots,p.mode,p.warm_slots),
                                 (tier,precision,gpu,mode,warm))
                self.assertEqual(p, plan(32*GIB, ram*GIB, ram*GIB, target=tier))
                self.assertEqual(p, plan(tier*GIB, ram*GIB, ram*GIB))
                self.assertLessEqual(p.vram_guard, tier*GIB)

    def test_limits_independent(self):
        ample = 96*GIB
        self.assertEqual(plan(8*GIB, ample, 21*GIB).warm_slots, 2048)
        self.assertEqual(plan(8*GIB, 16*GIB, ample).warm_slots, 2048)
        for args in [(0,ample,ample),(ample,0,ample),(ample,ample,0)]:
            with self.assertRaises(MemoryError):
                plan(*args)
        with self.assertRaises(MemoryError):
            plan(8*GIB, ample, ample, target=12)
        with self.assertRaises(MemoryError):
            plan(24*GIB, 32*GIB, 32*GIB, target=24, mode="full")
        self.assertEqual(plan(12*GIB, 64*GIB, 32*GIB).mode, "A")

    def test_custom_boundaries(self):
        for gpu in (0,1,37,776,8191,10239,10240):
            for warm in (0, SLOTS-gpu):
                p = plan(64*GIB, 96*GIB, 96*GIB, target=24, mode="A", gpu_slots=gpu, warm_slots=warm)
                self.assertEqual(p.layout, Layout(gpu,warm))
        for warm in (0,1,37,1536,1792,2048,3072,4096,5120):
            p = plan(12*GIB, 32*GIB, 48*GIB, target=12, warm_slots=warm)
            self.assertEqual(p.warm_slots, warm)

    def test_b2_budget(self):
        p = plan(12*GIB, 32*GIB, 48*GIB, target=12, mode="B2", warm_slots=2048, cache_budget=10*GIB)
        self.assertEqual(p.lru_slots, (10*GIB)//STRIDE - 2048)
        self.assertLessEqual((p.lru_slots+2048)*STRIDE, p.cache_budget)
        self.assertLess(p.cache_budget, (p.lru_slots+2049)*STRIDE)
        self.assertEqual(plan(8*GIB, 32*GIB, 32*GIB, mode="B2", cache_budget=8*GIB).warm_slots,2048)

    def test_invalid(self):
        for options in (dict(target=10),dict(target=True),dict(mode="lru"),dict(gpu_slots=1.0),
                        dict(gpu_slots=-1),dict(gpu_slots=SLOTS+1),dict(warm_slots=-1),
                        dict(gpu_slots=SLOTS,warm_slots=1),dict(mode="full",warm_slots=1),
                        dict(mode="A",cache_budget=GIB),dict(mode="B2"),
                        dict(mode="B2",cache_budget=2048*STRIDE,warm_slots=2048),
                        dict(mode="B2",cache_budget=40*GIB,warm_slots=2048)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(64*GIB, 96*GIB, 96*GIB, **options)
        with self.assertRaises(ValueError):
            plan(-1, GIB, GIB)

    def test_windows_commit(self):
        normal = plan(12*GIB, 24*GIB, 24*GIB, target=12)
        self.assertEqual(normal.warm_slots, 1792)
        low = plan(12*GIB, 24*GIB, 22*GIB, target=12)
        self.assertEqual(low.warm_slots, 1536)
        with self.assertRaises(MemoryError):
            plan(12*GIB, 24*GIB, 21*GIB, target=12)
        for warm in (1536,1792,2048,3072):
            a = plan(24*GIB, 32*GIB, 40*GIB, target=12, warm_slots=warm)
            b = plan(24*GIB, 32*GIB, 40*GIB, target=12, warm_slots=warm, gpu_slots=0)
            self.assertEqual(a.commit_guard-b.commit_guard,776*EXPERT)
        self.assertGreater(plan(12*GIB,32*GIB,32*GIB,target=12,warm_slots=2048).commit_guard,
                           round(21.393*GIB))

    def test_quality(self):
        w = plan(8*GIB, 32*GIB, 32*GIB).to_dict()
        self.assertEqual(w["scheme"], "w8g128_all")
        self.assertEqual(w["precision"], "lossy_w8g128_approved_blind")
        self.assertIn("S1C", w["stop_note"])
        self.assertIn("2/5", w["stop_note"])
        self.assertIsNone(plan(12*GIB,32*GIB,32*GIB).to_dict()["stop_note"])


class StorageAndRouting(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(STRIDE, 769*PAGE)
        self.assertEqual(PACK_SIZE, 32254197760)
        self.assertEqual(sum(SIZES), EXPERT)
        self.assertEqual(len(FKEYS), 4)
        self.assertEqual(tuple(sum(SIZES[:i]) for i in range(4)), OFFSETS)
        self.assertEqual([ORDINAL[n] for n in RANK], list(range(SLOTS)))
        for gpu,warm in [(0,0),(0,2048),(37,1),(776,3072),(1458,4096),(SLOTS,0)]:
            layout = Layout(gpu,warm)
            for i in range(SLOTS):
                kind, offset = layout.source(i)
                if i < gpu:
                    self.assertEqual((kind,offset), ("gpu",i))
                elif i < gpu+warm:
                    self.assertEqual((kind,offset+layout.warm_offset), ("warm",i*STRIDE))
                else:
                    self.assertEqual((kind,offset), ("file",i*STRIDE))
        for i in (-1,SLOTS,False):
            with self.assertRaises(ValueError):
                Layout(0,0).source(i)

    def test_mixed_dedup(self):
        slots = torch.full((256,), -1, dtype=torch.long)
        slots[4], slots[7] = 0,1
        bank = SimpleNamespace(hot={},slot=slots)
        ids = torch.tensor([[7,4,0,7,0,9,4,2],[9,0,4,2,7,0,2,4]])
        rows, ix, cold = split_layout(bank, ids)
        self.assertEqual(rows.tolist(), [0,2,9,4,7])
        self.assertEqual(cold, 3)
        self.assertTrue(torch.equal(rows[ix],ids))
        self.assertEqual(split_layout(bank,torch.tensor([7,4]))[1].tolist(),[1,0])
        with self.assertRaises(ValueError):
            split_layout(bank,torch.tensor([256]))

    def test_reclaim_any_capacity(self):
        for capacity in (0,1,8,16,32,64,127,128,256,512):
            p = SimpleNamespace(capacity=capacity, gpu={"k":1}, host={"k":2})
            reader = SimpleNamespace(pool=p,active=False)
            evict_pool(reader)
            evict_pool(reader)
            self.assertEqual((p.capacity,p.gpu,p.host),(0,{},{}))
        for n in (-1, False, 2.0):
            with self.assertRaises(ValueError):
                evict_pool(SimpleNamespace(pool=SimpleNamespace(capacity=n),active=False))


class Prefix(unittest.TestCase):
    def test_pairing(self):
        self.assertEqual(CHUNK,32)
        for n in range(513):
            value = prefix.aligned_rows(n)
            self.assertEqual(value%32,0)
            self.assertEqual(value, max(0,32*((n-1)//32)))
        a = torch.arange(80*11).view(80,11)
        b = a.clone()
        b[64,10] += 1
        self.assertEqual(prefix.common_rows([a,b]),64)
        self.assertEqual(prefix.aligned_rows(prefix.common_rows([a,b])),32)
        ctx = dict(reference_keys={"novel":{}})
        self.assertNotEqual(prefix.key_for(ctx,"novel",a,64), prefix.key_for(ctx,"novel",b,64))
        self.assertEqual(prefix.key_for(ctx,"novel",a,32), prefix.key_for(ctx,"novel",b,32))
        for n in (-1,0,33,96):
            with self.assertRaises(ValueError):
                prefix.key_for(ctx,"novel",a,n)

    def test_seal_fast_strict_disk(self):
        data = {"x":torch.tensor([1,2],dtype=torch.int32)}
        key = {"n":32,"role":"new"}
        live = {"x":torch.zeros_like(data["x"])}
        with patch.object(prefix,"check_shapes"), patch.object(prefix,"buffers",return_value=list(live.items())):
            snap = prefix.Snapshot(None,key,data)
            data["x"].zero_()
            with patch.object(prefix,"_seal",side_effect=AssertionError):
                snap.verify(key)
            snap.verify(key,strict=True)
            with self.assertRaises(FrozenInstanceError):
                snap.hash = "changed"
            with self.assertRaises(ValueError):
                snap.verify({"n":32,"role":"other"})
            with patch.object(prefix,"restore",side_effect=lambda m,n,x: live["x"].copy_(x["x"])):
                snap.copy_into(None,32)
            self.assertEqual(live["x"].tolist(), [1,2])
            with TemporaryDirectory() as tmp:
                p = Path(tmp)/"test.safetensors"
                record = snap.persist(p)
                restored = prefix.read_snapshot(None,p,record,key)
                self.assertEqual(restored.hash, snap.hash)
                with self.assertRaises(ValueError):
                    prefix.read_snapshot(None,p,dict(record,state_sha256="bad"),key)
                with p.open("r+b") as f:
                    byte = f.read(1)[0]
                    f.seek(0)
                    f.write(bytes([byte ^ 1]))
                with self.assertRaises(ValueError):
                    prefix.read_snapshot(None,p,record,key)


class AdapterAndQuantization(unittest.TestCase):
    def test_no_cpu_encoder_or_device_mix(self):
        from study.engine_v2.reference import Reference, role_tensors
        device = dict(luid="0123456789abcdef", node=0, pci="00000000:01:00.0")
        with self.assertRaises(TypeError):
            role_tensors({"A":("line", torch.zeros(10,3))},device)
        for source in ("cpu","cuda:0"):
            with self.assertRaises(ValueError):
                bad = Reference("line", bytes(240), 3, source, ("other",0,device["pci"]))
                role_tensors({"A":bad},device)
        valid = Reference("line", bytes(240), 3, "cuda:0", (device["luid"],0,device["pci"]))
        tokens = role_tensors({"A":valid},device)["A"][1]
        tokens.fill_(5)
        self.assertEqual(int(role_tensors({"A":valid},device)["A"][1].max()),0)

    def test_exact_identity(self):
        uid = bytes.fromhex("8000123400ff0201")
        desc = lambda luid, vendor=0x10de: SimpleNamespace(vendor=vendor,luid=luid,name="same")
        self.assertEqual(select_adapter([desc(b"x"*8),desc(uid),desc(uid,0x8086)], uid),1)
        for devices in ([],[desc(b"x"*8)],[desc(uid),desc(uid)],[desc(uid,0x8086)]):
            with self.assertRaises(ValueError):
                select_adapter(devices,uid)
        for mask in (0,3,-1,2**32):
            with self.assertRaises(ValueError):
                node_index(mask)
        self.assertEqual(node_index(4),2)
        self.assertEqual(bdf("0000:01:00.0"),"00000000:01:00.0")
        with self.assertRaises(ValueError):
            bdf("0:01:00.0")

    def test_weights(self):
        self.assertEqual(TILE,(1,512,4))
        self.assertEqual(quant.GROUP,128)
        names = quant.selected()
        self.assertEqual(len(names),328)
        self.assertTrue(all(".mlp.experts." not in n for n in names))
        self.assertEqual(sum(inventory()[n][2] for n in names),quant.PAYLOAD+quant.SAVING)
        x = torch.zeros((2,256))
        x[0,128:134] = torch.tensor([.5,-.5,1.5,-1.5,127.,-127.])
        q,s = quant.encode8(x)
        self.assertEqual(s[0].tolist(),[1.,1.])
        self.assertEqual(q[0,128:134].tolist(),[0,0,2,-2,127,-127])
        for bad in (float("nan"),float("inf"),1.e8):
            x[1,0] = bad
            with self.assertRaises(ValueError):
                quant.encode8(x)

    def test_cpu_only(self):
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    unittest.main()
