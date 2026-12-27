"""Stable disk ABI. A slot is a global rank, never a layer-local index."""
from dataclasses import dataclass

from lab.plan import EXPERT, SLOTS

PAGE = 4096
STRIDE = (EXPERT + PAGE - 1) // PAGE * PAGE
PACK_SIZE = SLOTS * STRIDE
WINDOW = 64
FKEYS = ("w13_weight", "w13_scale_inv", "w2_weight", "w2_scale_inv")
SIZES = (2097152, 512, 1048576, 256)
OFFSETS = (0, 2097152, 2097664, 3146240)
PIECES = (
    ("gate_proj", "weight"), ("up_proj", "weight"),
    ("gate_proj", "weight_scale_inv"), ("up_proj", "weight_scale_inv"),
    ("down_proj", "weight"), ("down_proj", "weight_scale_inv"),
)
SHAPES = ((512, 2048), (512, 2048), (4, 16), (4, 16), (2048, 512), (16, 4))
WIDTHS = (2**20, 2**20, 256, 256, 2**20, 256)
assert sum(WIDTHS) == sum(SIZES) == EXPERT and STRIDE == 769 * PAGE


@dataclass(frozen=True)
class Layout:
    gpu_slots: int
    warm_slots: int

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.gpu_slots, self.warm_slots)):
            raise ValueError("Invalid slot count")
        if self.gpu_slots + self.warm_slots > SLOTS:
            raise ValueError("More slots than experts")

    @property
    def warm_offset(self):
        return self.gpu_slots * STRIDE

    @property
    def end(self):
        return self.gpu_slots + self.warm_slots

    @property
    def cold_slots(self):
        return SLOTS - self.end

    def source(self, rank):
        if type(rank) is not int or not 0 <= rank < SLOTS:
            raise ValueError(rank)
        if rank < self.gpu_slots:
            return "gpu", rank
        if rank < self.end:
            return "warm", (rank - self.gpu_slots) * STRIDE
        return "file", rank * STRIDE
