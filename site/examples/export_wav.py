"""Convert one completed local engine request to a mono, 44.1 kHz float WAV."""
from pathlib import Path
import argparse
import json
import numpy as np
import soundfile as sf

def export(folder,index,dest):
    rows=json.loads((folder/"report.json").read_text(encoding="utf-8"))["outputs"]
    if not 0<=index<len(rows):
        raise ValueError("Request index out of bounds")
    row=rows[index]
    name=f"request_{index:04d}"
    if row["name"]!=name or row["sample_rate"]!=44100 or row["finish"] not in ("eos","length"):
        raise ValueError("Unexpected report schema")
    if row["finish"]=="length":
        raise ValueError("Length cap reached. Review the line or split it before delivery.")
    pcm=np.load(folder/(name+"_pcm.npy"),allow_pickle=False)
    if pcm.dtype!=np.float32 or pcm.ndim!=1 or not 1<=row["frames"]<=192:
        raise ValueError("Expected mono float32 audio with a valid frame count")
    if len(pcm)!=2048*row["frames"] or not np.isfinite(pcm).all():
        raise ValueError("Invalid sample count or non-finite value")
    if dest.suffix.lower()!=".wav":
        raise ValueError("Output must have a .wav extension")
    with dest.open("x+b") as f:
        sf.write(f,pcm,44100,format="WAV",subtype="FLOAT")
    check,rate=sf.read(dest,dtype="float32")
    if rate!=44100 or check.tobytes()!=pcm.tobytes():
        raise ValueError("WAV readback mismatch")
    print(f"{dest.name}  {len(pcm)} samples  {len(pcm)/44100:.3f} s  44100 Hz  float32")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("index",type=int)
    parser.add_argument("output",type=Path)
    a=parser.parse_args()
    export(a.folder,a.index,a.output)
