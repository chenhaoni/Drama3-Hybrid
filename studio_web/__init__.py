"""Local Studio Web UI for Drama 3 Hybrid Engine (study.engine_v2).

Non-invasive FastAPI + Uvicorn studio workbench:
- Zero modifications to frozen study.engine_v2 / lab / checkpoint files.
- Controller process stays CUDA-free; synthesis runs in a dedicated single-owner
  subprocess (studio_web.worker) enforcing strict serial Session ownership.
- Reference audio import runs through the official isolated CUDA subprocess
  (study.engine_v2.reference.save_reference) only while the engine is unloaded.
"""

__version__ = "1.0.0"
