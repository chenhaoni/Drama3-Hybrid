"""Launch Studio over stdio from an arbitrary MCP host working directory."""
import os
from pathlib import Path
import sys


def run() -> int:
    root = Path(__file__).resolve().parent
    os.chdir(root)
    sys.path.insert(0, str(root))
    from studio_web.mcp_server import main

    return main()


if __name__ == "__main__":
    raise SystemExit(run())
