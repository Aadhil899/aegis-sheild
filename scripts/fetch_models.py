"""Download and verify engine weights from their original publishers.

  python scripts/fetch_models.py            # everything the app uses (about 1.2 GB with the swapper)
  python scripts/fetch_models.py --core     # only what Scan, the extension and Verify need
  python scripts/fetch_models.py scrfd arcface
"""
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))   # run from anywhere, no PYTHONPATH needed

import argparse

from aegis.models import registry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("keys", nargs="*", help="model keys (default: all)")
    ap.add_argument("--core", action="store_true", help="skip optional engines (swapper, held-out encoders, neural face check)")
    ap.add_argument("--skip-swapper", action="store_true", help="skip the 555 MB inswapper test model")
    a = ap.parse_args()
    keys = a.keys or [k for k, s in registry.SPECS.items() if not (a.core and s.optional) and not (a.skip_swapper and k == "inswapper")]
    for k in keys:
        s = registry.SPECS[k]
        if registry.is_installed(k):
            print(f"ok       {k}")
            continue
        print(f"fetching {k}: {s.title} ({s.size / 1e6:.0f} MB) from {s.url}")
        last = [0]
        def prog(label, done, total):
            if total and done - last[0] > 20e6:
                last[0] = done; print(f"   {done / 1e6:.0f}/{total / 1e6:.0f} MB")
        registry.ensure(k, prog)
        print(f"verified {k}")


if __name__ == "__main__":
    main()
