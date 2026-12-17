"""Runs vigil/run.py with SAM 2.1 or SeC as the tracker (TRANSFER_TRACKER=sam2|sec); arguments are passed through."""

import os
import sys


def main():
    tracker = os.environ.get("TRANSFER_TRACKER", "")
    if tracker not in ("sam2", "sec"):
        sys.exit(f"TRANSFER_TRACKER must be sam2 or sec (got {tracker!r})")
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    import sam3_tracker

    if tracker == "sam2":
        from sam2_adapter import build_sam2_tracker as build
    else:
        from sec_adapter import build_sec_tracker as build

    # Must happen before run.py is imported: run.py binds build_tracker at import time.
    sam3_tracker.build_tracker = build
    import run

    run.main()


if __name__ == "__main__":
    main()
