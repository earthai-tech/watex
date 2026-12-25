"""Where the packaged program begins."""

import os
import sys


def free_others() -> None:
    """Let the programs that SBC opens use their own libraries.

    On Linux, PyInstaller sends every program to the libraries of SBC,
    and a browser can then stop at its start.
    """
    if sys.platform != "linux":
        return
    before = os.environ.pop("LD_LIBRARY_PATH_ORIG", None)
    if before is not None:
        os.environ["LD_LIBRARY_PATH"] = before
    else:
        os.environ.pop("LD_LIBRARY_PATH", None)


if __name__ == "__main__":
    free_others()
    from sbc.app import main

    raise SystemExit(main())
