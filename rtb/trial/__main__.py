"""`python -m rtb.trial`: a trial's world, served in this process (world.py)."""

import sys

from .world import main

if __name__ == "__main__":
    sys.exit(main())
