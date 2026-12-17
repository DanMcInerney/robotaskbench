"""`python -m rtb.trial`: a trial's world, served in this process (rtb/trial/world.py, whose text has its options)."""

import sys

from .world import main

if __name__ == "__main__":
    sys.exit(main())
