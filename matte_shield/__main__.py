"""Allow `python -m matte_shield` invocation."""

import sys
from .cli import main

if __name__ == "__main__":
    sys.exit(main())
