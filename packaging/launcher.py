"""PyInstaller entry point.

The GUI module (``phloemetry/ui/app.py``) uses package-relative imports, so it must
be imported *as part of the package* — running it directly as the frozen entry
script would make it ``__main__`` with no parent package and the relative imports
would fail. This launcher imports it properly instead.
"""

import sys

from phloemetry.ui.app import main

if __name__ == "__main__":
    sys.exit(main())
