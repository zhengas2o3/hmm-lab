"""Allow ``python -m hmm_lab`` as an alias for the ``hmm-lab`` CLI."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
