"""Stage related outputs next to their destination until computation succeeds."""

from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def staging_directory(parent: Path):
    # A regular directory inherits the project's Windows ACL. A temporary
    # directory with a private ACL may be unreadable by a sandboxed process.
    stage = parent / f".indoor-nav-{uuid4().hex}"
    stage.mkdir(parents=True)
    try:
        yield stage
    finally:
        for path in stage.iterdir():
            path.unlink()
        stage.rmdir()
