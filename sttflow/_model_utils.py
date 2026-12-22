"""Local model lookup and atomic downloads into the XDG cache."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def has_model(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def require_model(path: Path) -> Path:
    if not has_model(path):
        raise ValueError(f"Missing or empty model file: {path}")
    return path


def download_model(url: str, path: Path) -> Path:
    if has_model(path):
        return path

    temporary = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as target:
            temporary = Path(target.name)
            with urlopen(url, timeout=30) as source:
                copyfileobj(source, target)
                expected_size = source.headers.get("Content-Length")
                if expected_size is not None and target.tell() != int(expected_size):
                    raise OSError("Incomplete model download")
        require_model(temporary).replace(path)
        return path
    except Exception as error:
        raise RuntimeError(f"Could not download model to {path}: {error}") from error
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
