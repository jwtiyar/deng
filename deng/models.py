"""Read-only discovery of CTranslate2 checkpoints produced by kurdish-asr."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASR_ROOT = PROJECT_ROOT.parent / "kurdish-asr"
_REQUIRED_FILES = ("config.json", "model.bin", "vocabulary.json")


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    name: str
    modified: float


def _from_directory(path: Path, root: Path | None = None) -> Checkpoint | None:
    try:
        if path.is_symlink() or not path.is_dir():
            return None
        resolved = path.resolve(strict=True)
        if root is not None and resolved.parent != root.resolve(strict=True):
            return None
        for filename in _REQUIRED_FILES:
            candidate = resolved / filename
            if candidate.is_symlink() or not candidate.is_file():
                return None
            if candidate.resolve(strict=True).parent != resolved:
                return None
        modified = (resolved / "model.bin").stat().st_mtime
    except (OSError, RuntimeError):
        return None
    return Checkpoint(resolved, resolved.name, modified)


def find_latest_checkpoint(asr_root: Path = DEFAULT_ASR_ROOT) -> Checkpoint:
    """Return the newest valid direct ct2-ckb* child, ignoring symlinks."""
    root = Path(asr_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise FileNotFoundError(f"ASR root is not a directory: {root}")
    candidates = []
    for path in root.iterdir():
        if not path.name.startswith("ct2-ckb"):
            continue
        checkpoint = _from_directory(path, root)
        if checkpoint is not None:
            candidates.append(checkpoint)
    if not candidates:
        raise FileNotFoundError(f"No valid ct2-ckb* checkpoint in {root}")
    return max(candidates, key=lambda item: (item.modified, item.name))


def resolve_checkpoint(
    explicit: Path | None,
    asr_root: Path = DEFAULT_ASR_ROOT,
) -> Checkpoint:
    """Validate a trusted CLI override, or discover the latest checkpoint."""
    if explicit is None:
        return find_latest_checkpoint(asr_root)
    checkpoint = _from_directory(Path(explicit).expanduser())
    if checkpoint is None:
        raise FileNotFoundError(f"Invalid CTranslate2 checkpoint: {explicit}")
    return checkpoint
