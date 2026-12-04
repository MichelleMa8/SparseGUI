"""Released artifacts on the Hugging Face Hub and how to fetch them.

    M-Ma/SparseGUI-Indexer   trained Indexer checkpoints, one folder per backbone
    M-Ma/GUI-LongDep         the long-range dependency benchmark (dataset)

Every loader in this package takes either a local path or one of these Hub ids; a Hub id is
downloaded once into the Hugging Face cache (``HF_HOME``) with ``huggingface_hub``.
"""
from __future__ import annotations

from pathlib import Path

INDEXER_REPO = "M-Ma/SparseGUI-Indexer"
INDEXER_SUBFOLDER = "evocua-8b-20260105"      # the EvoCUA-8B-20260105 checkpoint
DEFAULT_INDEXER = f"{INDEXER_REPO}/{INDEXER_SUBFOLDER}"
GUI_LONGDEP_REPO = "M-Ma/GUI-LongDep"


def _split_repo(spec: str) -> tuple[str, str | None]:
    """``org/name[/subfolder...]`` -> (``org/name``, subfolder or None)."""
    parts = spec.strip("/").split("/")
    if len(parts) < 2 or not all(parts):
        raise FileNotFoundError(f"{spec!r} is neither a local path nor a Hub id (org/name)")
    return "/".join(parts[:2]), ("/".join(parts[2:]) or None)


def resolve_indexer(spec: str | Path, revision: str | None = None) -> Path:
    """A local Indexer checkpoint for ``spec``.

    ``spec`` is a local ``.pt`` file (written by ``scripts/train_indexer.py``), a local
    checkpoint folder (``config.json`` + ``model.safetensors``) or a Hub id
    ``M-Ma/SparseGUI-Indexer[/<backbone folder>]`` (default folder: `INDEXER_SUBFOLDER`).
    From the Hub only the requested folder is downloaded.
    """
    path = Path(spec)
    if path.exists():
        return path
    repo, sub = _split_repo(str(spec))
    sub = sub or INDEXER_SUBFOLDER
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(repo, revision=revision, allow_patterns=[f"{sub}/*"]))
    path = root / sub
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"{repo} has no checkpoint folder {sub!r}")
    return path


def resolve_dataset(spec: str | Path = GUI_LONGDEP_REPO, revision: str | None = None) -> Path:
    """A local copy of a Hub dataset (default: GUI-LongDep), or ``spec`` if it is a path."""
    path = Path(spec)
    if path.exists():
        return path
    repo, sub = _split_repo(str(spec))
    if sub:
        raise ValueError(f"give the dataset id without a subfolder, got {spec!r}")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, repo_type="dataset", revision=revision))
