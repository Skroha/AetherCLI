"""Model downloader for Aether-3b GGUF.

Downloads the fine-tuned Aether-3b model from Hugging Face directly into
~/.aether-cli/models/ with resume support and live progress reporting.
"""
from __future__ import annotations

import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

MODEL_URL = "https://huggingface.co/rohan44/aether-3b-gguf/resolve/main/aether_3b_v3.gguf"
MODEL_DIR = Path.home() / ".aether-cli" / "models"
MODEL_PATH = MODEL_DIR / "aether_3b_v3.gguf"
PART_PATH = MODEL_DIR / "aether_3b_v3.gguf.part"
MIN_MODEL_SIZE = 500 * 1024 * 1024  # 500 MB minimum


class ModelDownloader:
    """Download Aether-3b GGUF with resume + progress."""

    def __init__(
        self,
        url: str = MODEL_URL,
        dest: Path = MODEL_PATH,
        on_progress: Callable[[dict], None] | None = None,
    ) -> None:
        self.url = url
        self.dest = Path(dest)
        self.part_path = self.dest.with_suffix(self.dest.suffix + ".part")
        self.on_progress = on_progress
        self._stop = False

    def is_model_present(self) -> bool:
        """Check if model exists and is non-empty (>500 MB)."""
        try:
            return self.dest.exists() and self.dest.stat().st_size >= MIN_MODEL_SIZE
        except OSError:
            return False

    def get_model_size(self) -> int:
        """Return model file size in bytes (0 if missing)."""
        try:
            return self.dest.stat().st_size
        except OSError:
            return 0

    def stop(self) -> None:
        """Signal the download to stop (checked between chunks)."""
        self._stop = True

    def _emit(self, status: str, downloaded: int = 0, total: int = 0) -> None:
        if self.on_progress:
            pct = int(downloaded * 100 / total) if total else 0
            self.on_progress({
                "status": status,
                "downloaded_bytes": downloaded,
                "total_bytes": total,
                "percent": max(0, min(100, pct)),
            })

    def download(self) -> bool:
        """Stream-download the model with resume support.

        Returns True on success, False on failure/cancellation.
        """
        if self.is_model_present():
            self._emit("done", self.get_model_size(), self.get_model_size())
            return True

        self.dest.parent.mkdir(parents=True, exist_ok=True)

        # Determine resume position
        resume_from = 0
        if self.part_path.exists():
            try:
                resume_from = self.part_path.stat().st_size
            except OSError:
                resume_from = 0

        headers = {}
        if resume_from > 0:
            headers["Range"] = f"bytes={resume_from}-"

        req = urllib.request.Request(self.url, headers=headers, method="GET")
        downloaded = resume_from

        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                # Handle 206 Partial Content or 200 OK
                if resp.status not in (200, 206):
                    self._emit(f"error: HTTP {resp.status}")
                    return False

                total = resp.length
                if total is None or total <= 0:
                    # Try Content-Range for total
                    cr = resp.headers.get("Content-Range", "")
                    if "/" in cr:
                        try:
                            total = int(cr.split("/")[-1])
                        except ValueError:
                            total = 0

                if total and resume_from >= total:
                    # Already complete
                    self.part_path.replace(self.dest)
                    self._emit("done", total, total)
                    return True

                # Open .part file for append (or write)
                mode = "ab" if resume_from > 0 else "wb"
                with open(self.part_path, mode) as f:
                    self._emit("downloading", downloaded, total or 0)
                    chunk_size = 1024 * 1024  # 1 MB chunks
                    last_emit = time.monotonic()

                    while not self._stop:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)

                        # Throttle progress emits to ~10/sec
                        now = time.monotonic()
                        if now - last_emit >= 0.1:
                            self._emit("downloading", downloaded, total or 0)
                            last_emit = now

                    # Final flush
                    f.flush()
                    os.fsync(f.fileno())

            if self._stop:
                self._emit("cancelled", downloaded, total or 0)
                return False

            # Atomic rename .part -> final
            os.replace(self.part_path, self.dest)
            self._emit("done", downloaded, total or downloaded)
            return True

        except urllib.error.HTTPError as exc:
            self._emit(f"error: HTTP {exc.code}")
            return False
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._emit(f"error: {exc}")
            return False
        except BaseException:
            self._emit("error: interrupted")
            return False


def download_model(
    on_progress: Callable[[dict], None] | None = None,
    url: str = MODEL_URL,
    dest: Path = MODEL_PATH,
) -> bool:
    """Convenience function: download model in a background thread.

    Returns True if already present or download started successfully.
    """
    downloader = ModelDownloader(url=url, dest=dest, on_progress=on_progress)

    if downloader.is_model_present():
        if on_progress:
            size = downloader.get_model_size()
            on_progress({
                "status": "done",
                "downloaded_bytes": size,
                "total_bytes": size,
                "percent": 100,
            })
        return True

    # Run in background thread
    thread = threading.Thread(target=downloader.download, daemon=True)
    thread.start()
    return True


def get_model_path() -> Path:
    """Return the expected model path."""
    return MODEL_PATH


def ensure_model_dir() -> None:
    """Ensure the model directory exists."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


# Module-level convenience functions
def is_model_present() -> bool:
    """Check if model exists and is non-empty (>500 MB)."""
    try:
        return MODEL_PATH.exists() and MODEL_PATH.stat().st_size >= MIN_MODEL_SIZE
    except OSError:
        return False


def get_model_size() -> int:
    """Return model file size in bytes (0 if missing)."""
    try:
        return MODEL_PATH.stat().st_size
    except OSError:
        return 0
