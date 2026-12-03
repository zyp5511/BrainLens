"""Serve a single verified local camera segment with byte-range seeking."""

import os
import re
from contextlib import contextmanager

from .models import ToolkitError
from .video_sync import ResolvedVideoMedia


def _range(header: str | None, size: int) -> tuple[int, int, int]:
    if header is None:
        return 200, 0, size
    match = re.fullmatch(r"bytes=(\d{0,24})-(\d{0,24})", header.strip(), re.IGNORECASE)
    if match and size and any(match.groups()):
        start, end = match.groups()
        if not start:
            suffix = int(end)
            if suffix > 0:
                return 206, max(0, size - suffix), size
        else:
            first = int(start)
            stop = min(size, int(end) + 1) if end else size
            if first < stop:
                return 206, first, stop
    return 416, 0, 0


def _matches(fd, media):
    st = os.fstat(fd)
    return (
        st.st_dev,
        st.st_ino,
        st.st_size,
        st.st_mtime_ns,
        st.st_ctime_ns,
    ) == media.stat_signature


@contextmanager
def video_response(media: ResolvedVideoMedia, range_header: str | None):
    """Pin the file descriptor before headers and stop streaming if the media changes."""
    try:
        fd = os.open(media.resolved_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError as exc:
        raise ToolkitError(
            "video_source_changed", "The local video changed before playback."
        ) from exc
    with os.fdopen(fd, "rb") as source:
        if not _matches(fd, media):
            raise ToolkitError(
                "video_source_changed",
                "The local video differs from the selected segment.",
            )
        status, start, stop = _range(range_header, media.file_size_bytes)
        headers = {
            "Accept-Ranges": "bytes",
            "X-Content-Type-Options": "nosniff",
            "Cross-Origin-Resource-Policy": "same-origin",
        }
        if status == 206:
            headers["Content-Range"] = (
                f"bytes {start}-{stop - 1}/{media.file_size_bytes}"
            )
        elif status == 416:
            headers["Content-Range"] = f"bytes */{media.file_size_bytes}"
        source.seek(start)

        def chunks():
            remaining = stop - start
            while remaining:
                block = source.read(min(256 * 1024, remaining))
                if not block or not _matches(fd, media):
                    break
                yield block
                remaining -= len(block)

        yield status, stop - start, headers, chunks()
