"""Sequential SSD bandwidth with the page cache bypassed (macOS F_NOCACHE).

Usage: python scripts/ssd_bandwidth.py [directory] [GiB]
The directory picks the drive (default: the system temp dir, i.e. the
internal SSD); pass a folder on an external drive to measure that one.
Writes and then deletes one test file.
"""
import fcntl
import os
import sys
import tempfile
import time

F_NOCACHE = 48  # macOS: bypass the unified buffer cache for this file descriptor


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else tempfile.gettempdir()
    gib = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    n, blk = gib << 30, 64 << 20
    buf = os.urandom(blk)
    path = os.path.join(folder, "ssd_bandwidth_test.bin")
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        t = time.perf_counter()
        for _ in range(n // blk):
            os.write(fd, buf)
        os.fsync(fd)
        w = time.perf_counter() - t
        os.close(fd)
        fd = os.open(path, os.O_RDONLY)
        fcntl.fcntl(fd, F_NOCACHE, 1)
        t = time.perf_counter()
        while os.read(fd, blk):
            pass
        r = time.perf_counter() - t
        os.close(fd)
    finally:
        if os.path.exists(path):
            os.remove(path)
    print(f"{folder}: {gib} GiB sequential, page cache bypassed: "
          f"write {n / w / 1e9:.1f} GB/s, read {n / r / 1e9:.1f} GB/s")


if __name__ == "__main__":
    main()
