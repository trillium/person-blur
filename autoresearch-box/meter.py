#!/usr/bin/env python3
"""Runs a benchmark and adds the box's own readings of it, for a project whose bench reports
only its metric:

    python3 autoresearch-box/meter.py <bench command> [args...]

After the command's own output it prints three METRIC lines, which the experiment log keeps beside
the primary metric of every experiment:

    METRIC box_cpu_s=...        user plus system CPU seconds of the command and its children
    METRIC box_peak_rss_mb=...  peak resident memory of the largest single process, in MiB
    METRIC box_wall_s=...       wall-clock seconds

They come from getrusage(RUSAGE_CHILDREN), so they count only processes that were waited for:
a daemon the bench leaves running is not in them. Compare them only with readings from the same
box on the same night; another machine of the same kind reads differently. The exit status is
the command's own.
"""
import resource
import subprocess
import sys
import time

if len(sys.argv) < 2:
    sys.exit("usage: meter.py <command> [args...]")
start = time.monotonic()
status = subprocess.call(sys.argv[1:])
wall = time.monotonic() - start
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
# ru_maxrss is bytes on macOS and KiB on Linux.
rss_mib = usage.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
sys.stdout.flush()
print(f"METRIC box_cpu_s={usage.ru_utime + usage.ru_stime:.3f}")
print(f"METRIC box_peak_rss_mb={rss_mib:.1f}")
print(f"METRIC box_wall_s={wall:.3f}")
sys.exit(status if status >= 0 else 128 - status)
