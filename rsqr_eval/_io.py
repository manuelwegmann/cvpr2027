"""Reading scans off the shared filesystem, with retries.

The scans lived on Hendrix's home filesystem, an Isilon NFS mount that intermittently reported existing
files as missing. On 2026-10-05..07 that killed four QAT runs, on two different nodes
(hendrixgpu22fl and hendrixgpu03fl), each time with `FileNotFoundError` on a scan that
was on disk before and after -- one of them 14 h into training. Excluding a node does not
help when the fault is the mount, so the read itself retries.

Only `OSError` is retried (FileNotFoundError, stale handles, EIO). A file that is really
gone still fails, after the last attempt, with the original error. Every retry is printed
to stderr so a log shows the fault happened even when the run survives it.

Retrying cannot change a result: the same bytes are read, just later.
"""

import os
import sys
import time

# 5 attempts, waiting 2, 4, 8, 16 s between them: ~30 s before giving up, against a job
# that would otherwise be lost entirely. Overridable for tests and for a worse day.
ATTEMPTS = int(os.environ.get("RSQR_IO_ATTEMPTS", "5"))
BASE_DELAY = float(os.environ.get("RSQR_IO_DELAY", "2"))


def with_retry(fn, what, attempts=None, base_delay=None, sleep=time.sleep):
    """Call `fn()`, retrying on OSError with exponential backoff.

    `what` names the thing being read, for the log line.
    """
    attempts = ATTEMPTS if attempts is None else attempts
    base_delay = BASE_DELAY if base_delay is None else base_delay
    for k in range(1, attempts + 1):
        try:
            return fn()
        except OSError as e:
            if k == attempts:
                raise
            wait = base_delay * 2 ** (k - 1)
            print(f"[io] read failed ({type(e).__name__}: {e}) for {what}; attempt "
                  f"{k}/{attempts}, retrying in {wait:g}s", file=sys.stderr, flush=True)
            sleep(wait)
