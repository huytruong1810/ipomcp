import subprocess
import sys

from ipomdp.infra.resources import process_rss_mb

# In a fresh interpreter: in the test process the block can reuse memory that earlier tests freed and that is still resident.
GROWTH = ("from ipomdp.infra.resources import process_rss_mb; before = process_rss_mb(); block = bytearray(64 * 2**20); "
          "block[::4096] = b'x' * len(block[::4096]); print(before, process_rss_mb())")


def test_process_rss_is_positive_and_grows_with_allocation():
    assert process_rss_mb() > 0
    before, after = map(float, subprocess.run([sys.executable, "-c", GROWTH], capture_output=True, text=True, check=True).stdout.split())
    assert before > 0
    assert after > before + 32
