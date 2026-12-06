import threading
import time

import pyarrow as pa
import pyarrow.parquet as pq

from fake_bucket import Bucket
from viam_training_kit.cache import cache_key, fetch_or_build


def make(dest):
    (dest / "meta").mkdir(parents=True, exist_ok=True)
    (dest / "meta" / "info.json").write_text("{}")


def test_concurrent_jobs_build_once(tmp_path):
    bucket, builds, outcomes = Bucket(), [], []

    def build(dest):
        builds.append(1)
        time.sleep(0.3)
        make(dest)

    def job(i):
        dest = tmp_path / str(i)
        outcomes.append(fetch_or_build(bucket, "k", dest, build, job_id=f"job-{i}", wait_s=5, poll_s=0.05))
        assert (dest / "meta" / "info.json").exists()

    threads = [threading.Thread(target=job, args=(i,)) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(builds) == 1 and sorted(outcomes) == ["built", "hit", "hit", "hit"]


def test_stale_lock_is_taken_over(tmp_path):
    bucket = Bucket()
    bucket.put("k/_LOCK", "dead-job", age_s=120)
    out = fetch_or_build(bucket, "k", tmp_path, make, job_id="me", wait_s=1, stale_s=60, poll_s=0.05)
    assert out == "built" and "k/_COMPLETE" in bucket.objs


def test_own_lock_from_a_restarted_run_is_taken_over_at_once(tmp_path):
    bucket = Bucket()
    bucket.put("k/_LOCK", "me")
    out = fetch_or_build(bucket, "k", tmp_path, make, job_id="me", wait_s=1, stale_s=600, poll_s=0.05)
    assert out == "built"


def test_gives_up_waiting_and_builds_locally(tmp_path):
    bucket = Bucket()
    bucket.put("k/_LOCK", "other")
    out = fetch_or_build(bucket, "k", tmp_path, make, job_id="me", wait_s=0.2, stale_s=60, poll_s=0.05)
    assert out == "local" and "k/_COMPLETE" not in bucket.objs


def test_hit_restores_nested_files(tmp_path):
    bucket = Bucket()
    fetch_or_build(bucket, "k", tmp_path / "a", make, job_id="a", wait_s=1)
    assert fetch_or_build(bucket, "k", tmp_path / "b", make, job_id="b", wait_s=1) == "hit"
    assert (tmp_path / "b" / "meta" / "info.json").read_text() == "{}"


def test_key_ignores_row_order_but_not_settings(tmp_path):
    t = pa.table({"id": [3, 1, 2], "path": ["c", "a", "b"]})
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    pq.write_table(t, a)
    pq.write_table(t.take([2, 0, 1]), b)
    assert cache_key([a], {"fps": 10}) == cache_key([b], {"fps": 10})
    assert cache_key([a], {"fps": 10}) != cache_key([a], {"fps": 5})


def test_a_slow_build_keeps_its_lock_past_stale_s(tmp_path):
    bucket, builds, outcomes = Bucket(), [], []

    def build(dest):
        builds.append(1)
        time.sleep(1.0)  # five times stale_s: only the heartbeat keeps the lock fresh
        make(dest)

    def job(i):
        outcomes.append(fetch_or_build(bucket, "k", tmp_path / str(i), build, job_id=f"job-{i}",
                                       wait_s=5, stale_s=0.2, poll_s=0.02))

    threads = [threading.Thread(target=job, args=(i,)) for i in range(3)]
    threads[0].start()
    time.sleep(0.1)
    [t.start() for t in threads[1:]]
    [t.join() for t in threads]
    assert len(builds) == 1 and sorted(outcomes) == ["built", "hit", "hit"]
