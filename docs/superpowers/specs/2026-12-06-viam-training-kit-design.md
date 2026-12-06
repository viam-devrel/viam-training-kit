# viam-training-kit design

## Goal

A small Python package of the helpers every Viam custom training script ends up rewriting, starting with a
cache that converts a dataset once per sweep instead of once per job. Its README is the guide to writing an
efficient training script.

## Evidence

The `devrel:cache-probe` jobs (2026-12-06, sweep dataset `6b0f8da7831663dee88b70e7`, 50 sequences, 6,298 frames):

- Four jobs, empty cache: one `built`, three `hit` in 0.4–0.5 s. Every job computed the same key.
- The raw bytes of `binary_data.parquet` differed between jobs (row order), while the sorted-row hash matched.
  So the key has to be computed from sorted rows.
- A job that took the lock and crashed left no `_COMPLETE`. The next job took over the lock once it was stale
  and built the dataset.
- Vertex restarted the crashed script, and that run outlived the job's FAILED status. A restarted run must
  treat its own lock as abandoned instead of waiting for it to go stale.

## Modules

| Module | Source | What it does |
|---|---|---|
| `cache` | cache-probe `dataset_cache.py` | `cache_key`, `fetch_or_build`: content-keyed, built once, stored in the org bucket |
| `gcs` | lerobot-training `cloud.py` | `bucket_from_mount`, `client`, `download_images` (copy `/gcs` images to local disk) |
| `registry` | lerobot-training `viam_package.py` | `parse_ref`, `package_url`, `download_package` for `viam:<org>/<name>@<version>` |
| `args` | lerobot-training `args.py` | `unquote`, `words`, `shell_words` for Viam's `--key=value` custom arguments |
| `env` | lerobot-training `cloud.py` | `choose_vcodec`, `small_shm`, `gpu_count` |
| `metrics` | lerobot-training `metrics.py` | `model_metrics`, `write_model_metrics` for the `model_metrics.json` that Viam charts |

Code tied to LeRobot stays in lerobot-training: policies, packaging, early stop, state augmentation and launch.

## Cache protocol

Objects live at `<prefix>/` in the org's `viam-custom-training-<org>` bucket. The default prefix is `_cache/<name>/<key>/`.

1. If `_COMPLETE` exists, download the files listed in it and return `"hit"`.
2. Create `_LOCK` with `if_generation_match=0`; its body is the job ID. The job that gets the lock builds,
   uploads, writes `_COMPLETE` last, and returns `"built"`.
3. The other jobs poll for `_COMPLETE` until `wait_s` runs out. A lock older than `stale_s`, or one holding this
   job's own ID (a run Vertex restarted), is deleted by generation and taken over.
4. If `wait_s` runs out, the job builds locally, doesn't publish, and returns `"local"`.

The key is a sha256 over the sorted rows of each Parquet file plus the settings as sorted JSON. Callers put
every setting that changes the output, including the converter version, into the settings.

## Dependencies

Required: `google-cloud-storage`, `pyarrow`. Optional extras: `registry` (`viam-sdk`) and `video` (`av`,
`numpy`). `gpu_count` imports torch only when it is called. Python 3.10 or later.

## Distribution

PyPI as `viam-training-kit`, listed in a script's `install_requires`. It is pure Python, so a job installs it
in seconds. Until the first release, use `git+https://github.com/viam-devrel/viam-training-kit`.

## Testing

pytest in GitHub Actions:

- an in-memory bucket with generation preconditions: concurrent jobs build once, a stale lock is taken over,
  a lock holding the job's own ID is taken over, and a job that runs out of time builds locally;
- the key ignores row order;
- the ported registry, args, env and metrics tests.

## Follow-up

A PR to viam-lerobot-training that imports these modules and turns the cache on by default
(`--no_dataset_cache` turns it off).
