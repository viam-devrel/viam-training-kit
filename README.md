# viam-training-kit

Helpers for writing [Viam custom training scripts](https://docs.viam.com/data-ai/train/train/) that don't waste
billed GPU time. It started with the parts every robot-policy script ended up rewriting: a dataset cache that
converts once per sweep, fast copies of images off the `/gcs` mount, and registry package downloads.

```sh
pip install "viam-training-kit @ git+https://github.com/viam-devrel/viam-training-kit"   # until the PyPI release
```

In a training script, list it in `setup.py`:

```python
setup(name="my-training", packages=find_packages(),
      install_requires=["viam-training-kit @ git+https://github.com/viam-devrel/viam-training-kit"])
```

It is pure Python and depends only on `google-cloud-storage` and `pyarrow`, which the training containers
already have. Installing it takes seconds of job time. Extras: `[registry]` (viam-sdk, for `registry`) and
`[video]` (av and numpy, for `env.choose_vcodec`).

## What a training job looks like

Viam runs `python3 -m model.training` from your uploaded package on a Vertex AI machine:

- **Inputs** arrive as file arguments. Classification and detection datasets get `--dataset_file`; sequence
  datasets get `--sequences_file`, `--tabular_data_file` and `--binary_data_file`, three Parquet files the
  platform writes for each job. Image paths inside them point at `/gcs/viam-data-<org>/...`.
- **Custom arguments** arrive as `--key=value`, sometimes with shell quotes still on: use `args.unquote`,
  `args.words` and `args.shell_words`.
- **Output:** everything under `--model_output_directory` (`/gcs/viam-custom-training-<org>/...`) is published
  as the model version. Write only the model there. `model_metrics.json` in that directory is charted on the
  model's page (`metrics.write_model_metrics`).
- **Credentials:** the job's default credentials can read the org's data bucket and administer its
  `viam-custom-training-<org>` bucket. `API_KEY` and `API_KEY_ID` are set for Viam API calls.

## Making jobs cheaper and faster

1. **Install dependencies in the container, not at job time.** Each `pip install` in `setup.py` runs on billed
   GPU time. Build a custom container with your heavy dependencies, and keep `install_requires` for small
   pure-Python packages like this one.
2. **Copy images off the mount before reading them.** Each read through `/gcs` costs a network round trip;
   reading 70k images that way took hours. `gcs.download_images(paths, dest)` copies them with the transfer
   manager and returns local paths in the same order.
3. **Convert once per sweep.** A sweep submits N jobs on one dataset, and each job converts it again unless you
   cache the result. `cache.fetch_or_build` does that (see below).
4. **Check the machine before the long steps.** Call `env.gpu_count()` first, so the device, or why there
   isn't one, shows at the top of the log. Use `env.small_shm()` to catch Docker's 64 MB `/dev/shm`, which
   kills data-loader workers. Use `env.choose_vcodec("auto")` to pick a video codec that actually opens.
   NVENC can be listed and still fail.
5. **Expect queue time.** Most of a job's wait is Vertex finding a GPU: it retries provisioning in 5-minute
   rounds before falling back to another GPU type. That time isn't spent in your script, so a faster script
   doesn't shorten it.

## Converting a dataset once per sweep

```python
from pathlib import Path
from viam_training_kit import cache, gcs

parquets = [args.sequences_file, args.tabular_data_file, args.binary_data_file]
key = cache.cache_key(parquets, {"fps": args.fps, "cameras": args.cameras, "converter": CONVERTER_VERSION})
bucket = gcs.client().bucket(gcs.bucket_from_mount(args.model_output_directory))
outcome = cache.fetch_or_build(bucket, f"_cache/lerobot/{key}", Path("/tmp/dataset"), convert)
# outcome: "hit" (downloaded), "built" (converted and published) or "local" (converted, not published)
```

- **The key** is a hash of the inputs' rows, sorted, plus your settings. Every job gets its own copy of the
  Parquet files, and the rows can come back in a different order, so hashing the raw bytes would miss. Put
  every setting that changes the output into the settings, including your converter's version.
- **Building once:** the first job to create `_LOCK` (a write that only succeeds if the object doesn't exist)
  converts, uploads, and writes `_COMPLETE` last. While it converts, it refreshes the lock every `stale_s / 3`,
  so conversions may take longer than `stale_s`. Other jobs wait for `_COMPLETE` and download it. A lock that
  went unrefreshed for `stale_s`, or one holding the job's own ID (Vertex restarts a crashed script under the same
  job), is taken over. If `wait_s` runs out, the job converts locally and doesn't publish.
- **Where it lives:** `_cache/` in the org's training bucket, never under `--model_output_directory`. Nothing
  removes old entries, so add a lifecycle rule on that prefix, or delete it yourself.

Measured on a 50-sequence, 6,298-frame dataset with four jobs submitted at once: one job built the dataset, and
the other three got it from the cache in 0.4–0.5 s. A job that crashed holding the lock was taken over by the
next job, and a run Vertex restarted after a crash took over its own lock straight away.

## Other modules

- `registry.download_package("viam:<org>/<name>@<version>", dest)`: download and unpack a registry ML model
  package inside a job, for example a base checkpoint. It uses the job's `API_KEY`/`API_KEY_ID`.
- `metrics.write_model_metrics(output_dir, rows, keys)`: write `model_metrics.json`. It keeps only finite
  numbers, as lists, because Viam drops anything else and its JSON parse fails on NaN.

## Development

```sh
python -m venv .venv && .venv/bin/pip install -e '.[test,registry,video]'
.venv/bin/python -m pytest -q
```
