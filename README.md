# geolab-gpu

`geolab-gpu` is the GPU-enabled image for [EarthScope's GeoLab JupyterHub](https://www.earthscope.org/data/geolab/): a reproducible computing environment for GPU-accelerated geophysical data analysis and machine learning. It has the same configuration as EarthScope's `geolab-base` image (the Ubuntu-based Pangeo image, a curated conda environment, EarthScope tools, JupyterLab extensions, and security updates), plus an NVIDIA driver, CUDA, GPU-accelerated Python packages, and a seismic phase-association and location toolkit.

More details on GeoLab can be found in the [GeoLab documentation](https://docs.earthscope.org/geolab).

## What's in the image

Everything in `geolab-base`: EarthScope tools (`earthscope-sdk`, `earthscope-cli`), geophysics (ObsPy, DASCore, ObsPlus, GMT, PyGMT), geospatial (Cartopy, GeoPandas, GDAL), arrays and data (NumPy, xarray, pandas, Zarr, Dask), cloud storage (boto3, s3fs), visualization, and JupyterLab. On top of that:

| Category | What's added |
| --- | --- |
| GPU | NVIDIA driver userspace libraries (580 by default) and a CUDA 12.6 compiler toolkit (`nvcc`); `jupyterlab-nvdashboard` (GPU utilization widget) and `nvidia-ml-py` (pynvml) |
| Deep learning | PyTorch 2.14 (CUDA 12.6 build), torchvision, torchaudio, PyTorch Geometric with torch_scatter, torch_sparse, and torch_cluster (compiled with CUDA kernels), networkx, SeisBench (PhaseNet, EQTransformer, and other phase pickers) |
| GPU computing | CuPy, Numba CUDA (`numba.cuda`), XGBoost (GPU build) |
| Machine learning | scikit-learn, scikit-image, dask-ml, seaborn |
| Phase association and location | PyOcto, GaMMA, Pyrocko, and, built from source, REAL (with VELEST), NonLinLoc, HypoDD, and HypoInverse |
| Profiling | line_profiler, memory_profiler, snakeviz, watermark |

The full lists are in `geolab-gpu/environment.yml` (conda), `geolab-gpu/requirements.txt` (pip), `geolab-gpu/apt.txt` (Ubuntu), and `geolab-gpu/Dockerfile` (the driver, CUDA, and the tools built from source).

## GPU requirements

The image runs without a GPU (the GPU packages then report no GPU or fall back to the CPU), but to use one:

- **The host's NVIDIA driver must match the driver in the image exactly.** The default build includes driver 580.178.04. For a host with a different driver, rebuild with that driver's branch, or build with `NVIDIA_DRIVER_VERSION=none` to use the host's own driver instead (needs the NVIDIA Container Toolkit, and works with any driver from 560.28.03 up).
- **torch_scatter, torch_sparse, and torch_cluster are compiled for one GPU model by default**, the Tesla T4 (`TORCH_CUDA_ARCH_LIST=7.5`). For other GPUs, rebuild with their architectures, e.g. `TORCH_CUDA_ARCH_LIST="7.5;8.0"` for T4 and A100.

`geolab-gpu/README.md` explains both in detail, including how to check which driver a host runs.

## Using the image

Test builds are published to AWS ECR Public; the newest is:

```
public.ecr.aws/earthscope-dev/geolab-gpu:0.1.0-beta
```

`geolab-gpu/CHANGELOG.md` lists what's in each version.

To run it in GeoLab, start your server from [earthscope.org/data/geolab](https://www.earthscope.org/data/geolab/), choose **Other** under **Environment**, and enter the image reference in the **Custom image** field. The GPU is only used when the session runs on a GPU host.

To run it on your own computer with an NVIDIA GPU, with [Docker](https://www.docker.com/products/docker-desktop/) and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed:

```shell
docker run --rm --gpus all -p 8888:8888 public.ecr.aws/earthscope-dev/geolab-gpu:0.1.0-beta
```

Then open the `http://127.0.0.1:8888/lab?token=...` URL it prints in a browser. Without `--gpus all`, the image runs on the CPU only.

## Building the image

From the `geolab-gpu` folder:

```shell
cd geolab-gpu
docker build --platform linux/amd64 \
 --build-arg GEOLAB_VERSION=0.10.2 \
 --tag geolab-gpu:0.10.2 .
```

- `GEOLAB_VERSION` is required (the build fails without it) and is recorded in the image; use the same version as the tag. Official builds take it from `GEOLAB_VERSION` in `.gitlab-ci.yml`: the version of the geolab-base release this image is synced with, which is also the release tag.
- `--platform linux/amd64` is required: the NVIDIA and CUDA packages only exist for it.
- No GPU is needed to build. The build compiles several tools from source, so it takes a while.
- Optional build arguments: `NVIDIA_DRIVER_VERSION` (default `580`, or `none`), `TORCH_CUDA_ARCH_LIST` (default `7.5`), `CUDA_TOOLKIT_VERSION` (default `12.6`), `IMAGE_TITLE`, and `IMAGE_AUTHORS`.

The build installs the exact package versions in `conda-lock.yml`, so after changing `environment.yml`, regenerate it:

```shell
conda-lock lock -f environment.yml -p linux-64 --virtual-package-spec virtual-packages.yml --lockfile conda-lock.yml
```

To check the build, run the image, open `test_notebook.ipynb` in JupyterLab, and run all cells. It tests every package, runs the location tools on synthetic data with known answers, and its `### GPU compute test` cell runs real computations on the GPU and checks the driver matches the host's. `python test_gpu.py` runs a GPU compute and stress test from a terminal.

`geolab-gpu/README.md` is the full guide: adding packages, building, testing, publishing, launching in GeoLab, and building for other drivers and GPUs.

## Keeping in sync with geolab-base

This image's `Dockerfile`, `environment.yml`, `requirements.txt`, and `apt.txt` start from `geolab-base`'s (in [EarthScope/GeoLab](https://github.com/EarthScope/GeoLab)), with the GPU additions kept in fixed places. `tools/sync_geolab_base.py` applies new `geolab-base` changes to them and keeps the GPU additions; `tools/geolab-base-ref` records the `geolab-base` commit they were last synced with. To sync with the current [geolab-base on GeoLab's `main`](https://github.com/EarthScope/GeoLab/tree/main/geolab-base):

```shell
python tools/sync_geolab_base.py --lock
```

The script clones EarthScope/GeoLab from GitHub itself; `--ref` picks another branch, tag, or commit, and `--base-repo` uses a local clone instead.

`.github/workflows/sync-geolab-base.yml` runs the same sync weekly on GitHub and pushes the result to a `sync/geolab-base-<commit>` branch, with a link to open a pull request from it in the run's summary. See "Keeping in sync with geolab-base" in `geolab-gpu/README.md` for how conflicts are handled.

## Repository layout

| Path | What it is |
| --- | --- |
| `geolab-gpu/` | The image: `Dockerfile`, package lists (`environment.yml`, `conda-lock.yml`, `virtual-packages.yml`, `requirements.txt`, `apt.txt`), `start` (the container's entrypoint), tests (`test_notebook.ipynb`, `test_helpers.py`, `test_gpu.py`), `CHANGELOG.md`, and the full guide (`README.md`). The build copies this whole folder into the image. |
| `DEPLOY.md` | Internal guide: setting up the GitHub repo, the GitLab mirror and CI, and cutting a release of the official image. |
| `tools/` | The `geolab-base` sync script and its state, kept outside `geolab-gpu/` so they don't end up in the image. |
| `.github/workflows/` | The weekly `geolab-base` sync. |
| `.gitlab-ci.yml` | EarthScope's CI configuration that builds and publishes the image. `GEOLAB_VERSION` there is both the version built into the image and its release tag, and matches the geolab-base version. |
| `.github/CODEOWNERS` | Who reviews changes. |
