# geolab-gpu

A GeoLab image is a complete, prepackaged computing environment that runs in JupyterLab, bundling common geophysics Python and scientific packages together. Starting a GeoLab session launches an image. `geolab-gpu` is the GPU-enabled GeoLab image: everything in EarthScope's `geolab-base` image (EarthScope tools, common geophysics tools, Jupyter widgets), plus a baked-in NVIDIA driver, a CUDA build of PyTorch, GPU-accelerated compute packages (CuPy, Numba CUDA, XGBoost), a geometric deep learning stack (torchvision, torchaudio, PyTorch Geometric, torch_scatter/torch_sparse/torch_cluster, networkx), and a seismic phase-association and location toolkit (PyOcto, GaMMA, Pyrocko, REAL, NonLinLoc, HypoDD, HypoInverse). This guide walks through customizing, building, testing, and publishing it, using Docker and git.

Contents:

- [How It Works](#how-it-works)
- [Before Starting](#before-starting)
- [Step 1: Get the Files](#step-1-get-the-files)
- [Step 2: Add Your Packages](#step-2-add-your-packages)
  - [environment.yml: Your Main Package List](#environmentyml-your-main-package-list)
  - [requirements.txt: Packages Only on PyPI](#requirementstxt-packages-only-on-pypi)
  - [apt.txt: System Software (Rarely Needed)](#apttxt-system-software-rarely-needed)
  - [postBuild: One-Time Setup Commands](#postbuild-one-time-setup-commands)
- [Step 3: Build and Test Locally](#step-3-build-and-test-locally)
  - [Testing GPU access](#testing-gpu-access)
  - [Verifying the installed packages](#verifying-the-installed-packages)
- [Step 4: Publish Your Image](#step-4-publish-your-image)
- [Step 5: Launch It in GeoLab](#step-5-launch-it-in-geolab)
- [Making Changes Later](#making-changes-later)
- [What's different from geolab-base](#whats-different-from-geolab-base)
- [Keeping in sync with geolab-base](#keeping-in-sync-with-geolab-base)
- [The driver is baked into this image](#the-driver-is-baked-into-this-image)
- [Changing the driver version](#changing-the-driver-version)
- [Building for other NVIDIA drivers](#building-for-other-nvidia-drivers)
- [Adding a GPU/ML package](#adding-a-gpuml-package)
- [Adding an association/location tool](#adding-an-associationlocation-tool)
- [Troubleshooting Package Installation](#troubleshooting-package-installation)
- [Quick reference](#quick-reference)
- [Getting a Personal Access Token (for GHCR)](#getting-a-personal-access-token-for-ghcr)

> [!NOTE]
> These instructions are written for macOS, Linux and similar systems. While the same steps can be executed on Windows the details will vary.

---

## How It Works

Think of an **image** as a recipe, with each Python package as an ingredient. Building the image is cooking the meal from the recipe. A **container** is that meal served on a plate. The recipe doesn't change and you can make the same meal over and over, GeoLab does the same thing, launching a fresh container from your image every time.

This image is built on a Pangeo image (`pangeo/base-image`) as its starting point. The Pangeo image does most of the work automatically: when the build starts, it copies this folder into the image and installs the packages listed in `apt.txt`, `conda-lock.yml` (generated from `environment.yml`), and `requirements.txt`, in that order, then runs `postBuild` if there is one. The `Dockerfile` then adds what the Pangeo image can't: security updates, the NVIDIA driver, the CUDA compiler toolkit, and the tools built from source.

Install Python packages in the image by editing plaintext files that list the required software. `Docker` reads those files and builds the image. The image must then be published in an image repository so GeoLab can access it.

---

## Before Starting

Two pieces of software must be installed on **your computer**:

1. **Docker Desktop.** Download it at [docker.com](https://www.docker.com/products/docker-desktop/), install it, and leave it running in the background.

   > [!TIP]
   > If you're new to Docker, images, and containers, work through the [getting-started modules](https://docs.docker.com/get-started/introduction/#modules) to learn how to build, run, and publish images. Alternatively, Docker Engine (with build plugins) can be used instead of Docker Desktop; this is what is often installed on Linux systems.

   After starting Docker Desktop, log into Docker, creating an account if needed. This is what enables pushing (publishing) an image to Docker Hub, Docker's image repository, so it's available to others (and to GeoLab itself).

2. **Git client**, to download the files. Use the operating system's package manager to install one, or follow the [instructions](https://github.com/git-guides/install-git) to check for and install git if needed.

Verify Docker and git are installed and working by opening a terminal and running:

```
docker --version
git --version
```

If they print a version number, they are installed and working.

You don't need a GPU to build the image, and it runs without one too (the GPU packages then fall back to the CPU or report no GPU). To test the GPU itself, you need a Linux host with an NVIDIA GPU and, for the simplest setup, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html); see [Testing GPU access](#testing-gpu-access).

To regenerate `conda-lock.yml` after changing `environment.yml`, you also need [conda-lock](https://conda.github.io/conda-lock/) (`pip install conda-lock`).

In addition to the required software, a **GitHub** account at [github.com](https://github.com), a Docker account, or an AWS account is needed for publishing the image and making it available to GeoLab.

---

## Step 1: Get the Files

Download the image's files using git to set up a working folder:

```shell
git clone --depth 1 --branch gpu https://github.com/EarthScope/GeoLab.git
cp -R GeoLab/geolab-gpu my-geolab-gpu-image
cd my-geolab-gpu-image
```

The `my-geolab-gpu-image` folder contains these files:

```
my-geolab-gpu-image/
├── Dockerfile            ← driver, CUDA toolkit, and source-built tools; edit only for those
├── environment.yml       ← add your conda packages here
├── conda-lock.yml        ← generated from environment.yml, what the build installs
├── virtual-packages.yml  ← tells conda-lock the build target's system (do not edit)
├── requirements.txt      ← add PyPI-only packages here
├── apt.txt               ← add system software here (rarely needed)
├── start                 ← do not edit this
├── test_helpers.py       ← Python module with testing functions for packages
├── test_notebook.ipynb   ← interactive test of every package and tool
├── test_notebook.py      ← the same tests for pytest, run at the end of every build
├── test_gpu.py           ← GPU compute and stress test, for a terminal
└── CHANGELOG.md          ← what changed in each version
```

> [!NOTE]
> To add packages, edit `environment.yml`, `requirements.txt`, and `apt.txt` (plus an optional `postBuild` script, covered below), then regenerate `conda-lock.yml`. The `Dockerfile` only needs editing to change the NVIDIA driver, the CUDA version, or the tools built from source; see the sections on those below.

> [!TIP]
> For image development it is recommended to keep your files in a git repository to track changes, share with others, etc. The sooner this is started the better, this is the right stage to commit these starting files to a new repo.

---

## Step 2: Add Your Packages

### environment.yml: Your Main Package List

Add conda Python packages from `conda-forge` here. Open the file and add packages under the `dependencies` section, in the section that fits (or under `# --- GPU / machine learning ---` for GPU and ML packages, see [Adding a GPU/ML package](#adding-a-gpuml-package)):

```yaml
channels:
  - conda-forge
  - nodefaults
dependencies:
  - python=3.12
  # --- Geophysics ---
  - obspy
  - pygmt
  # --- Geospatial ---
  - cartopy
  - geopandas
  # add your packages below:
  - my-package-name
```

Conda packages are preferred, because conda checks that everything works together before installing and reduces the possibility of dependency conflicts among packages.

Don't add PyTorch or other CUDA packages here: they're pip wheels in `requirements.txt` instead (see [What's different from geolab-base](#whats-different-from-geolab-base) for why).

#### Regenerate conda-lock.yml

The build installs the exact package versions in `conda-lock.yml`, not `environment.yml`, so after any change to `environment.yml`, regenerate the lock file:

```bash
conda-lock lock -f environment.yml -p linux-64 --virtual-package-spec virtual-packages.yml --lockfile conda-lock.yml
```

Conda-lock resolves all the package dependencies in `environment.yml` once and saves the result, so the build doesn't have to solve the environment again (which can take a long time) and installs the same versions every time. `virtual-packages.yml` tells it the build target's glibc version, so it picks packages that run on the image's Ubuntu.

### requirements.txt: Packages Only on PyPI

Some packages aren't available through conda-forge and must be installed from PyPI. Add them here, one per line. You can pin a specific version with `==` to ensure reproducibility:

```
earthscope-sdk==1.9.3
pyocto==0.2.0
```

> [!TIP]
> Pin versions for packages critical to your workflow (e.g., `earthscope-sdk==1.9.3`). This prevents silent breakage from upstream releases if you rebuild the image later.

`requirements.txt` also holds `torch==2.14.0+cu126` and the packages built against it. If a package you add needs `torch`, pip uses the pinned one; don't add `torch` again or change its pin without reading [The driver is baked into this image](#the-driver-is-baked-into-this-image).

### apt.txt: System Software (Rarely Needed)

Most scientific packages go in `environment.yml`. Only use `apt.txt` for low-level system tools that can't be installed any other way, one package name per line:

```
build-essential
git
```

> [!WARNING]
> No comments or blank-line tricks: the build passes every line of `apt.txt` to `apt-get install`, so a comment line would be read as package names.

### postBuild: One-Time Setup Commands

A `postBuild` script (create the file if you need one) runs automatically after all packages are installed. Use it for one-time setup steps that can't be expressed as package installs, for example, configuring tools, downloading data files, or logging build metadata.

**Example:** Create a `postBuild` file to record the build timestamp:

```shell
#!/bin/bash
set -euo pipefail  # fail fast: on command error, unset variable, or any pipeline stage failing

echo "--- Running post-build commands ---"

# Record when this image was built
date > ${CONDA_DIR}/etc/build_timestamp

echo "Build stage completed successfully."
```

---

## Step 3: Build and Test Locally

Building and testing the image locally is the fastest way to iterate on changes and fix issues. Services that are only available in GeoLab, such as direct access to repositories in S3 storage, cannot be tested locally.

**Build the image:**

```shell
docker build --platform linux/amd64 \
 --build-arg GEOLAB_VERSION=0.1.0 \
 --tag my-geolab-gpu-image:0.1.0 .
```

This reads the config files and assembles the image. It takes much longer than a typical image the first time, since it also compiles REAL, NonLinLoc, HypoDD, HypoInverse, and torch_scatter/torch_sparse/torch_cluster from source.

- `--platform linux/amd64` is required: the NVIDIA driver and CUDA packages only exist for `amd64`, so this image is always built for it, even on an Apple Silicon Mac (where Docker emulates it, which is slower).
- `GEOLAB_VERSION` is required, the build fails without it. It's recorded in the image (as the `GEOLAB_VERSION` environment variable and the image's version label); use the same version as the tag.

Other build arguments, all optional: `IMAGE_TITLE` and `IMAGE_AUTHORS` (image metadata), `NVIDIA_DRIVER_VERSION` (see [The driver is baked into this image](#the-driver-is-baked-into-this-image)), `TORCH_CUDA_ARCH_LIST` (which GPU models to compile for, see [Building for other NVIDIA drivers](#building-for-other-nvidia-drivers)), and `CUDA_TOOLKIT_VERSION`.

**Run it locally:**

```shell
docker run --rm -p 8888:8888 my-geolab-gpu-image:0.1.0
```

The `--rm` flag deletes the container created from the image after the run completes, keeping repeated commands from piling up containers. The `-p 8888:8888` option maps the container's network port so your computer can reach it.

Look in the output for a line like `http://127.0.0.1:8888/lab?token=...` and copy that URL into a browser, a JupyterLab session will open.

> [!TIP]
> This image is not running in the GeoLab platform, so any features only available in GeoLab will not work from this local environment.

### Testing GPU access

`docker run` alone won't expose a GPU even with the driver baked in. You need [`nvidia-container-toolkit`](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed on the host, and to pass `--gpus all`. With the default baked-in driver you can instead pass the device nodes directly, without the toolkit: `--device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm` (see [One specific driver](#one-specific-driver)).

```shell
docker run --rm --gpus all -p 8888:8888 my-geolab-gpu-image:0.1.0
```

Without `--gpus all` (or on a host with no GPU at all), the image still builds and runs, `torch.cuda.is_available()` just reports `False` and the informational cell in `test_notebook.ipynb` prints that instead of a device name. That's not a test failure: the `## GPU / machine learning` section's checks import and exercise each package on the CPU either way, they don't require a GPU to pass (except `jupyterlab-nvdashboard`, which needs a running NVIDIA driver to import).

The `### GPU compute test` cell right after it is different: it's a real pass/fail test, not just an import check. It allocates two 4096x4096 tensors on the GPU, multiplies them, and prints the device name and a sample result, asserting `torch.cuda.is_available()` first with a clear error message if it isn't. Before that it checks the NVIDIA driver: it prints the driver baked into the image (or `none`), the host's kernel driver, and the `libcuda` actually loaded, and fails with a clear message if `libcuda` and the kernel driver aren't the exact same version, which would otherwise only show up as "no GPU visible". It then runs a CuPy matmul (checked against NumPy), compiles and runs a Numba CUDA kernel, and trains a small XGBoost model with `device="cuda"`, asserting it really trained on the GPU (XGBoost otherwise falls back to CPU with only a warning). Run it after `--gpus all` to confirm the driver, CUDA, and each GPU package are actually wired together correctly, not just installed. The torch part of this test is also available as a standalone script, `test_gpu.py`, for running from a terminal instead of a notebook:

```shell
python test_gpu.py
```

That quick check only proves one op works, it doesn't say whether the GPU holds up under sustained load. `test_gpu.py` also runs a FurMark-style stress test: continuous back-to-back matmuls for a fixed duration (20s by default) while sampling GPU utilization, temperature, and memory use via `pynvml` (from the `nvidia-ml-py` package, also used by `jupyterlab-nvdashboard`). It prints a summary and saves a time-series chart of utilization/temperature to `gpu_stress_result.png`, and warns (without failing) if temperature reaches 90°C, worth a look, not necessarily a problem. Adjust the duration with `--stress-seconds`:

```shell
python test_gpu.py --stress-seconds 60
```

### Verifying the installed packages

The image includes `test_notebook.ipynb`, which ensures installed packages import and run. It is copied into the container at build time, so it is available in the running container. Use it after a build to confirm nothing is broken (a missing system library or version conflict often installs cleanly but fails at import). Adjust it as needed for the packages that you added or removed from the build.

The notebook's checks are built on top of `test_helpers.py`, a small module of test helpers (also copied into the container) that the notebook imports rather than duplicating this logic in every cell:

| Function | Use for | What it does |
| --- | --- | --- |
| `py(modname, alias=None, smoke=None)` | Python packages | Imports `modname` and, if given, calls `smoke(mod)` as a minimal sanity check (e.g. constructing an object or calling a function). Records a pass with the package's `__version__`, or a fail with the exception. |
| `cli(cmd, version_flag='--version')` | Command-line tools | Confirms `cmd` is on `$PATH` and responds to `version_flag`. Records a pass with the version string, or a fail if it's missing. |
| `functional(label, fn)` | Real functional tests | Runs `fn()`, which should run the tool on real input and raise if the result is wrong. Records a pass with the detail `fn` returns, or a fail with the exception. Used for the `REAL`, `NLLoc`, `hypoDD`, `velest`, and `hyp1.40` tests. |
| `run_section(section)` | Each section's package list | Runs the `py`/`cli` checks listed under `section` in `CHECKS` in `test_notebook.py`, recording each one like `py()` and `cli()` do. Every package section of the notebook is one `run_section()` call. |
| `run_functional()` | The location-tool tests | Runs each test in `FUNCTIONAL` in `test_notebook.py` (`REAL`, `NLLoc`, `hypoDD`, `velest`, `hyp1.40`) in its own temporary directory, recording each one like `functional()` does. |
| `run_security()` | The security-fix checks | Runs each check in `SECURITY` in `test_notebook.py`, recording each one like `functional()` does. |
| `run_gpu()` | The GPU compute test | Runs each check in `GPU` in `test_notebook.py`, recording and printing each result, then raises if any failed, so the cell fails without a working GPU. |

Each call appends a `(name, status, version, error)` row to the shared `RESULTS` list, which the notebook's final cell renders as a summary table.

In the JupyterLab session at `http://127.0.0.1:8888/lab...`, open `test_notebook.ipynb` and run all cells (Run → Run All Cells). The notebook is organized into one section per category in `environment.yml`/`requirements.txt` (Cloud & storage, Geospatial, Core scientific stack, GPU / machine learning, Phase association & location, etc.), each running checks for the packages in that category, and ends with a summary table listing the status (and version) of each package, with failures highlighted in red.

**The same tests run during every build.** `test_notebook.py` is the notebook's tests written for pytest, and the last step of the `Dockerfile` runs it, so a broken package, a location tool giving wrong answers, or a dropped security fix fails the build. A build has no GPU, so its `test_gpu` tests (the notebook's `### GPU compute test` cell) skip there. To run them on a GPU host:

```shell
docker run --rm --gpus all -e GEOLAB_REQUIRE_GPU=1 my-geolab-gpu-image \
    python -m pytest -p no:cacheprovider -ra test_notebook.py
```

`GEOLAB_REQUIRE_GPU=1` makes the GPU tests fail instead of skipping when the container has no GPU, e.g. when `--gpus all` is missing. `jupyterlab_nvdashboard` can't be imported without a running NVIDIA driver, so the build skips its import check too and only checks that it and its JupyterLab extension are installed.

The notebook and the build run the same tests, all defined in `test_notebook.py`. The notebook runs them through the `run_*()` helpers in `test_helpers.py`, and pytest runs every list in full:

| List in `test_notebook.py` | What it checks | Notebook runs it with | pytest test |
| --- | --- | --- | --- |
| `CHECKS` | Packages import and command-line tools start | `run_section()`, one section per cell | `test_import`, `test_cli` |
| `FUNCTIONAL` | Location tools recover known answers | `run_functional()` | `test_functional` |
| `SECURITY` | The Dockerfile's security fixes are in the image | `run_security()` | `test_security` |
| `GPU` | The driver matches the host's, and the GPU packages compute on the GPU | `run_gpu()` | `test_gpu` (skipped without a GPU) |

So a test added to one of these lists runs in both, and the notebook has no test code of its own.

**Adding a test for a new package.** If you add a package to `environment.yml` or `requirements.txt`, add a matching check to `CHECKS` in `test_notebook.py`, under the section that matches where you added the package. The notebook's summary table and the build then both test it. Use `_py()` for a Python package and `_cli()` for a command-line tool.

For example, adding `seisfetch` (a Python package) to the Geo / geoscience section:

```python
    *_section(
        'Geo / geoscience',
        _py('dascore'),
        _cli('gmt'),
        _py('obspy', lambda m: m.UTCDateTime('2020-01-01').timestamp),
        _py('obsplus'),
        _py('pygmt'),
        _py('seisfetch', lambda m: m.Client()),  # replace with a minimal, side-effect-free call
    ),
```

A new section name also needs a matching heading and `run_section('<name>')` cell in `test_notebook.ipynb`; `run_section()` raises an error naming the sections it knows if the two don't match. `_py()` also takes `alias=` (the label to show, when the conda/pip name differs from the module), `ignore_warnings=` (warnings to ignore during the import), and `needs_gpu=True` (a package that only imports with a running NVIDIA driver, so the build skips it).

The smoke call (the second argument to `_py()`) is optional but recommended, a bare import can succeed even when the package is broken in ways that only show up on first use (e.g. a missing compiled extension). Pick a call that exercises the package without hitting the network or requiring credentials, since the notebook may run without EarthScope services available locally.

> [!TIP]
> A failure here points at the package, not your notebook code, usually a missing system dependency (add it to `apt.txt`) or a version conflict between conda and pip packages. If something fails, it usually means a package name is misspelled or a version is unavailable, so go back to `environment.yml` or `requirements.txt`, fix it, and rebuild.

---

## Step 4: Publish Your Image

Once your configuration files are ready and the local test passes, rebuild the image and push it to a container registry so GeoLab can access it.

### Rebuild for publishing

Name the image using your repository username, a descriptive name, and a tag to track versions, such as `username/my-geolab-gpu-image:0.1.0`:

```shell
docker build --no-cache \
 --platform linux/amd64 \
 --build-arg GEOLAB_VERSION=0.1.0 \
 --build-arg IMAGE_TITLE=my-geolab-gpu-image \
 --build-arg IMAGE_AUTHORS=you@university.edu \
 --tag username/my-geolab-gpu-image:0.1.0 .
```

Replace `username` with your Docker Hub username (or your registry path), `my-geolab-gpu-image` with your image name, and `0.1.0` with your version, in both `GEOLAB_VERSION` and the tag. The `--build-arg` values for `IMAGE_TITLE` and `IMAGE_AUTHORS` are optional but recommended for image metadata. GeoLab runs on Linux (`linux/amd64`), which is also the only platform this image builds for. `--no-cache` forces Docker to rerun build steps from scratch, ensuring a clean build when publishing.

> [!TIP]
> Setting a version in the image tag is a best practice, it lets you track changes and reproduce a specific build later. Record what changed for each version in `CHANGELOG.md`. Without an explicit tag, Docker defaults to tagging the image `latest`, which makes it hard to tell which build is actually running.

### Push the image

If you created an account using Docker Desktop, pushing to Docker Hub does not require additional authentication:

```shell
docker push username/my-geolab-gpu-image:0.1.0
```

Replace the details to match the `--tag` value in the build command. By default, images published to Docker Hub are public and available for use with GeoLab.

> [!TIP]
> If the push results in an error, make sure you are logged into Docker Hub using `docker login`.

### Publishing to GitHub or AWS Image Repositories

Alternatives to Docker Hub include GitHub Container Registry (ghcr) or AWS Elastic Container Registry (ECR). Choosing an image repository depends on your requirements. GitHub features tight integration with CI (Continuous Integration) through GitHub Actions that can trigger an image build and push to ghcr, automating the process through a `pull request`. AWS ECR offers cloud-scale uploads and downloads to support multiple instances of GeoLab requested by hundreds of users or more.

Both ghcr and ECR have more stringent authorization practices and controls over publicly available images. For a step-by-step walkthrough for pushing images to either repository, go to [Pushing Images to GitHub or AWS ECR](https://docs.earthscope.org/geolab/advanced-topics/environments/pushing-to-ghcr-ecr) for detailed instructions. Pushing to ghcr needs a [Personal Access Token](#getting-a-personal-access-token-for-ghcr).

---

## Step 5: Launch It in GeoLab

1. Go to [earthscope.org/data/geolab](https://www.earthscope.org/data/geolab/) and click **Launch GeoLab**.
2. Log in with your [EarthScope account](https://www.earthscope.org/user/login).
3. If a **Stop My Server** button appears, click it first.
4. Click **Start My Server**.
5. Under **Environment**, choose **Other**.
6. In the **Custom image** field, enter the image name from your registry, e.g. `ghcr.io/your-github-username/my-geolab-gpu-image:0.1.0` or `username/my-geolab-gpu-image:0.1.0` (for Docker Hub). If the image is not in Docker Hub, use the full image reference.
7. Click **Start**.

GeoLab will pull your image and launch a session from it. The first launch takes a bit longer while it downloads (this image is large); after that it's cached and starts quickly.

The GPU packages only use a GPU if the session runs on a GPU host. In the session, run the `### GPU compute test` cell in `test_notebook.ipynb` to confirm the GPU works and that the image's driver matches the host's (see [The driver is baked into this image](#the-driver-is-baked-into-this-image)).

---

## Making Changes Later

Edit your config files (and regenerate `conda-lock.yml` if you changed `environment.yml`), then rebuild and push with a new version number:

```shell
docker build --no-cache \
  --platform linux/amd64 \
  --build-arg GEOLAB_VERSION=0.1.1 \
  --tag ghcr.io/your-github-username/my-geolab-gpu-image:0.1.1 .

docker push ghcr.io/your-github-username/my-geolab-gpu-image:0.1.1
```

> [!TIP]
> Always use a new version number (`0.1.1`, `0.1.2`, etc.) when you rebuild. Images are cached by different systems, including the image repository and GeoLab, if you reuse the same tag, GeoLab may load the old cached version instead of your new one.

---

## What's different from geolab-base

This image starts from the same configuration as EarthScope's `geolab-base` image: the same Pangeo base image, packages, security updates, and tests. This is what it adds or changes:

| File | What changed |
| --- | --- |
| `Dockerfile` | Installs the NVIDIA driver's userspace libraries (`nvidia-utils-580`, `libnvidia-compute-580`) via a new `ARG NVIDIA_DRIVER_VERSION` build stage, or skips it with `NVIDIA_DRIVER_VERSION=none` to use the host's driver instead. See [The driver is baked into this image](#the-driver-is-baked-into-this-image) and [Building for other NVIDIA drivers](#building-for-other-nvidia-drivers). Also adds a build stage (still as `root`, alongside the driver install) that clones and compiles **REAL**, **NonLinLoc**, **HypoDD**, and **HypoInverse** from source and copies the resulting binaries to `/usr/local/bin` (HypoInverse's bundled `testone` reference case also gets copied to `/opt/geolab-tests/hypoinverse/` for the notebook test). None of the four have a conda-forge, PyPI, or apt package, they're legacy Fortran/C research codes distributed as source only. See the comment above that `RUN` block for the exact repos and build quirks (REAL's `pick2real.o`, HypoInverse's interactive-prompt command script). A separate `RUN` block builds `torch_scatter`/`torch_sparse`/`torch_cluster` from source too: PyG's own wheel index has no prebuilt wheel for the pinned torch, and these need `--no-build-isolation` against torch already installed, which a `pip install -r requirements.txt` doesn't guarantee the order of. They're compiled with CUDA kernels so their ops run on the GPU: the `Dockerfile` installs a CUDA 12.6 compiler toolkit (nvcc plus the CUDA runtime and cuBLAS/cuSPARSE/cuSOLVER/cuRAND headers, matching torch's `cu126` build) from NVIDIA's apt repo, and it stays in the image (`CUDA_HOME`, `nvcc` on `PATH`) so you can compile your own CUDA code too. No GPU is needed to build. The `TORCH_CUDA_ARCH_LIST` build arg picks which GPU architectures to compile for. It defaults to `7.5`, the Tesla T4 the GeoLab GPU host has, so these three packages' CUDA ops run only on a T4; for another GPU, pass its compute capability, e.g. `--build-arg TORCH_CUDA_ARCH_LIST="8.0"` for an A100. |
| `apt.txt` | Adds `cmake`, needed to build NonLinLoc (the other compiled tools only need `build-essential`/`gfortran`, already present). |
| `environment.yml` | Pins `numpy>=2.0,<2.5` where `geolab-base` leaves numpy unpinned: `numba-cuda` 0.30.4 calls `np.row_stack`, which numpy 2.5 removed, so compiling any CUDA kernel fails on newer numpy. Pins `scikit-learn=1.7.0` because `gmma` (GaMMA) requires exactly `scikit-learn==1.7`; without the pin, pip would replace conda's newer scikit-learn during the `requirements.txt` step. Adds a `# --- GPU / machine learning ---` section: `jupyterlab-nvdashboard` (GPU utilization widget), `nvidia-ml-py` (pynvml, GPU utilization/temperature queries used by `test_gpu.py`'s stress test), `scikit-learn`, `scikit-image`, `dask-ml`, `seaborn`, `networkx` (used directly by `torch_geometric`), and profiling tools (`line_profiler`, `memory_profiler`, `snakeviz`, `watermark`). PyTorch and the other GPU-accelerated packages are *not* installed here, see the next row: conda-forge's CUDA builds need a GPU present at solve time, which `docker build` doesn't have, so conda would silently fall back to CPU-only builds. |
| `requirements.txt` | Adds `torch==2.14.0+cu126` (pinned to match the baked-in driver, not left to whatever pip resolves by default) and `seisbench` (deep-learning seismic phase picking, PhaseNet/EQTransformer among its models, built on that pinned torch); `torchvision`/`torchaudio` pinned to exactly match that same torch build; `torch_geometric` (pure Python, no per-torch-version wheel); GPU-accelerated compute as CUDA 12 wheels that share torch's CUDA libraries rather than adding a second CUDA runtime: `xgboost-cu12` (GPU training with `device="cuda"`, imports as `xgboost`), `cupy-cuda12x` (NumPy/SciPy-compatible GPU arrays), and `numba-cuda[cu12]` (Numba's CUDA target, `numba.cuda`); `pyocto`, `gmma` (imports as `gamma`), and `pyrocko` (phase association/location, none on conda-forge). `torch_scatter`/`torch_sparse`/`torch_cluster` are deliberately *not* here, see the `Dockerfile` row. |
| `test_notebook.ipynb` | Adds a `## GPU / machine learning` section testing the packages above, plus an informational (non-blocking) `torch.cuda.is_available()` check, and a `### GPU compute test` cell that actually runs a computation on the GPU with each of torch, CuPy, Numba, and XGBoost, and fails loudly if there isn't one. Adds a `## Phase association & location` section: `py()` checks for the three association pip packages, `cli()` checks for two helper binaries (`pick2real`, `ph2dt`), and a real functional test for each of `REAL`, `NLLoc` (which also runs `Vel2Grid` and `Grid2Time`), `hypoDD`, `velest`, and `hyp1.40` (HypoInverse) — each one runs the real binary against either a hand-built synthetic dataset with a known-true answer, or (for HypoInverse) its own bundled reference case, and asserts the result matches. The `velest` test runs a joint velocity-and-hypocenter inversion: it starts from a wrong 1D model (5.6 km/s) and must recover the true 6.0 km/s and relocate 40 synthetic events. A `--version`/`$PATH` check wouldn't catch a binary that's on `$PATH` but silently mislocating; the functional tests do. |
| `test_gpu.py` | Same torch GPU compute test as the notebook cell, as a standalone script for running from a terminal or a CI step instead of a notebook. Times the matmul on CPU vs GPU (chart: `gpu_test_result.png`), then runs a sustained, FurMark-style stress test that samples utilization/temperature/memory via `pynvml` while hammering the GPU with back-to-back matmuls (chart: `gpu_stress_result.png`). |
| `test_helpers.py` | Adds the `functional(label, fn)` helper (see [Verifying the installed packages](#verifying-the-installed-packages)). |

`start` is the same as `geolab-base`'s apart from its header comment.

## Keeping in sync with geolab-base

`geolab-gpu` builds `FROM` the same pangeo base image as `geolab-base` rather than from the `geolab-base` image, so it has its own copies of the files the build reads. `environment.yml`, `requirements.txt`, and `apt.txt` are `geolab-base`'s files, in the same order, with this image's changes kept in fixed places so they're easy to compare:

| File | Differs from `geolab-base`'s only by |
| --- | --- |
| `environment.yml` | The `numpy` entry is replaced in place by the pinned `numpy>=2.0,<2.5` (with its comment); the `# --- GPU / machine learning ---` section is added at the end of `dependencies`. |
| `requirements.txt` | The header comment says "GPU image"; everything from `# --- GPU / machine learning ---` on is added at the end. |
| `apt.txt` | `cmake` is added at the end (no comments allowed: the build passes every line to `apt-get install`). `geolab-base`'s `apt.txt` has no final newline, so `diff` also shows its last line (`vim`) as changed, with a "No newline at end of file" note; that's expected. |

The `Dockerfile` needs the same care. Every instruction in `geolab-base`'s `Dockerfile` (its `FROM` pangeo base-image tag, the `GEOLAB_VERSION` check, `ENV`, the "Security updates" step, `CMD`) appears unchanged in this one; only the `IMAGE_TITLE` default differs.

### Syncing with `tools/sync_geolab_base.py`

`tools/sync_geolab_base.py` (at the repository root, outside the build context) applies `geolab-base`'s changes to this image's `Dockerfile`, `apt.txt`, `environment.yml`, and `requirements.txt`. `tools/geolab-base-ref` records the commit in [EarthScope/GeoLab](https://github.com/EarthScope/GeoLab) that these files were last synced with. The script takes what changed in `geolab-base/` between that commit and the one you sync to, and merges it into the files here with `git merge-file`, so the GPU changes above are kept:

- A change to lines this image didn't change (a version bump, a new package inside a section, a new security fix in the `Dockerfile`) is applied as is.
- If both sides only added lines at the same place (e.g. `geolab-base` adds a package at the end of a list that this image also adds to), both are kept, `geolab-base`'s first.
- If both sides changed the same lines (e.g. `geolab-base` pins `numpy`, which this image already pins), the file is left with conflict markers showing all three versions (this image's, `geolab-base`'s before, and `geolab-base`'s after) to resolve by hand.

To sync by hand, from the repository root:

```shell
python tools/sync_geolab_base.py --lock
```

By default the script clones EarthScope/GeoLab from GitHub into a temporary directory and syncs to its `main` branch, so it always reads the current [geolab-base](https://github.com/EarthScope/GeoLab/tree/main/geolab-base). `--ref` picks another GeoLab branch, tag, or commit (e.g. `--ref 0.10.2`). To use a local clone instead (for example, to try out unpushed geolab-base changes), pass `--base-repo ../GeoLab`; it needs history back to the recorded commit, and you fetch it yourself.

`--lock` regenerates `conda-lock.yml` if `environment.yml` changed (needs `conda-lock`). The build installs from `conda-lock.yml`, not `environment.yml`, so this is required after any `environment.yml` change. Without `--lock`, or after resolving conflicts in `environment.yml`, regenerate it from `geolab-gpu/` yourself (see [Regenerate conda-lock.yml](#regenerate-conda-lockyml)).

The script exits with 0 when the files are up to date or merged cleanly, 2 when there are conflicts to resolve, and 1 on an error. It updates `tools/geolab-base-ref` in either of the first two cases, so commit it together with the merged files; to undo a sync, restore both.

### Syncing with GitHub Actions

`.github/workflows/sync-geolab-base.yml` runs the same script every Monday (and on demand from the Actions tab, for any branch, tag, or commit of EarthScope/GeoLab), regenerates `conda-lock.yml` if needed, and pushes the result to a `sync/geolab-base-<commit>` branch, one per geolab-base commit. If there are conflicts, the conflict markers are in that branch. It doesn't open a pull request, because the EarthScope enterprise doesn't allow GitHub Actions to create them. Instead, the run's summary page (Actions tab → the run) has an **Open a pull request** link for the branch, plus the title and checklist to paste into it. A branch that already exists is never overwritten, so it's safe to resolve conflicts on it. If none of the synced files changed in geolab-base, the run pushes nothing (the next real sync still includes everything since the last recorded commit).

Before merging a sync, check that the new `geolab-base` packages don't clash with the GPU pins (`torch`, `numpy`, `scikit-learn`), build the image and run `test_notebook.ipynb` on a GPU host, and update `CHANGELOG.md`. This image has the same version as `geolab-base`: if the sync brings in a new `geolab-base` version, set `GEOLAB_VERSION` in `.gitlab-ci.yml` (at the repository root) to it.

The script doesn't touch the tests. Every package check in `geolab-base`'s `test_notebook.ipynb` should be in `CHECKS` in `test_notebook.py` (outside the GPU and phase-association sections, which are this image's own), and its other cells should match this notebook's; compare them by hand.

## The driver is baked into this image

A container shares the host's kernel and can never carry its own kernel module, so only the driver's *userspace* half (the parts `nvidia-smi` and `libcuda.so.1` need) can live in the image; the kernel module is whatever the host already has loaded. The `Dockerfile` installs exactly that userspace half at build time, `nvidia-utils-${NVIDIA_DRIVER_VERSION}` and `libnvidia-compute-${NVIDIA_DRIVER_VERSION}`, not the `nvidia-driver-*` meta-package, which pulls in DKMS and tries (and fails) to build a kernel module inside the build sandbox.

This only works because `NVIDIA_DRIVER_VERSION` (580 by default) exactly matches the driver already loaded on the target GPU host. A mismatch with the host isn't caught at build time, it fails at container *runtime*, typically as `CUDA driver version is insufficient for CUDA runtime version` or an `nvidia-smi` version-mismatch error. To check a host, run the `### GPU compute test` cell in `test_notebook.ipynb` there: it prints the host's kernel driver and the `libcuda` the container loaded, and fails with an explanation if they differ. `torch` is pinned in `requirements.txt` to a `cu126` build for the same reason: CUDA 12.6 needs driver ≥560.28.03, which the 580 default satisfies; a newer, unpinned torch would target a newer CUDA runtime the baked-in driver can't run.

The install pulls from Ubuntu's own apt archive, no separate NVIDIA repo is added, and that archive only carries specific driver branches, not every release NVIDIA ships. At the time of writing, the branches it really installs are 470, 580, 595, and 615, each also as a `-server` variant. The other numbers in the archive (535, 550, 570, 575, 590, 610) are transitional packages that install one of those branches instead. 580 is the default; 470 is below the 560.28.03 minimum `torch+cu126` needs. See [Building for other NVIDIA drivers](#building-for-other-nvidia-drivers) for how to check what a branch really installs before picking a version.

> [!TIP]
> If your GPU host isn't fixed and known ahead of time, for example GeoLab's own shared, elastically-scheduled Kubernetes cluster, this strategy is the wrong fit: a pod can land on any node, and no single baked-in driver version will match all of them. This image's default driver strategy was built for a known, dedicated host. For an elastic cluster, build it with [Any driver](#any-driver-use-the-hosts-driver), which relies on the NVIDIA Container Toolkit on each node to mount whatever driver the node already has.

## Changing the driver version

Rebuild with a different `NVIDIA_DRIVER_VERSION` any time the host driver changes, and update the `torch` pin in `requirements.txt` to a build whose minimum required driver is still ≤ the new version:

```shell
docker build --platform linux/amd64 \
 --build-arg NVIDIA_DRIVER_VERSION=595 \
 --build-arg GEOLAB_VERSION=0.1.0 \
 -t my-geolab-gpu-image .
```

Check [NVIDIA's CUDA Toolkit and driver compatibility table](https://docs.nvidia.com/deploy/cuda-compatibility/) for the minimum driver a given CUDA/torch build needs, and the [PyTorch previous-versions page](https://pytorch.org/get-started/previous-versions/) for the wheel's exact `cuXXX` tag.

## Building for other NVIDIA drivers

There are two ways to build this image, depending on whether you know which driver the GPU host runs:

| Build | Use it when | Runs on |
| --- | --- | --- |
| [One specific driver](#one-specific-driver) (the default, 580) | The image only runs on one known host, or hosts that all run the same driver version, and Ubuntu's archive has that exact version | Hosts running exactly that driver version. Works with only the GPU device nodes passed in (`--device`), no NVIDIA Container Toolkit needed |
| [Any driver](#any-driver-use-the-hosts-driver) | The host isn't known ahead of time, hosts run different drivers, or Ubuntu's archive doesn't have the host's exact version, e.g. a shared Kubernetes cluster or cloud GPU instances that get driver updates | Any host with a driver ≥560.28.03 and the NVIDIA Container Toolkit (on Kubernetes, as the nodes' container runtime, e.g. installed by the GPU Operator) |

### One specific driver

1. On the GPU host, get the exact driver version:

   ```shell
   nvidia-smi --query-gpu=driver_version --format=csv,noheader   # e.g. 580.178.04
   ```

2. Check what the base image would really install for that branch. Replace both `580`s with the host's branch, the first number of the version (or e.g. `580-server`, see below):

   ```shell
   docker run --rm --platform linux/amd64 -u root --entrypoint bash pangeo/base-image:04bb14b -c \
     "apt-get update -qq && apt-get install -s --no-install-recommends nvidia-utils-580 libnvidia-compute-580 | grep '^Inst nvidia-utils'"
   ```

   This is a dry run (`-s`): it installs nothing, it only lists what the Dockerfile's driver step would install. For 580 it prints `Inst nvidia-utils-580 (580.178.04-0ubuntu0.24.04.1 ...)`. You can use the branch only if both of these hold:
   - It prints exactly one line, for the branch you asked for. A second line for another branch means the package is transitional and really installs that other branch. At the time of writing, 535, 550, 570 and 575 install 580, 590 installs 595, and 610 installs 615. Most of their package descriptions don't say so. The Dockerfile's driver step also fails the build if you pass a transitional branch, and prints what it would have installed.
   - The version in that line, up to the first `-` (`580.178.04` above), equals the host's version from step 1 exactly, not just the branch.

   The driver libraries in the image talk to the host's kernel module and refuse any other version: `nvidia-smi` reports `Driver/library version mismatch`. Ubuntu's archive usually only offers the newest release of each branch. If the host is a release behind, update the host's driver. If you can't change the host's driver, or the branch is transitional, or the host's driver didn't come from Ubuntu 24.04's archive, use [Any driver](#any-driver-use-the-hosts-driver) instead.

   If the host runs NVIDIA's server (datacenter) driver, use the `-server` package: check with `dpkg -l | grep nvidia-utils` on the host, then pass e.g. `NVIDIA_DRIVER_VERSION=580-server`. The Dockerfile installs `nvidia-utils-${NVIDIA_DRIVER_VERSION}` and `libnvidia-compute-${NVIDIA_DRIVER_VERSION}`, and both exist as `-server` packages.

3. Check the driver supports the image's CUDA version. `torch` (`cu126`) and the CUDA 12.6 toolkit need a driver ≥560.28.03. Of the branches Ubuntu's archive really installs, 580, 595 and 615 qualify unchanged; 470 is too old. For a host driver below 560.28.03, whichever build you use, these all have to move to an older CUDA version together (see [Changing the driver version](#changing-the-driver-version)):
   - the `torch`, `torchvision` and `torchaudio` pins
   - the `--extra-index-url` in `requirements.txt`
   - the `CUDA_TOOLKIT_VERSION` build arg

4. Build:

   ```shell
   docker build --platform linux/amd64 \
    --build-arg NVIDIA_DRIVER_VERSION=580-server \
    --build-arg GEOLAB_VERSION=0.1.0 \
    -t my-geolab-gpu-image:0.1.0 .
   ```

5. On the host, check that the image's driver works with the host's kernel module. Pass the GPU in with `--device` flags, not `--gpus all`: with `--gpus all`, the NVIDIA Container Toolkit mounts the host's own `nvidia-smi` into the container, which would report the host's driver whatever the image has.

   ```shell
   docker run --rm --device /dev/nvidia0 --device /dev/nvidiactl --entrypoint nvidia-smi my-geolab-gpu-image:0.1.0
   ```

   It should print the GPU and the driver version from step 1. `Failed to initialize NVML: Driver/library version mismatch` means the versions differ. To run CUDA work this way, e.g. the notebook's GPU compute test, also pass `--device /dev/nvidia-uvm`.

### Any driver (use the host's driver)

Leave the driver out of the image entirely. When the container starts, the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) mounts the host's own driver libraries (`libcuda.so.1`, `libnvidia-ml.so.1`, `nvidia-smi`) into it, so they always match whatever driver the host is running. On Kubernetes, each GPU node needs the toolkit as its container runtime plus the [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin), which advertises the GPUs; the [GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/index.html) installs both. The toolkit then mounts the driver into any pod that requests an `nvidia.com/gpu` resource.

1. Build with `NVIDIA_DRIVER_VERSION=none`, which skips the driver install:

   ```shell
   docker build --platform linux/amd64 \
    --build-arg NVIDIA_DRIVER_VERSION=none \
    --build-arg GEOLAB_VERSION=0.1.0 \
    -t my-geolab-gpu-image:0.1.0 .
   ```

   Nothing else in the build needs the driver. The CUDA toolkit install and the check that `torch_scatter`/`torch_sparse`/`torch_cluster` were built with CUDA both run without it, and every GPU package (torch, CuPy, XGBoost, `numba.cuda`, `pynvml`) still imports.

2. Run it with the toolkit (`--gpus all`), or on Kubernetes by requesting an `nvidia.com/gpu` resource. `nvidia-smi` is now the host's, so this should print the host's driver version:

   ```shell
   docker run --rm --gpus all --entrypoint nvidia-smi my-geolab-gpu-image:0.1.0
   ```

   Without the toolkit (with only `--device` flags, or with no GPU) the image has no driver at all: there's no `nvidia-smi`, and `torch.cuda.is_available()` is `False`.

The host's driver still has to support the image's CUDA version: ≥560.28.03 for `torch` `cu126`. Any newer branch works too, since NVIDIA drivers run older CUDA versions. The toolkit mounts the `compute` and `utility` driver libraries by default, which is all this image uses. If your platform sets `NVIDIA_DRIVER_CAPABILITIES`, it must include both.

Either way, the driver doesn't decide which GPU *models* the image runs on. `torch_scatter`, `torch_sparse` and `torch_cluster` are compiled only for the architectures in `TORCH_CUDA_ARCH_LIST` (default `7.5`, the T4). If your hosts have other GPUs, list them all, e.g. `--build-arg TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0"` for T4, A100, A10, L4 and H100. Each architecture adds compile time.

## Adding a GPU/ML package

Add it to `environment.yml` (or `requirements.txt` if it's pip-only) under the `# --- GPU / machine learning ---` section, regenerate `conda-lock.yml` if you changed `environment.yml` (see [Regenerate conda-lock.yml](#regenerate-conda-lockyml)), then add a matching `_py()`/`_cli()` check to the `'GPU / machine learning'` section of `CHECKS` in `test_notebook.py` (see [Verifying the installed packages](#verifying-the-installed-packages)); the notebook and the build both run it.

If the package needs `torch`, don't add it to `environment.yml` too, pip will detect the pinned `torch` in `requirements.txt` already satisfies that dependency.

## Adding an association/location tool

If it's a Python package: add it to `requirements.txt` (none of the three added here, `pyocto`, `gmma`, and `pyrocko`, are on conda-forge, check before assuming `environment.yml`), then add a `_py()` check to the `'Phase association & location'` section of `CHECKS` in `test_notebook.py`. `pyocto` and `gamma` need real arguments to construct anything (see the existing calls for a minimal, working example of each), most others will import cleanly with no arguments.

If it has no Python package at all, REAL, NonLinLoc, HypoDD, and HypoInverse didn't, it means building from source. Add the `git clone` + build commands to the `RUN` block in the `Dockerfile` (as `root`, before the final `USER ${NB_USER}`), copy the resulting binary to `/usr/local/bin`, then add a `cli()` check for it, or a real `functional()` test if you can derive or find a known-correct result to check it against (see HypoInverse's own bundled `testone` example for a case where the tool ships one, instead of hand-deriving a synthetic one like REAL/NLLoc/hypoDD). Before writing the `RUN` block, actually try the build in a plain `ubuntu:24.04` container first, exactly the way this project's own four were verified, checked-in prebuilt objects, macOS-only compiler defaults, interactive-only command scripts, and READMEs that don't match the actual build are all real things that happen with research code like this, and a failed build step is an expensive way to find out during a real `docker build`. For a tool with no public git source at all (USGS doesn't host HypoInverse on one, for instance), look for an unofficial mirror before giving up, check it's a clean, unauthenticated clone of genuinely public-domain or appropriately-licensed source, not a workaround for a paywall or registration requirement.

## Troubleshooting Package Installation

In general, it's best practice to install packages using the conda package manager for the GeoLab image. Conda checks packages for dependencies, which helps ensure that conflicts are resolved in the environment. Conda has a search function to discover packages.

Some packages are only available on PyPI and are installed with the pip package manager, which also has a search function.

> [!TIP]
> Keep in mind that installation name and import name can be different (for example, `scikit-learn` vs `sklearn`).

**Find if a conda package is available:**

```shell
conda search -c conda-forge #PackageName (e.g., seisbench)
```

**Find if a package is available on PyPI:**

```shell
python -m pip index versions #PackageName (e.g., seisbench)
```

## Quick reference

| What you want to do | Where to do it |
| --- | --- |
| Add a Python package | `environment.yml` under `dependencies`, then regenerate `conda-lock.yml` |
| Add a PyPI-only package | `requirements.txt` |
| Add a system tool | `apt.txt` (one package per line, no comments) |
| Run one-time setup commands | `postBuild` (create if needed) |
| Add a conda GPU/ML package | `environment.yml`, under `# --- GPU / machine learning ---`, then regenerate `conda-lock.yml` |
| Add a pip-only ML package | `requirements.txt`, under `# --- GPU / machine learning ---` |
| Regenerate the lock file | `conda-lock lock -f environment.yml -p linux-64 --virtual-package-spec virtual-packages.yml --lockfile conda-lock.yml` |
| Build locally for testing | `docker build --platform linux/amd64 --build-arg GEOLAB_VERSION=0.1.0 --tag my-geolab-gpu-image:0.1.0 .` |
| Test locally with a GPU | `docker run --rm --gpus all -p 8888:8888 <image>` (needs `nvidia-container-toolkit` on the host) |
| Test locally without a GPU | `docker run --rm -p 8888:8888 <image>` (packages still import; `torch.cuda.is_available()` reports `False`) |
| Test packages | Run `test_notebook.ipynb` (see [Verifying the installed packages](#verifying-the-installed-packages)) |
| Check CUDA is visible in a session | Run the `## GPU / machine learning` cell in `test_notebook.ipynb` |
| Prove the GPU actually computes | Run the `### GPU compute test` cell in `test_notebook.ipynb`, or `python test_gpu.py` |
| Stress-test the GPU under sustained load | `python test_gpu.py --stress-seconds 60` |
| Build for GeoLab | `docker build --no-cache --platform linux/amd64 --build-arg GEOLAB_VERSION=<version> --tag username/image:<version> .` |
| Publish | `docker push username/my-geolab-gpu-image:0.1.0` |
| Change the baked-in driver version | `--build-arg NVIDIA_DRIVER_VERSION=<version>` (or `<version>-server`), and update the `torch` pin to match (see [One specific driver](#one-specific-driver)) |
| Run on any host driver | `--build-arg NVIDIA_DRIVER_VERSION=none`, then run with the NVIDIA Container Toolkit (see [Any driver](#any-driver-use-the-hosts-driver)) |
| Run on other GPU models | `--build-arg TORCH_CUDA_ARCH_LIST="<arch>;<arch>"` |
| Add a pip association/location package | `requirements.txt` (check it's not on conda-forge first) |
| Add a source-built association/location tool | `Dockerfile`, the `RUN` block that builds REAL/NonLinLoc/HypoDD/HypoInverse |
| Check the association/location tools installed | Run the `## Phase association & location` cell in `test_notebook.ipynb` |
| Pick up a new geolab-base release | `python tools/sync_geolab_base.py --lock`, or the branch the weekly sync pushes (see [Keeping in sync with geolab-base](#keeping-in-sync-with-geolab-base)) |

## Getting a Personal Access Token (for GHCR)

Before you can push images to GHCR, you need a **Personal Access Token (PAT)** with package permissions:

1. Go to **GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)**.
2. Click **Generate new token (classic)**.
3. Give it a name (e.g. `geolab-gpu-image`), set an expiration, and check the **`write:packages`** scope.
4. Click **Generate token** and copy it, as you won't be able to see it again.

Save your token somewhere safe (a password manager works well). You'll use it to log in to the registry when publishing.
