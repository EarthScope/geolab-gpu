"""pytest version of test_notebook.ipynb, run as the last step of the image build.

The same checks as the notebook, as plain pytest tests:
  - test_import: every Python package in CHECKS imports, and most run
    one minimal API call
  - test_cli: every command-line tool in CHECKS is on $PATH and starts
  - test_functional: each location tool in FUNCTIONAL recovers a known
    answer from synthetic (or its own reference) data
  - test_security: the Dockerfile's security fixes in SECURITY are in
    the image
  - test_gpu: the NVIDIA driver matches the host's, and torch, CuPy,
    Numba, XGBoost and torch_scatter/torch_sparse/torch_cluster really
    compute on the GPU (GPU)

`docker build` has no GPU, so the test_gpu tests (and
test_import[jupyterlab-nvdashboard], which needs a running driver to
import) skip when the container has no NVIDIA device nodes
(/dev/nvidiactl). Everything else runs during the build, and a failure
fails the build. To run the GPU tests too, on a GPU host:

    docker run --rm --gpus all -e GEOLAB_REQUIRE_GPU=1 <image> \\
        python -m pytest -p no:cacheprovider -ra test_notebook.py

GEOLAB_REQUIRE_GPU=1 turns those skips into failures, so a container
started without --gpus all fails instead of quietly skipping them.

All of the tests are shared with test_notebook.ipynb, which runs the
same lists through test_helpers.py: CHECKS (packages and tools) with
run_section(), FUNCTIONAL (location tools) with run_functional(),
SECURITY with run_security() and GPU with run_gpu(). A check added to
one of these lists is tested in both.
"""

import ctypes
import importlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from importlib.metadata import version as installed_version
from pathlib import Path

import pytest

# ──────────────────────────────────────────────────────────────
# Package checks, shared with test_notebook.ipynb
# ──────────────────────────────────────────────────────────────
# CHECKS is the one list of packages and command-line tools to check.
# test_notebook.ipynb runs it section by section (run_section() in
# test_helpers.py), and test_import/test_cli below run all of it, so a
# package added here is tested in both. A check's section is the
# notebook heading it runs under; each section keeps the notebook's order.


@dataclass(frozen=True)
class Check:
    kind: str                          # 'py': import name, then smoke(module); 'cli': run name
    name: str                          # module to import, or command on $PATH
    smoke: Callable | None = None      # py: a minimal API call that raises on failure
    alias: str | None = None           # py: label, the conda/pip name where it differs
    version_flag: str = '--version'    # cli: argument to start it with
    ignore_warnings: tuple = ()        # py: (category, module) warnings to ignore
    needs_gpu: bool = False            # py: only imports with a running NVIDIA driver
    section: str = ''                  # notebook heading, set by _section()

    @property
    def label(self):
        return self.alias or self.name


def _py(name, smoke=None, alias=None, **kwargs):
    return Check('py', name, smoke=smoke, alias=alias, **kwargs)


def _cli(name, version_flag='--version'):
    return Check('cli', name, version_flag=version_flag)


def _section(section, *checks):
    return [replace(check, section=section) for check in checks]


def _s3fs_smoke(m):
    # environment.yml pins s3fs>=2026.9.0; the lock used to resolve 0.4.2.
    from packaging.version import Version
    assert Version(m.__version__) >= Version('2026.9.0'), f's3fs {m.__version__} is older than 2026.9.0'
    return m.S3FileSystem


def _torchvision_smoke(m):
    import torch
    return m.transforms.ToTensor()(m.transforms.functional.to_pil_image(torch.zeros(3, 4, 4)))


def _torchaudio_smoke(m):
    import torch
    return m.transforms.Resample(16000, 8000)(torch.zeros(1, 16000))


def _torch_geometric_smoke(m):
    import torch
    return m.data.Data(x=torch.rand(3, 2), edge_index=torch.tensor([[0, 1], [1, 2]]).t())


# torch_scatter/torch_sparse/torch_cluster: built from source in the
# Dockerfile with CUDA kernels (no prebuilt wheel for the pinned torch).
# These run on CPU and also check each one really was compiled with
# CUDA; check_gpu_pyg_kernels runs them on the GPU.
def _built_with_cuda(name, smoke):
    def check(m):
        import torch
        assert getattr(torch.ops, name).cuda_version() > 0, f'{name} was built without CUDA'
        return smoke(m, torch)
    return check


def _xgboost_has_cuda(m):
    assert m.build_info()['USE_CUDA'], 'xgboost is a CPU-only build'
    return m.XGBRegressor()


def _numba_cuda_compiles(m):
    # compile_ptx runs the same kernel compiler a launch does, without
    # needing a GPU, so this also catches e.g. numba-cuda/NumPy
    # incompatibilities on CPU-only hosts.
    import numba

    def _k(arr):
        i = m.grid(1)
        if i < arr.size:
            arr[i] += 1

    ptx, _ = m.compile_ptx(_k, (numba.float32[:],), cc=(7, 5))
    assert ptx


def _stop_server_smoke(m):
    # requirements.txt pins 0.3.0, whose Stop Server button clears
    # ~/.cache/sessions through the package's server extension (it also
    # serves the GEOLAB_VERSION label). Check the version, that the
    # extension's handlers import, and that its install enabled it.
    from packaging.version import Version
    assert Version(m.__version__) >= Version('0.3.0'), \
        f'jupyterlab-topbar-stop-server {m.__version__} is older than 0.3.0'
    m._jupyter_labextension_paths()
    importlib.import_module(f'{m.__name__}.handlers').setup_handlers
    config = Path(sys.prefix) / 'etc' / 'jupyter' / 'jupyter_server_config.d' / f'{m.__name__}.json'
    assert config.exists(), f'server extension not enabled: no {config}'
    assert json.loads(config.read_text())['ServerApp']['jpserver_extensions'][m.__name__], \
        f'server extension disabled in {config}'


def _sidecar_smoke(m):
    from sidecar import Sidecar  # noqa: F401


CHECKS = [
    *_section(
        'Cloud & storage',
        _cli('aws'),
        _py('awswrangler'),
        _py('boto3', lambda m: m.client('s3', region_name='us-east-1')),
        _py('fsspec', lambda m: m.filesystem('memory')),
        _py('obstore'),
        _py('s3fs', _s3fs_smoke),
    ),
    *_section(
        'Geospatial',
        _py('cartopy.crs', lambda m: m.PlateCarree(), alias='cartopy'),
        _py('contextily'),
        _py('fiona', lambda m: m.supported_drivers),
        _py('folium', lambda m: m.Map(location=[0, 0], zoom_start=2)),
        _py('osgeo.gdal', lambda m: m.VersionInfo('RELEASE_NAME'), alias='gdal'),
        _py('ipyleaflet', lambda m: m.Map()),
        _py('lonboard'),
        _py('pyproj', lambda m: m.CRS('EPSG:4326')),
        _py('shapely.geometry', lambda m: m.Point(0, 0).buffer(1).area, alias='shapely'),
    ),
    *_section(
        'Core scientific stack',
        _py('numpy', lambda m: int(m.array([1, 2, 3]).sum())),
        _py('numba', lambda m: m.njit(lambda x: x + 1)(1)),
        _py('scipy.stats', lambda m: m.norm.cdf(0), alias='scipy'),
        _py('pandas', lambda m: m.DataFrame({'a': [1, 2]}).shape),
        _py('geopandas'),
        _py('matplotlib', lambda m: m.figure.Figure(), alias='matplotlib-base'),
        _cli('dot', version_flag='-V'),
        _py('pygraphviz', lambda m: m.AGraph().add_node(1)),
        _py('xarray', lambda m: m.DataArray([1, 2, 3]).sum().item()),
        _py('netCDF4', alias='netcdf4'),
        _py('h5py'),
        _py('h5netcdf'),
        _py('pyarrow', lambda m: m.array([1, 2, 3]).to_pylist()),
        _py('zarr', lambda m: m.zeros((3,), chunks=3, dtype='f4')),
        _py('virtualizarr'),
        _py('bottleneck', lambda m: m.nansum([1.0, 2.0, float('nan'), 3.0])),
        _py('flox'),
        _py('pooch'),
        _py('dask.array', lambda m: m.ones(10, chunks=5).sum().compute(), alias='dask'),
        _py('distributed'),
        _py('dask_gateway', alias='dask-gateway'),
        _py('cvxpy', lambda m: m.Variable(name='x')),
    ),
    *_section(
        'Geo / geoscience',
        _py('dascore'),
        _cli('gmt'),
        _py('obspy', lambda m: m.UTCDateTime('2020-01-01').timestamp),
        _py('obsplus'),
        _py('pygmt'),
    ),
    *_section(
        'GPU / machine learning',
        # PyTorch & seismic ML
        _py('torch', lambda m: m.tensor([1., 2., 3.]).sum().item()),
        _py('seisbench.models', lambda m: m.PhaseNet(), alias='seisbench'),
        # Geometric / graph deep learning. torchvision/torchaudio are
        # pinned to match torch exactly (see requirements.txt).
        _py('torchvision', _torchvision_smoke),
        _py('torchaudio', _torchaudio_smoke),
        _py('networkx', lambda m: m.Graph([(1, 2), (2, 3)])),
        # torch_geometric.nn.pool.select.base calls torch.jit.script at
        # import time, and the pinned torch warns (FutureWarning) about
        # any use of torch.jit.script. Ignored narrowly, that warning
        # from that module only, so torch_geometric's own still show.
        _py('torch_geometric', _torch_geometric_smoke,
            ignore_warnings=((FutureWarning, 'torch.jit._script'),)),
        _py('torch_scatter', _built_with_cuda('torch_scatter', lambda m, torch: m.scatter_add(
            torch.tensor([1., 2., 3., 4.]), torch.tensor([0, 0, 1, 1])))),
        _py('torch_sparse', _built_with_cuda('torch_sparse', lambda m, torch: m.SparseTensor(
            row=torch.tensor([0, 1]), col=torch.tensor([1, 0])))),
        _py('torch_cluster', _built_with_cuda('torch_cluster', lambda m, torch: m.radius_graph(
            torch.rand(4, 2), r=1.5))),
        # General ML / GPU tooling. Import and library checks only, they
        # pass without a GPU; the GPU compute tests run them on the GPU.
        _py('sklearn', lambda m: m.linear_model.LinearRegression(), alias='scikit-learn'),
        _py('skimage', lambda m: m.data.camera(), alias='scikit-image'),
        _py('xgboost', _xgboost_has_cuda, alias='xgboost-cu12'),
        _py('cupy', lambda m: m.cuda.runtime.runtimeGetVersion(), alias='cupy-cuda12x'),
        _py('numba.cuda', _numba_cuda_compiles, alias='numba-cuda'),
        _py('dask_ml', alias='dask-ml'),
        _py('seaborn'),
        # Calls pynvml.nvmlInit() at import time, so it fails ("Driver Not
        # Loaded") without a running NVIDIA driver, e.g. in a docker build.
        _py('jupyterlab_nvdashboard', lambda m: m._jupyter_labextension_paths(),
            alias='jupyterlab-nvdashboard', needs_gpu=True),
        # Profiling
        _py('line_profiler'),
        _py('memory_profiler'),
        _py('snakeviz'),
        _py('watermark'),
    ),
    *_section(
        'Phase association & location',
        _py('pyocto', lambda m: m.VelocityModel0D(p_velocity=6.0, s_velocity=3.5, tolerance=2.0)),
        _py('gamma', lambda m: m.GaussianMixture(
            n_components=1, station_locs=[[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], phase_type=['p', 's']),
            alias='gmma'),
        _py('pyrocko'),
        # Helper binaries built from source (see the Dockerfile). Neither
        # has a --version flag; they print a usage message, which is
        # enough. Vel2Grid/Grid2Time/NLLoc, REAL, hypoDD, velest and
        # hyp1.40 are run for real by the functional tests below.
        _cli('pick2real'),
        _cli('ph2dt'),
    ),
    *_section(
        'Utilities',
        _py('tqdm', lambda m: list(m.tqdm(range(3), disable=True))),
        _py('requests'),
        _py('yaml', lambda m: m.safe_load('a: 1'), alias='pyyaml'),
        _cli('gs'),  # ghostscript
        _cli('ffmpeg', version_flag='-version'),
    ),
    *_section(
        'Dev tools',
        _cli('gh'),
        _cli('gh-scoped-creds'),
        _py('pytest'),
        _cli('ruff'),
    ),
    *_section(
        'Jupyter stack & extensions',
        _py('jupyterhub'),
        _py('jupyter_server'),
        _py('jupyterlab'),
        _py('ipykernel'),
        _py('jupyter_resource_usage', alias='jupyter-resource-usage'),
        _py('jupyter_ruff', alias='jupyter-ruff'),
        _py('jupyter_server_proxy', alias='jupyter-server-proxy'),
        _py('jupyterlab_git', alias='jupyterlab-git'),
        _py('jupyterlab_myst', alias='jupyterlab-myst'),
        _py('jupyterlab_code_formatter'),
        _py('jupyterlab_pygments'),
        _py('nbdime'),
    ),
    *_section(
        'pip packages & visualization',
        # EarthScope
        _py('earthscope_sdk', alias='earthscope-sdk'),
        _cli('es'),  # earthscope-cli
        _py('earthscopestraintools'),
        # Jupyter add-ons
        _py('jupyterlab_jupyterbook_navigation'),
        _py('jupyterlab_topbar_stop_server', _stop_server_smoke,
            alias='jupyterlab-topbar-stop-server'),
        # Visualization & data frames
        _py('altair', lambda m: m.Chart()),
        _py('plotly'),
        _py('polars', lambda m: m.DataFrame({'a': [1, 2]})),
        _py('vegafusion'),
        _py('vl_convert', alias='vl-convert-python'),
        _py('ipympl'),
        _py('hvplot'),
        _py('holoviews', lambda m: m.Curve([1, 2, 3])),
        _py('panel'),
    ),
    *_section(
        'Interactive widgets',
        _py('ipywidgets', lambda m: m.IntSlider(value=5, min=0, max=10)),
        _py('anywidget'),
        _py('bqplot'),
        _py('ipytree', lambda m: m.Node(name='root')),
        _py('ipycytoscape', lambda m: m.CytoscapeWidget()),
        _py('itables'),
        _py('ipydatagrid'),
        _py('sidecar', _sidecar_smoke),
    ),
]


def run_py_check(check):
    """Import check.name and run its smoke call; returns the module."""
    with warnings.catch_warnings():
        for category, module in check.ignore_warnings:
            warnings.filterwarnings('ignore', category=category, module=module)
        mod = importlib.import_module(check.name)
        if check.smoke is not None:
            check.smoke(mod)
    return mod


@pytest.mark.parametrize('check', [pytest.param(c, id=c.label) for c in CHECKS if c.kind == 'py'])
def test_import(check, request):
    if check.needs_gpu:
        request.getfixturevalue('nvidia_devices')  # skips without a GPU
    run_py_check(check)


def test_nvdashboard_installed():
    # test_import[jupyterlab-nvdashboard] needs a GPU, so a build skips
    # it. Check here that it's at least installed, with its JupyterLab
    # extension in place.
    installed_version('jupyterlab-nvdashboard')
    ext = Path(sys.prefix) / 'share' / 'jupyter' / 'labextensions' / 'jupyterlab-nvdashboard'
    assert (ext / 'package.json').exists(), f'JupyterLab extension missing: no {ext / "package.json"}'


@pytest.mark.parametrize('check', [pytest.param(c, id=c.name) for c in CHECKS if c.kind == 'cli'])
def test_cli(check, tmp_path):
    assert shutil.which(check.name), f'{check.name} is not on $PATH'
    # The exit status isn't checked: several of these exit non-zero
    # after printing usage. Failing to start at all (OSError, e.g. a
    # binary for the wrong architecture) is a failure; a hang isn't.
    # Run in a temp dir: ph2dt writes ph2dt.log to its working directory,
    # which during the build is ${HOME}, so it would end up in the image.
    try:
        subprocess.run([check.name, check.version_flag], cwd=tmp_path, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=10, check=False)
    except subprocess.TimeoutExpired:
        pass


# ──────────────────────────────────────────────────────────────
# Phase association & location: functional tests
# ──────────────────────────────────────────────────────────────
# Each check_* function runs a tool on a small synthetic dataset with a
# known answer (or, for HypoInverse, its own bundled reference case) in
# the directory it's given, raises if the tool doesn't recover it, and
# returns a one-line summary of what it recovered. FUNCTIONAL, at the
# end, lists them; test_functional runs them here, and
# test_notebook.ipynb runs the same list with run_functional().

KM_PER_DEG = 111.19  # good enough at these latitudes for a synthetic test


def _travel_time(elat, elon, edepth, slat, slon, vp):
    """Straight-line travel time in a homogeneous velocity model."""
    dlat = (elat - slat) * KM_PER_DEG
    dlon = (elon - slon) * KM_PER_DEG * math.cos(math.radians((elat + slat) / 2))
    return math.hypot(math.hypot(dlat, dlon), edepth) / vp


def _run(args, cwd, timeout, **kwargs):
    """Run a location tool; on failure, show its output in the error."""
    kwargs.setdefault('stdin', subprocess.DEVNULL)
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False, **kwargs)
    assert r.returncode == 0, (
        f'{args[0]} exited with {r.returncode}\nstdout:\n{r.stdout[-2000:]}\nstderr:\n{r.stderr[-2000:]}')
    return r


# REAL: association + location -------------------------------------
# One synthetic event at (lat 42.80, lon 13.20, depth 8.0 km), origin
# 2016-10-14 00:01:40.000 UTC (100.000 s into the day), Vp/Vs 6.2/3.3.
# 5 stations at asymmetric distances (symmetric placement gives two
# stations numerically-identical arrival times, which REAL's duplicate
# -pick filter silently drops, an easy trap when hand-building this).
# REAL also needs both P and S picks per station to associate at all,
# a P-only pick set gets silently discarded before the first selection
# stage. Each arrival = origin + travel_time(event, station, phase velocity).
def check_real(tmp_path):
    stations = {
        'STA1': (42.8500, 13.1500), 'STA2': (42.7600, 13.2600),
        'STA3': (42.8200, 13.3100), 'STA4': (42.7400, 13.1300),
        'STA5': (42.9000, 13.2300),
    }
    true_lat, true_lon, true_depth = 42.80, 13.20, 8.0
    vp, vs = 6.2, 3.3
    origin_sec = 100.0

    (tmp_path / 'pk').mkdir()
    with open(tmp_path / 'station.dat', 'w') as f:
        for sta, (lat, lon) in stations.items():
            f.write(f'{lon:.4f} {lat:.4f} NET {sta} EHZ 0.0\n')
    for sta, (lat, lon) in stations.items():
        p_arrival = origin_sec + _travel_time(true_lat, true_lon, true_depth, lat, lon, vp)
        s_arrival = origin_sec + _travel_time(true_lat, true_lon, true_depth, lat, lon, vs)
        (tmp_path / 'pk' / f'NET.{sta}.P.txt').write_text(f'{p_arrival:.3f} 1.0 0.0\n')
        (tmp_path / 'pk' / f'NET.{sta}.S.txt').write_text(f'{s_arrival:.3f} 1.0 0.0\n')

    _run(['REAL', '-D2016/10/14', '-R0.1/20/0.02/2/5', '-S3/2/5/2/0.5/0.0/1.5',
          f'-V{vp}/{vs}', 'station.dat', 'pk'], tmp_path, timeout=30)
    catalog = (tmp_path / 'catalog_sel.txt').read_text()
    assert catalog.strip(), 'REAL produced an empty catalog_sel.txt (event not associated)'
    fields = catalog.split()
    lat, lon, depth = float(fields[7]), float(fields[8]), float(fields[9])

    assert abs(lat - true_lat) < 0.01, f'lat {lat} not within 0.01 deg of true {true_lat}'
    assert abs(lon - true_lon) < 0.01, f'lon {lon} not within 0.01 deg of true {true_lon}'
    assert abs(depth - true_depth) < 1.0, f'depth {depth} not within 1 km of true {true_depth}'
    return f'associated+located at lat={lat:.4f} lon={lon:.4f} depth={depth:.2f} (true 42.80, 13.20, 8.00)'


# NLLoc: Vel2Grid -> Grid2Time -> NLLoc -----------------------------
# Same synthetic event/station geometry as the REAL test above (not a
# coincidence: lets both tests be checked against each other by hand).
# Builds a 2D travel-time grid wide enough to cover the whole 3D search
# grid plus station offsets (an undersized grid silently rejects
# observations, NLLoc will report "0 events located" with no error at
# default verbosity) and a NLLOC_OBS pick file, then runs the full
# pipeline and reads the recovered hypocenter back out of the .hyp file.
def check_nlloc(tmp_path):
    stations = {
        'STA1': (42.850, 13.150), 'STA2': (42.760, 13.260),
        'STA3': (42.820, 13.310), 'STA4': (42.740, 13.130),
        'STA5': (42.900, 13.230),
    }
    true_lat, true_lon, true_depth = 42.80, 13.20, 8.0
    vp, vs = 6.2, 3.3
    origin_sec = 100.0

    for d in ('model', 'time', 'obs', 'loc'):
        (tmp_path / d).mkdir()

    gtsrce = '\n'.join(
        f'GTSRCE {sta} LATLON {lat:.3f} {lon:.3f} 0 0.0'
        for sta, (lat, lon) in stations.items()
    )
    (tmp_path / 'test.in').write_text(f'''CONTROL 2 54321
TRANS SIMPLE {true_lat} {true_lon} 0.0

VGOUT ./model/test
VGTYPE P
VGGRID  2 161 45  0.0 0.0 -2.0  0.5 0.5 0.5  SLOW_LEN
LAYER 0.0 {vp} 0.0 {vs} 0.0 2.7 0.0

GTFILES ./model/test ./time/test P
GTMODE GRID2D ANGLES_NO
GT_PLFD 1.0e-3 0

{gtsrce}

LOCSIG geolab-gpu functional test
LOCCOM Minimal synthetic single event
LOCFILES ./obs/test.obs NLLOC_OBS ./time/test ./loc/test
LOCHYPOUT SAVE_NLLOC_ALL
LOCSEARCH OCT 10 10 4 0.01 5000 1000 0 1
LOCGRID  81 81 45  -20.0 -20.0 -2.0  0.5 0.5 0.5  PROB_DENSITY SAVE
LOCMETH EDT_OT_WT 9999.0 4 -1 -1 1.68 6 -1.0 1
LOCGAU 0.2 0.0
LOCGAU2 0.02 0.05 2.0
LOCPHASEID P P
LOCQUAL2ERR 0.1 0.5 1.0 2.0 99999.9
''')

    obs_lines = []
    for sta, (lat, lon) in stations.items():
        arrival = origin_sec + _travel_time(true_lat, true_lon, true_depth, lat, lon, vp)
        obs_lines.append(f'{sta} ? ? ? P ? 20260101 0000 {arrival:.3f} GAU 0.05 -1.0 -1.0 -1.0')
    (tmp_path / 'obs' / 'test.obs').write_text('\n'.join(obs_lines) + '\n')

    for exe in ('Vel2Grid', 'Grid2Time', 'NLLoc'):
        _run([exe, 'test.in'], tmp_path, timeout=60)

    hyp_text = (tmp_path / 'loc' / 'last.hyp').read_text()
    geo = next(line for line in hyp_text.splitlines() if line.startswith('GEOGRAPHIC')).split()
    ot = geo.index('OT')
    hour, minute, sec = int(geo[ot + 4]), int(geo[ot + 5]), float(geo[ot + 6])
    origin_recovered = hour * 3600 + minute * 60 + sec
    lat = float(geo[geo.index('Lat') + 1])
    lon = float(geo[geo.index('Long') + 1])
    depth = float(geo[geo.index('Depth') + 1])

    assert abs(lat - true_lat) < 0.01, f'lat {lat} not within 0.01 deg of true {true_lat}'
    assert abs(lon - true_lon) < 0.01, f'lon {lon} not within 0.01 deg of true {true_lon}'
    assert abs(depth - true_depth) < 1.0, f'depth {depth} not within 1 km of true {true_depth}'
    assert abs(origin_recovered - origin_sec) < 1.0, (
        f'origin time {origin_recovered}s not within 1s of true {origin_sec}s')
    return (f'Vel2Grid -> Grid2Time -> NLLoc located at lat={lat:.4f} lon={lon:.4f} depth={depth:.2f} '
            f'OT={origin_recovered:.2f}s (true 42.80, 13.20, 8.00, 100.00s)')


HYPODD_INP = '''hypoDD_2
*--- input file selection
dt.cc
*
dt.ct
*
event.sel
*
station.sel
*--- output file selection
hypoDD.loc
hypoDD.reloc
hypoDD.sta
hypoDD.res
hypoDD.src
*--- data type selection
*   IDAT   IPHA   MAXDIST
     2       1       120
*--- event clustering
* OBSCC  OBSCT   MINDIST  MAXDIST  MAXGAP
      0     0        -999     -999    -999
*--- solution control
*  ISTART  ISOLV  IAQ  NSET
      2       1     1     1
*--- data weighting and re-weighting
* NITER  WTCCP  WTCCS  WRCC  WDCC  WTCTP  WTCTS  WRCT  WDCT  DAMP
    5      0.01   0.005  -999  -999  1.00   0.5   -999  -999   20  ct
*--- 1D model, variable vp/vs ratio
1
0.00 -9
6.20 -9
1.879 -9
*--- event selection
     0
'''


# hypoDD: catalog-only (IDAT=2) double-difference relocation --------
# Two synthetic events ~140 m apart at the same depth, each started
# from a deliberately wrong initial location (~300-400 m off, in
# event.sel) with no cross-correlation data (dt.cc left empty, IDAT=2
# in hypoDD.inp). dt.ct holds the true P travel time for each event at
# each of 8 stations; 4 stations (and 2 events x 4 unknowns) is
# underdetermined for the double-difference solver, 8 is comfortably
# enough. Passes if hypoDD.reloc ends up close to the true locations,
# not just closer than where it started.
def check_hypodd(tmp_path):
    events_true = {1: (37.8800, -122.2400, 9.0), 2: (37.8810, -122.2390, 9.0)}
    events_init = {1: (37.8790, -122.2412, 9.0), 2: (37.8822, -122.2378, 9.0)}
    stations = {
        'STA1': (37.9000, -122.2600), 'STA2': (37.8600, -122.2200),
        'STA3': (37.8900, -122.2100), 'STA4': (37.8700, -122.2700),
        'STA5': (37.9100, -122.2200), 'STA6': (37.8500, -122.2600),
        'STA7': (37.8950, -122.2650), 'STA8': (37.8650, -122.2150),
    }
    vp = 6.2

    with open(tmp_path / 'station.sel', 'w') as f:
        for sta, (lat, lon) in stations.items():
            f.write(f'{sta} {lat:.4f} {lon:.4f}\n')
    with open(tmp_path / 'event.sel', 'w') as f:
        for eid, (lat, lon, dep) in events_init.items():
            f.write(f'20260101 12000000 {lat:.4f} {lon:.4f} {dep:.3f} 1.0 0.1 0.1 0.01 {eid}\n')
    with open(tmp_path / 'dt.ct', 'w') as f:
        f.write('#      1      2\n')
        for sta, (slat, slon) in stations.items():
            t1 = _travel_time(*events_true[1], slat, slon, vp)
            t2 = _travel_time(*events_true[2], slat, slon, vp)
            f.write(f'{sta}  {t1:.4f}  {t2:.4f}  1.0000  P\n')
    (tmp_path / 'dt.cc').touch()
    (tmp_path / 'hypoDD.inp').write_text(HYPODD_INP)

    _run(['hypoDD', 'hypoDD.inp'], tmp_path, timeout=30)

    recs = {}
    for line in (tmp_path / 'hypoDD.reloc').read_text().splitlines():
        f_ = line.split()
        recs[int(f_[0])] = (float(f_[1]), float(f_[2]), float(f_[3]))

    def _err_km(a, b):
        dlat = (a[0] - b[0]) * KM_PER_DEG
        dlon = (a[1] - b[1]) * KM_PER_DEG * math.cos(math.radians((a[0] + b[0]) / 2))
        return math.sqrt(dlat ** 2 + dlon ** 2 + (a[2] - b[2]) ** 2)

    assert set(recs) == {1, 2}, f'expected relocations for events 1 and 2, got {sorted(recs)}'
    err1 = _err_km(recs[1], events_true[1])
    err2 = _err_km(recs[2], events_true[2])
    assert err1 < 0.1 and err2 < 0.1, (
        f'relocated events {err1 * 1000:.0f}m / {err2 * 1000:.0f}m from true synthetic '
        f'locations, expected < 100m (initial guesses were ~300-400m off)')
    return f'relocated 2 events to within {max(err1, err2) * 1000:.0f}m of true synthetic locations'


VELEST_CMN = '''\
******* CONTROL-FILE FOR PROGRAM  V E L E S T  (28-SEPT1993) *******
*** next line contains a title (printed on output):
geolab velest functional test
***  olat       olon   icoordsystem      zshift   itrial ztrial    ised
   {olat:8.4f}   {olon_w:8.4f}      0            0.0      0     0.00       0
*** neqs   nshot   rotate
    {neqs:3d}      0      0.0
*** isingle   iresolcalc
       0          0
*** dmax    itopo    zmin     veladj    zadj   lowveloclay
   1000.0     0      -0.20       0.20    5.00       0
*** nsp    swtfac   vpvs       nmod
     1      0.75      1.730        1
***   othet   xythet    zthet    vthet   stathet
      0.01    0.01      0.01     0.1      1
*** nsinv   nshcor   nshfix     iuseelev    iusestacorr
       0       0       0           0            0
*** iturbo    icnvout   istaout   ismpout
       1         1         2        0
*** irayout   idrvout   ialeout   idspout   irflout   irfrout   iresout
       0         0         0         0         0         0         0
*** delmin   ittmax   invertratio
    0.010      30          1
*** Modelfile:
start.mod
*** Stationfile:
test.sta
*** Seismofile:

*** File with region names:

*** File with region coordinates:

*** File #1 with topo data:

*** File #2 with topo data:

*** File with Earthquake data:
test.cnv
*** File with Shot data:

*** Main print output file:
main.OUT
*** File with single event locations:

*** File with final hypocenters in *.cnv format:
final.CNV
*** File with new station corrections:
sta.COR
*** File with summary cards (e.g. for plotting):

*** File with raypoints:

*** File with derivatives:

*** File with ALEs:

*** File with Dirichlet spreads:

*** File with reflection points:

*** File with refraction points:

*** File with residuals:

******* END OF THE CONTROL-FILE FOR PROGRAM  V E L E S T  *******
'''


# VELEST: joint 1D velocity + hypocenter inversion -------------------
# The mode the aftershock-catalog workflow uses it in (simultaneous
# mode, isingle=0): invert P travel times for a 1D velocity model and
# relocate the events at the same time. Synthetic data: 24 stations
# 5-80 km from the reference point, 40 events at 3-22 km depth, true
# P velocity 6.0 km/s in every layer (so rays are straight lines and
# the travel times below are exact). VELEST starts from a deliberately
# wrong model (5.6 km/s everywhere) and from hypocenters ~2 km off and
# 3 km too deep, and passes if it recovers 6.0 km/s in every layer the
# rays sample and moves the events back near their true locations.
# A narrower station spread (all within ~40 km) leaves velocity and
# event depth/origin time trading off against each other, so VELEST
# can fit the data without fixing the model -- the 80 km aperture and
# the invertratio=1 / vthet=0.1 settings are what make this a real
# test of the velocity inversion, not just of relocation.
def check_velest(tmp_path):
    rng = random.Random(42)              # fixed seed: deterministic test
    olat, olon_w = 37.0, 120.0           # reference point; VELEST takes west longitude as positive
    true_vp, start_vp = 6.0, 5.6
    layer_tops = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    km_per_deg_lon = KM_PER_DEG * math.cos(math.radians(olat))

    def to_latlon(x_km, y_km):           # local x east / y north (km) -> lat, west-positive lon
        return olat + y_km / KM_PER_DEG, olon_w - x_km / km_per_deg_lon

    stations = {}
    for k in range(24):
        ang = 2 * math.pi * k / 24 + rng.uniform(-0.2, 0.2)
        r = rng.uniform(5, 80)
        stations[f'ST{k:02d}'] = (r * math.cos(ang), r * math.sin(ang))
    events = [(rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(3, 22)) for _ in range(40)]

    def travel_time(ev, st):
        return math.dist((ev[0], ev[1], ev[2]), (st[0], st[1], 0.0)) / true_vp

    with open(tmp_path / 'test.sta', 'w') as f:
        f.write('(a6,f7.4,a1,1x,f8.4,a1,1x,i4,1x,i1,1x,i3,1x,f5.2,2x,f5.2)\n')
        for i, (sta, (x, y)) in enumerate(stations.items(), 1):
            lat, lon_w = to_latlon(x, y)
            f.write(f'{sta:<6s}{lat:7.4f}N {lon_w:8.4f}W {0:4d} {1:1d} {i:3d} {0.0:5.2f}  {0.0:5.2f}\n')
        f.write('\n')
    with open(tmp_path / 'start.mod', 'w') as f:
        f.write(' synthetic starting model (true vp is 6.0 everywhere)\n')
        f.write(f'{len(layer_tops):3d}        vel,depth,vdamp,phase (f5.2,5x,f7.2,2x,f7.3,3x,a1)\n')
        for z in layer_tops:
            f.write(f'{start_vp:5.2f}     {z:7.2f}  {1.0:7.3f}\n')
    with open(tmp_path / 'test.cnv', 'w') as f:  # CNV: header, then 6 (station, phase, weight, travel time) per line
        for ev in events:
            lat, lon_w = to_latlon(ev[0] + 1.5, ev[1] - 1.5)  # wrong starting hypocenter
            f.write(f'260101 1200 {0.0:5.2f} {lat:7.4f}N {lon_w:8.4f}W {ev[2] + 3.0:7.2f}  {1.0:5.2f}\n')
            obs = [f'{sta:<6s}P0{travel_time(ev, st):6.2f}' for sta, st in stations.items()]
            for j in range(0, len(obs), 6):
                f.write(''.join(obs[j:j + 6]) + '\n')
            f.write('\n')
    # Every line VELEST reads is positional (blank lines = no file), so
    # the control file is written out in full, comments included.
    (tmp_path / 'velest.cmn').write_text(VELEST_CMN.format(olat=olat, olon_w=olon_w, neqs=len(events)))

    _run(['velest'], tmp_path, timeout=120)

    # velout.mod: final model, same layout as the input model file
    model_lines = (tmp_path / 'velout.mod').read_text().splitlines()
    n_layers = int(model_lines[1].split()[0])
    final_vp = [(float(line.split()[1]), float(line.split()[0])) for line in model_lines[2:2 + n_layers]]
    relocated = []
    for line in (tmp_path / 'final.CNV').read_text().splitlines():
        m = re.search(r'(\d+\.\d+)N\s+(\d+\.\d+)W\s+(-?\d+\.\d+)', line)  # event header line
        if m:
            lat, lon_w, depth = map(float, m.groups())
            relocated.append(((olon_w - lon_w) * km_per_deg_lon, (lat - olat) * KM_PER_DEG, depth))

    # Only layers lying entirely above the deepest event: one that only
    # a few deep events reach is legitimately less well constrained.
    deepest = max(ev[2] for ev in events)
    bottoms = [top for top, _ in final_vp[1:]] + [math.inf]
    sampled = [(top, vp) for (top, vp), bottom in zip(final_vp, bottoms) if bottom <= deepest]
    bad = [(top, vp) for top, vp in sampled if abs(vp - true_vp) > 0.1]
    assert not bad, f'layers not recovered to {true_vp} +/- 0.1 km/s (top km, vp): {bad}; full model {final_vp}'
    assert len(relocated) == len(events), f'final.CNV has {len(relocated)} events, expected {len(events)}'
    errors = sorted(math.dist(r, ev) for r, ev in zip(relocated, events))
    median_err = errors[len(errors) // 2]
    assert median_err < 0.5, f'median relocation error {median_err:.2f} km (started ~3.7 km off)'
    vps = ', '.join(f'{vp:.2f}' for _, vp in sampled)
    return (f'recovered vp {vps} km/s (true 6.00, start 5.60) and relocated {len(events)} '
            f'events to median {median_err * 1000:.0f} m of true')


# HypoInverse: reproduce its own bundled reference case exactly -----
# /opt/geolab-tests/hypoinverse (baked in by the Dockerfile) holds
# HypoInverse's own `testone` example files (a real Geysers-area
# earthquake: phases, station list, crustal model) plus run.hyp, a
# lightly-reordered copy of the repo's own testone.hyp command script
# with explicit blank-line answers to its interactive confirmation
# prompts (see the comment above the Dockerfile's `cat > run.hyp` step
# for why the unmodified script silently produces "SKIP BAD PHASE
# CARD" for every pick otherwise) and a trailing LOC/STOP to actually
# run the location. HypoInverse is deterministic (no iterative search
# like REAL/NLLoc use), so re-running it should reproduce the shipped
# testone.sum reference line exactly, not just "close".
def check_hypoinverse(tmp_path):
    src = Path('/opt/geolab-tests/hypoinverse')
    expected = ('20100103 0833  7.75 38 48.82 122W48.97   2.45 D 2.90 78  '
                '19  1.2 0.06  0.1  0.1 AJ   71329580 3GEY')

    for name in ('run.hyp', 'testone.phs', 'allseed.sta', 'all2000seed.fmc',
                 'all2000seed.cal', 'gey.crh', 'gey4.del'):
        shutil.copy(src / name, tmp_path / name)

    with open(tmp_path / 'run.hyp') as stdin:
        _run(['hyp1.40'], tmp_path, timeout=30, stdin=stdin)

    summary = (tmp_path / 'testone.sum').read_text().strip()
    assert summary == expected, f'summary {summary!r} != known-correct reference {expected!r}'
    return "reproduced HypoInverse's own testone reference summary line exactly"


# Shared with test_notebook.ipynb (run_functional() in test_helpers.py).
FUNCTIONAL = [
    ('REAL', check_real),
    ('NLLoc', check_nlloc),
    ('hypoDD', check_hypodd),
    ('velest', check_velest),
    ('hyp1.40', check_hypoinverse),
]


@pytest.mark.parametrize('check', [pytest.param(fn, id=label) for label, fn in FUNCTIONAL])
def test_functional(check, tmp_path):
    check(tmp_path)


# ──────────────────────────────────────────────────────────────
# Security updates
# ──────────────────────────────────────────────────────────────
# Guards the fixes from the Dockerfile's "Security updates" step and the
# certifi/urllib3 pins in environment.yml (see CHANGELOG), so a rebuild
# that silently drops one fails: e.g. conda-lock.yml regenerated without
# the pins, or a newer base image that brings conda-lock back into the
# base conda install. Each check raises if its fix is missing and returns
# a short detail otherwise. SECURITY, at the end, lists them;
# test_security runs them here, and test_notebook.ipynb runs the same
# list with run_security().

CONDA_DIR = Path(os.environ.get('CONDA_DIR', '/srv/conda'))


def check_certifi_no_emsign():
    # The fix is removing this root, so check the bundle itself too,
    # not just the version number.
    import certifi
    assert 'emSign ECC Root CA - G3' not in Path(certifi.where()).read_text(), (
        'certifi still trusts the compromised emSign ECC Root CA - G3')
    return f'{certifi.__version__}, emSign ECC Root CA - G3 not trusted'


def _at_least(dist, minimum):
    def check():
        from packaging.version import Version
        v = installed_version(dist)
        assert Version(v) >= Version(minimum), f'{dist} {v} is older than the fixed {minimum}'
        return v
    return check


def check_system_openssl(minimum='3.0.13-0ubuntu3.16'):
    # Ubuntu's OpenSSL, used by git, wget, apt (Python uses conda's own).
    v = subprocess.run(['dpkg-query', '-W', '-f=${Version}', 'libssl3t64'],
                       capture_output=True, text=True, check=True).stdout.strip()
    newer = subprocess.run(['dpkg', '--compare-versions', v, 'ge', minimum], check=False).returncode == 0
    assert newer, f'libssl3t64 {v} is older than the fixed {minimum} (apt-get upgrade missing?)'
    return v


def check_base_conda():
    # The base conda install (build tooling only) as listed in conda-meta.
    from packaging.version import Version
    pkgs = {}
    for p in (CONDA_DIR / 'conda-meta').glob('*.json'):
        rec = json.loads(p.read_text())
        pkgs[rec['name']] = rec['version']
    leftover = [n for n in ('conda-lock', 'gitpython', 'dulwich', 'virtualenv') if n in pkgs]
    assert not leftover, f'should have been removed from {CONDA_DIR}: {leftover}'
    for name, minimum in (('certifi', '2026.10.19'), ('urllib3', '2.8.0'), ('cryptography', '50')):
        assert Version(pkgs[name]) >= Version(minimum), (
            f'{name} {pkgs[name]} in {CONDA_DIR} is older than the fixed {minimum}')
    return 'conda-lock/GitPython/dulwich/virtualenv removed; certifi, urllib3, cryptography fixed'


# Shared with test_notebook.ipynb (run_security() in test_helpers.py).
SECURITY = [
    ('security: certifi', check_certifi_no_emsign),
    ('security: certifi >= 2026.10.19', _at_least('certifi', '2026.10.19')),
    ('security: urllib3 >= 2.8.0', _at_least('urllib3', '2.8.0')),
    ('security: system OpenSSL', check_system_openssl),
    ('security: base conda install', check_base_conda),
]


@pytest.mark.parametrize('check', [pytest.param(fn, id=label) for label, fn in SECURITY])
def test_security(check):
    check()


# ──────────────────────────────────────────────────────────────
# GPU compute
# ──────────────────────────────────────────────────────────────
# The import checks above pass without a GPU; these actually compute on
# one. Each check raises if it can't and returns a short detail
# otherwise. GPU, at the end, lists them, the driver check first: a
# driver mismatch makes every CUDA call fail and torch only reports that
# there's no GPU, so the driver check says why. test_notebook.ipynb runs
# the same list with run_gpu().
#
# Here they run only when the container has NVIDIA device nodes, i.e. it
# was started with `docker run --gpus all` (or scheduled onto a GPU
# node); `docker build` never has them. GEOLAB_REQUIRE_GPU=1 fails
# instead of skipping, for running these on purpose on a GPU host.

def _cuda():
    import torch
    assert torch.cuda.is_available(), (
        'No GPU visible to this container. Re-run with `docker run --gpus all ...` '
        '(needs nvidia-container-toolkit on the host), or confirm a GPU was '
        'actually scheduled onto this session.')
    return torch.device('cuda')


def check_gpu_driver():
    # The kernel module always comes from the host; libcuda.so.1 (what
    # every CUDA call goes through) is either baked into the image
    # (NVIDIA_DRIVER_VERSION in the Dockerfile) or, for an image built
    # with NVIDIA_DRIVER_VERSION=none, the host's own, mounted by
    # nvidia-container-toolkit. The two must be the exact same version.
    baked = ' '.join(
        line[3:] for line in subprocess.run(
            ['dpkg-query', '-W', '-f=${db:Status-Abbrev}${Package} ${Version}\n', 'libnvidia-compute-*'],
            capture_output=True, text=True, check=False,
        ).stdout.splitlines()
        if line.startswith('ii ')
    ) or 'none (built with NVIDIA_DRIVER_VERSION=none)'
    nvrm = Path('/proc/driver/nvidia/version')
    assert nvrm.exists(), (
        f'No NVIDIA kernel driver visible to this container (no {nvrm}); '
        f'driver baked into this image: {baked}')
    kernel = re.search(r'NVRM version:.*?\s(\d+\.\d+(?:\.\d+)?)\s', nvrm.read_text()).group(1)
    try:
        ctypes.CDLL('libcuda.so.1')
    except OSError as e:
        raise AssertionError(
            f'No libcuda.so.1 in this container ({e}): the image has no driver '
            '(NVIDIA_DRIVER_VERSION=none) and nvidia-container-toolkit did not mount '
            "the host's. Run with `docker run --gpus all ...`.") from None
    libcuda = next(
        Path(line.split()[-1]) for line in Path('/proc/self/maps').read_text().splitlines()
        if '/libcuda.so' in line
    )
    in_use = re.search(r'libcuda\.so\.(\d+\.\d+(?:\.\d+)?)$', libcuda.name).group(1)
    assert in_use == kernel, (
        f'libcuda {in_use} ({libcuda}) does not match the host kernel driver {kernel}, so CUDA '
        'cannot work. Rebuild the image with --build-arg NVIDIA_DRIVER_VERSION set to '
        "a branch that installs exactly the host's version, or with "
        "NVIDIA_DRIVER_VERSION=none to use the host's driver (see \"Building for "
        'other NVIDIA drivers" in README.md).')
    return f'host kernel driver {kernel}, libcuda in use {in_use} ({libcuda}); baked into image: {baked}'


def check_gpu_torch():
    import torch
    device = _cuda()
    a = torch.randn(4096, 4096, device=device)
    b = torch.randn(4096, 4096, device=device)
    c = a @ b
    torch.cuda.synchronize()  # the matmul is async; wait for it to finish
    assert c.is_cuda and c.shape == (4096, 4096)
    return f'4096x4096 matmul on {torch.cuda.get_device_name(0)}'


def check_gpu_cupy():
    # Matmul on the GPU, checked against NumPy on the CPU.
    import cupy as cp
    import numpy as np
    _cuda()
    x = np.random.rand(512, 512).astype(np.float32)
    assert np.allclose(cp.asnumpy(cp.asarray(x) @ cp.asarray(x)), x @ x, rtol=1e-3, atol=1e-3)
    return 'matmul on GPU matches NumPy'


def check_gpu_numba():
    import numpy as np
    from numba import cuda as numba_cuda
    _cuda()

    @numba_cuda.jit
    def _add_one(arr):
        i = numba_cuda.grid(1)
        if i < arr.size:
            arr[i] += 1

    # Size the launch from the data (blocks = ceil(n / threads_per_block)),
    # the standard CUDA pattern. ~1M elements gives 4096 blocks, enough to
    # spread across every SM on the GPU; a tiny fixed launch (e.g. 4 blocks)
    # leaves most of it idle and Numba warns about low occupancy.
    n = 1 << 20
    threads_per_block = 256
    blocks = (n + threads_per_block - 1) // threads_per_block
    d_arr = numba_cuda.to_device(np.zeros(n, dtype=np.float32))
    _add_one[blocks, threads_per_block](d_arr)
    assert (d_arr.copy_to_host() == 1).all()
    return f'CUDA kernel ran ({blocks} blocks x {threads_per_block} threads)'


def check_gpu_xgboost():
    # With device='cuda' and no usable GPU, XGBoost warns and silently
    # falls back to CPU, so check the device it actually used.
    import numpy as np
    import xgboost as xgb
    _cuda()
    X = np.random.rand(1000, 10)
    model = xgb.XGBRegressor(n_estimators=10, tree_method='hist', device='cuda').fit(X, X.sum(axis=1))
    used = json.loads(model.get_booster().save_config())['learner']['generic_param']['device']
    assert used.startswith('cuda'), f'xgboost trained on {used!r}, not the GPU'
    return f'trained on {used}'


def check_gpu_pyg_kernels():
    # Compiled only for the architectures in TORCH_CUDA_ARCH_LIST
    # (default 7.5, the Tesla T4 on the GeoLab GPU host; see the
    # Dockerfile), so check this GPU is one of them first: otherwise the
    # ops fail with a cryptic "no kernel image is available for
    # execution on the device".
    import torch
    device = _cuda()
    gpu_arch = '{}.{}'.format(*torch.cuda.get_device_capability())
    built_for = os.environ.get('TORCH_CUDA_ARCH_LIST', '')
    assert gpu_arch in built_for.replace('+PTX', '').split(';'), (
        f'This GPU ({torch.cuda.get_device_name(0)}, compute capability {gpu_arch}) is not '
        f'one torch_scatter/torch_sparse/torch_cluster were compiled for ({built_for!r}). '
        f'Rebuild the image with --build-arg TORCH_CUDA_ARCH_LIST="{gpu_arch}".')
    import torch_cluster
    import torch_scatter
    import torch_sparse

    out = torch_scatter.scatter_add(torch.ones(4, device=device), torch.tensor([0, 0, 1, 1], device=device))
    assert out.is_cuda and out.tolist() == [2.0, 2.0], out
    adj = torch_sparse.SparseTensor(row=torch.tensor([0, 1], device=device),
                                    col=torch.tensor([1, 0], device=device), sparse_sizes=(2, 2))
    assert torch.equal(adj.matmul(torch.eye(2, device=device)),
                       torch.tensor([[0., 1.], [1., 0.]], device=device))
    edges = torch_cluster.radius_graph(torch.rand(64, 2, device=device), r=0.3)
    assert edges.is_cuda
    return f'CUDA kernels ran on compute capability {gpu_arch}'


# Shared with test_notebook.ipynb (run_gpu() in test_helpers.py).
GPU = [
    ('GPU: NVIDIA driver', check_gpu_driver),
    ('GPU: torch', check_gpu_torch),
    ('GPU: CuPy', check_gpu_cupy),
    ('GPU: Numba', check_gpu_numba),
    ('GPU: XGBoost', check_gpu_xgboost),
    ('GPU: torch_scatter/torch_sparse/torch_cluster', check_gpu_pyg_kernels),
]


@pytest.fixture(scope='module')
def nvidia_devices():
    if not Path('/dev/nvidiactl').exists():
        msg = ('no NVIDIA device nodes (/dev/nvidiactl): this is a docker build, '
               'or the container was started without --gpus all')
        if os.environ.get('GEOLAB_REQUIRE_GPU') == '1':
            pytest.fail(msg)
        pytest.skip(msg)


@pytest.mark.parametrize('check', [pytest.param(fn, id=label) for label, fn in GPU])
def test_gpu(check, nvidia_devices):
    check()
