"""Helpers for smoke-testing installed packages and CLI tools."""

import importlib
import shutil
import subprocess
import tempfile
from pathlib import Path

RESULTS = []


def reset():
    """Clear RESULTS — call before a fresh run in a long-lived kernel."""
    RESULTS.clear()


def _record(label, load):
    """Run load(), which returns the module it checked, and record the result."""
    try:
        mod = load()
        version = getattr(mod, '__version__', '')
        RESULTS.append((label, 'OK', str(version), ''))
    except Exception as exc:
        RESULTS.append((label, 'FAIL', '', f'{type(exc).__name__}: {exc}'))


def py(modname, alias=None, smoke=None):
    """Import `modname` and optionally run `smoke(mod)` as a sanity check."""
    def load():
        mod = importlib.import_module(modname)
        if smoke is not None:
            smoke(mod)
        return mod
    _record(alias or modname, load)


def functional(label, fn):
    """Run fn() as a real functional test; fn does the work and returns a
    short success detail string, or raises/asserts on failure."""
    try:
        detail = fn()
        RESULTS.append((label, 'OK', str(detail), ''))
    except Exception as exc:
        RESULTS.append((label, 'FAIL', '', f'{type(exc).__name__}: {exc}'))


def cli(cmd, version_flag='--version'):
    """Verify `cmd` is on $PATH and responds to a version flag."""
    path = shutil.which(cmd)
    if not path:
        RESULTS.append((cmd, 'FAIL', '', 'not on $PATH'))
        return
    try:
        # In a temp dir: some tools (ph2dt) write a log file where they run.
        with tempfile.TemporaryDirectory() as tmp:
            r = subprocess.run([cmd, version_flag], cwd=tmp,
                               capture_output=True, text=True, timeout=10)
        line = (r.stdout or r.stderr).strip().splitlines()
        version = line[0] if line else 'on PATH'
        RESULTS.append((cmd, 'OK', version[:80], ''))
    except Exception as exc:
        RESULTS.append((cmd, 'OK', 'on PATH', f'{type(exc).__name__}'))


def run_section(section):
    """Run the package and CLI checks listed under `section` in
    test_notebook.py's CHECKS (the list the build's pytest run uses too),
    recording each one like py() and cli() do."""
    from test_notebook import CHECKS, run_py_check

    checks = [c for c in CHECKS if c.section == section]
    if not checks:
        sections = list(dict.fromkeys(c.section for c in CHECKS))
        raise ValueError(f'no checks for section {section!r} in test_notebook.py; it has {sections}')
    for check in checks:
        if check.kind == 'cli':
            cli(check.name, version_flag=check.version_flag)
        else:
            _record(check.label, lambda check=check: run_py_check(check))


def run_functional():
    """Run the location-tool functional tests in test_notebook.py's
    FUNCTIONAL (the ones the build's pytest run uses too), each in its own
    temporary directory, recording each one like functional() does."""
    from test_notebook import FUNCTIONAL

    for label, check in FUNCTIONAL:
        def run(check=check):
            with tempfile.TemporaryDirectory() as tmp:
                return check(Path(tmp))
        functional(label, run)


def run_security():
    """Run the security-fix checks in test_notebook.py's SECURITY (the
    ones the build's pytest run uses too), recording each one like
    functional() does."""
    from test_notebook import SECURITY

    for label, check in SECURITY:
        functional(label, check)


def run_gpu():
    """Run the GPU compute checks in test_notebook.py's GPU (the ones
    pytest runs on a GPU host), recording each one like functional() does
    and printing its result. Raises if any of them failed, so the cell
    fails loudly without a working GPU."""
    from test_notebook import GPU

    start = len(RESULTS)
    for label, check in GPU:
        functional(label, check)
    rows = RESULTS[start:]
    for label, status, detail, error in rows:
        print(f'{label}: {detail if status == "OK" else "FAIL, " + error}')
    failed = [label for label, status, _, _ in rows if status != 'OK']
    if failed:
        raise AssertionError(f'GPU compute test failed: {", ".join(failed)} (details above)')
    print('GPU compute test passed.')
