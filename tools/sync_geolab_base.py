#!/usr/bin/env python3
"""Apply geolab-base changes to geolab-gpu.

geolab-gpu's Dockerfile, apt.txt, environment.yml, and requirements.txt
are geolab-base's plus GPU-specific changes. This applies whatever
changed in geolab-base since the last sync to them with a three-way
merge (git merge-file), so the GPU changes are kept. Where both sides
only added lines after the same unchanged lines (e.g. geolab-base adds
a package at the end of a list that geolab-gpu also appends to), both
are kept, geolab-base's first. Where both sides changed the same lines,
the file is left with conflict markers to resolve by hand.

The geolab-base commit last synced is recorded in tools/geolab-base-ref
(a commit in EarthScope/GeoLab, whose geolab-base/ directory is the
source). The parent image copies the whole geolab-gpu/ directory into
the image, so this script and its state live in tools/ instead.

Usage (from anywhere in this repo):
    python tools/sync_geolab_base.py [--base-repo PATH] [--ref REF] [--lock]

    --base-repo  a local clone of EarthScope/GeoLab with history back to
                 the recorded commit (default: none; EarthScope/GeoLab
                 is cloned from GitHub into a temporary directory, so the
                 sync always reads the current github.com/EarthScope/
                 GeoLab/tree/main/geolab-base)
    --ref        the geolab-base commit, branch, or tag to sync to
                 (default: origin/main; with --base-repo, run `git
                 fetch` there first)
    --lock       regenerate geolab-gpu/conda-lock.yml if environment.yml
                 changed (needs conda-lock; without --lock, the command
                 to run is printed instead)

Exit status: 0 = up to date or merged cleanly, 1 = error,
2 = merged with conflicts (resolve the conflict markers, then
regenerate conda-lock.yml if environment.yml changed).
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_URL = "https://github.com/EarthScope/GeoLab.git"
GPU_DIR = ROOT / "geolab-gpu"
REF_FILE = ROOT / "tools" / "geolab-base-ref"
BASE_DIR = "geolab-base"
FILES = ["Dockerfile", "apt.txt", "environment.yml", "requirements.txt"]
LOCK_CMD = [
    "conda-lock", "lock", "-f", "environment.yml", "-p", "linux-64",
    "--virtual-package-spec", "virtual-packages.yml",
    "--lockfile", "conda-lock.yml",
]


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True
    ).stdout


def resolve(repo, ref):
    try:
        return git(repo, "rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}").decode().strip()
    except subprocess.CalledProcessError:
        sys.exit(f"error: {ref} is not a commit in {repo} (fetch it, or clone with full history)")


def with_final_newline(data):
    # geolab-base's apt.txt has no final newline and geolab-gpu's does;
    # without this, its last line counts as changed on both sides.
    return data if not data or data.endswith(b"\n") else data + b"\n"


def resolve_appends(text):
    """Resolve the conflicts in diff3-style merge output where both sides
    kept the original lines and only added after them: the original, then
    geolab-base's additions, then geolab-gpu's. Returns the text and the
    number of conflicts left."""
    lines = text.splitlines(keepends=True)
    out, left, i = [], 0, 0
    while i < len(lines):
        if not lines[i].startswith("<<<<<<< "):
            out.append(lines[i])
            i += 1
            continue
        start, ours, orig, theirs = i, [], [], []
        section = ours
        i += 1
        while not lines[i].startswith(">>>>>>> "):
            if lines[i].startswith("||||||| "):
                section = orig
            elif lines[i] == "=======\n":
                section = theirs
            else:
                section.append(lines[i])
            i += 1
        i += 1
        n = len(orig)
        if ours[:n] == orig and theirs[:n] == orig:
            out += orig + theirs[n:] + ours[n:]
        else:
            out += lines[start:i]
            left += 1
    return "".join(out), left


def write_github_output(**values):
    # Lets the GitHub workflow use the result in later steps.
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            for key, value in values.items():
                f.write(f"{key}={value}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base-repo", type=Path)
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()

    if args.base_repo is not None:
        return sync(args)
    with tempfile.TemporaryDirectory() as tmp:
        # Blobless: the full commit history (needed to find the recorded
        # commit), but file contents are only downloaded for the few
        # files `git show` reads.
        print(f"Cloning {BASE_URL}...")
        subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout",
                        BASE_URL, tmp], check=True)
        args.base_repo = Path(tmp)
        return sync(args)


def sync(args):
    old = REF_FILE.read_text().strip()
    old = resolve(args.base_repo, old)
    new = resolve(args.base_repo, args.ref)
    print(f"geolab-base: {old[:8]} -> {new[:8]} ({args.ref} in {args.base_repo})")
    if old == new:
        print("Already up to date.")
        write_github_output(old=old, new=new, changed="", conflicts="")
        return 0

    changed, conflicts = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for name in FILES:
            before = git(args.base_repo, "show", f"{old}:{BASE_DIR}/{name}")
            after = git(args.base_repo, "show", f"{new}:{BASE_DIR}/{name}")
            if before == after:
                continue
            target = GPU_DIR / name
            inputs = {"ours": target.read_bytes(), "before": before, "after": after}
            for key, data in inputs.items():
                (Path(tmp) / key).write_bytes(with_final_newline(data))
            # The exit status is the number of conflicts, or negative
            # (255) on error.
            result = subprocess.run([
                "git", "merge-file", "-p", "--diff3",
                "-L", f"geolab-gpu/{name}",
                "-L", f"geolab-base@{old[:8]}",
                "-L", f"geolab-base@{new[:8]}",
                *(str(Path(tmp) / key) for key in inputs),
            ], capture_output=True)
            if result.returncode < 0 or result.returncode > 127:
                sys.exit(f"error: git merge-file failed on {name}: {result.stderr.decode()}")
            merged, left = resolve_appends(result.stdout.decode("utf-8"))
            target.write_bytes(merged.encode("utf-8"))
            changed.append(name)
            if left:
                conflicts.append(name)
                print(f"  {name}: CONFLICT ({left})")
            elif result.returncode:
                print(f"  {name}: merged (additions from both sides at the same place, geolab-base's first)")
            else:
                print(f"  {name}: merged")

    REF_FILE.write_text(new + "\n")
    if not changed:
        print("geolab-base changed, but none of the synced files did.")
    write_github_output(old=old, new=new, short=new[:8],
                        changed=" ".join(changed), conflicts=" ".join(conflicts))

    if "environment.yml" in changed and "environment.yml" not in conflicts:
        if args.lock:
            print("Regenerating geolab-gpu/conda-lock.yml...")
            subprocess.run(LOCK_CMD, cwd=GPU_DIR, check=True)
        else:
            print("environment.yml changed: regenerate conda-lock.yml with\n"
                  f"  cd geolab-gpu && {' '.join(LOCK_CMD)}")
    if conflicts:
        print(f"Resolve the conflict markers in: {', '.join(conflicts)}")
        if "environment.yml" in conflicts:
            print(f"then regenerate conda-lock.yml with\n  cd geolab-gpu && {' '.join(LOCK_CMD)}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
