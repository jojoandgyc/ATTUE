"""Prepare a private source or development prefix for the offline OpenVINS experiment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

COMMIT = "93adc241390d13e99232652cf05cbe18a93c7bea"
REPO = "rpng/open_vins"


def read_exact(url, limit):
    with urlopen(url, timeout=20) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("download exceeds expected size")
    return data


def fetch_source(root):
    tree = json.loads(read_exact(f"https://api.github.com/repos/{REPO}/git/trees/{COMMIT}?recursive=1", 2_000_000))
    if tree.get("truncated") or not tree.get("tree"):
        raise RuntimeError("incomplete source tree")
    def needed(name):
        module = name.split("/")[0]
        return (module in ("ov_core", "ov_init", "ov_msckf") and "/src/" in name
                and name.endswith((".cpp", ".cc", ".h", ".hpp"))
                or name.startswith("config/euroc_mav/") or name == "LICENSE")
    selected = [n for n in tree["tree"] if n["type"] == "blob" and needed(n["path"])]
    if not selected or sum(n["size"] for n in selected) > 8_000_000:
        raise ValueError("unexpected upstream source set")
    def fetch(row):
        name = row["path"]
        dest = root / name
        if root.resolve() not in dest.resolve().parents:
            raise ValueError("invalid tree path")
        data = read_exact(f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{name}", row["size"])
        header = b"blob " + str(len(data)).encode() + b"\0"
        if len(data) != row["size"] or hashlib.sha1(header + data).hexdigest() != row["sha"]:
            raise ValueError("upstream Git blob hash mismatch " + name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(fetch, selected))
    (root / "ATTUE_SOURCE_COMMIT").write_text(COMMIT + "\n", encoding="ascii")


def extract_packages(root):
    import apt
    import apt_pkg
    apt_pkg.config.set("APT::Install-Recommends", "false")
    cache = apt.Cache()
    for name in ("libceres-dev", "libopencv-core-dev", "libopencv-imgproc-dev", "libopencv-calib3d-dev",
                 "libopencv-video-dev", "libopencv-imgcodecs-dev", "libopencv-contrib-dev"):
        cache[name].mark_install()
    versions = [p.candidate for p in cache.get_changes() if p.marked_install or p.marked_upgrade]
    if sum(v.size for v in versions) > 60_000_000:
        raise ValueError("private deb download exceeds 60 MB on this host")
    specs = [(v.package.name, v.uri.replace("http://", "https://", 1), v.size, v.record["SHA256"], v.version)
             for v in versions]
    archives = root / "archives"
    archives.mkdir()
    prefix = root / "prefix"
    prefix.mkdir()
    def fetch(spec):
        name, url, size, sha, version = spec
        data = read_exact(url, size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("APT archive hash mismatch " + name)
        path = archives / (name + ".deb")
        path.write_bytes(data)
        return path
    with ThreadPoolExecutor(5) as pool:
        for archive in pool.map(fetch, specs):
            subprocess.run(["dpkg-deb", "-x", archive, prefix], check=True)
    (root / "packages.json").write_text(json.dumps(specs, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["source", "debs"])
    parser.add_argument("new_directory", type=Path)
    args = parser.parse_args()
    args.new_directory.mkdir(parents=True, exist_ok=False)
    if args.command == "source":
        fetch_source(args.new_directory)
    else:
        extract_packages(args.new_directory)
