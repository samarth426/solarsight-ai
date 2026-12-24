"""Download the images this project uses (about 0.9 GB) from the official
SDOBenchmark repository. Resumable: run it again if it stops.

It clones only the file index, then fetches just the images we need: all ten
channels at T-10min, plus 131 and magnetogram at T-12h."""
import re, subprocess, sys, time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solarsight.data import INPUTS, RAW, ROOT, STEP_HOURS, TOLERANCE_H, load_meta

REPO, BATCH = "https://github.com/i4Ds/SDOBenchmark.git", 2500
NAME = re.compile(r"(training|test)/(\d+)/([\d_]+)/([\dT-]+)__(\w+)\.jpg")


def wanted(listing):
    start = {(s, i): t.to_pydatetime(warn=False) for s in ("training", "test") for i, t in load_meta(s)[["id", "start"]].itertuples(index=False)}
    have = {p.relative_to(RAW).as_posix() for p in RAW.rglob("*.jpg")}
    for line in listing:
        info, path = line.split("\t")
        m = NAME.fullmatch(path)
        if not m or path in have:
            continue
        h = (datetime.strptime(m[4], "%Y-%m-%dT%H%M%S") - start[m[1], f"{m[2]}_{m[3]}"]).total_seconds() / 3600
        if any(c == m[5] and abs(STEP_HOURS[s] - h) <= TOLERANCE_H for s, c in INPUTS):
            yield info.split()[2], path


def fetch(repo, todo):
    git = ["git", "-C", str(repo)]
    for i in range(0, len(todo), BATCH):
        part = todo[i:i + BATCH]
        ids = "".join(o + "\n" for o in sorted({o for o, _ in part})).encode()
        for attempt in range(4):
            if subprocess.run(git + ["-c", "fetch.negotiationAlgorithm=noop", "-c", "gc.auto=0", "fetch", "-q", "origin", "--no-tags",
                                     "--no-write-fetch-head", "--filter=blob:none", "--stdin"], input=ids).returncode == 0:
                break
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("download failed; run the script again to resume")
        p = subprocess.Popen(git + ["cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        for oid, path in part:
            p.stdin.write(oid.encode() + b"\n"); p.stdin.flush()
            blob = p.stdout.read(int(p.stdout.readline().split()[2])); p.stdout.read(1)
            f = RAW / path; f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp"); tmp.write_bytes(blob); tmp.replace(f)
        p.stdin.close(); p.wait()
        print(f"{i + len(part)}/{len(todo)}", flush=True)


if __name__ == "__main__":
    repos = [ROOT / f"data/cache/repo{n}" for n in range(4)]
    for r in repos:
        if not r.exists():
            r.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", "--depth", "1", "-b", "data-full", REPO, str(r)], check=True)
    listing = subprocess.run(["git", "-C", str(repos[0]), "ls-tree", "-r", "HEAD"], capture_output=True, text=True, check=True).stdout.splitlines()
    todo = list(wanted(listing)); print(len(todo), "images to download")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, repos, [todo[n::4] for n in range(4)]))
    print("done")
