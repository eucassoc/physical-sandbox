"""Copy the stage's page from a build of the Node-RED pane, or check that the copy here is that build.

    python tools/copy_stage_page.py /path/to/node-red-contrib-physical-sandbox          # copy
    python tools/copy_stage_page.py /path/to/node-red-contrib-physical-sandbox --check  # exit 1 when they differ

The page (src/physical_sandbox/stage_page/) is not written here: it is the pane's own built page
(dist/pane/ after `npm run build` there), so the stage and the pane are the same screen. SOURCE.json says which
commit it was built from and the sha256 of every file.
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

FILES = ["index.html", "main.js", "draco/draco_decoder.js", "draco/draco_decoder.wasm", "draco/draco_wasm_wrapper.js"]
PAGE = Path(__file__).parent.parent / "src" / "physical_sandbox" / "stage_page"


def main(argv) -> int:
    if not argv or argv[0].startswith("-"):
        print(__doc__)
        return 2
    repo, check = Path(argv[0]), "--check" in argv
    built = repo / "dist" / "pane"
    missing = [name for name in FILES if not (built / name).is_file()]
    if missing:
        print(f"{built} has no {', '.join(missing)}: run `npm run build` in {repo} first")
        return 2
    sums = {name: hashlib.sha256((built / name).read_bytes()).hexdigest() for name in FILES}
    if check:
        kept = json.loads((PAGE / "SOURCE.json").read_text())["files"]
        differ = [name for name in FILES if kept.get(name) != sums[name]]
        print("same" if not differ else "differ: " + ", ".join(differ))
        return 1 if differ else 0
    dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--", "src"], capture_output=True, text=True).stdout.strip()
    if dirty:
        print(f"{repo}/src has changes that are not committed: the copy would name a commit it was not built from")
        return 2
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    for name in FILES:
        (PAGE / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(built / name, PAGE / name)
    shutil.copyfile(repo / "THIRD_PARTY_LICENSES", PAGE / "THIRD_PARTY_LICENSES")
    (PAGE / "SOURCE.json").write_text(json.dumps({
        "what": "the built page of the Node-RED pane (dist/pane), copied as it is",
        "repository": "https://github.com/eucassoc/node-red-contrib-physical-sandbox", "commit": commit, "files": sums}, indent=2) + "\n")
    print(f"copied {len(FILES)} files from {commit[:7]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
