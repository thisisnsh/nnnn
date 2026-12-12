"""Run a notebook on the remote GPU and bring its outputs back into the local file.

python3 gpu.py run 26    send the code, run every cell, then save the outputs here
python3 gpu.py pull 26   reconnect to a run that is still going, or already finished
python3 gpu.py stop 26   stop a run

The run lives on the GPU machine, so it survives a dropped connection or Ctrl-C.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HOST = os.environ.get("GPU_HOST", "vast")
REMOTE = os.environ.get("GPU_DIR", "/workspace/nnnn")
RUNS = REMOTE + "/.runs"
REPO = Path(__file__).resolve().parent

# runs on the GPU machine: executes the notebook and saves a snapshot every few seconds
RUNNER = r"""
import json, os, sys, threading, traceback
import nbformat
from nbclient import NotebookClient

run, repo = sys.argv[1:]
nb = nbformat.read(run + "/input.ipynb", as_version=4)
for cell in nb.cells:
    if cell.cell_type == "code":
        cell.outputs, cell.execution_count = [], None


def write(name, text):
    with open(run + "/" + name + ".tmp", "w") as f:
        f.write(text)
    os.replace(run + "/" + name + ".tmp", run + "/" + name)


def snapshot():
    text = ""
    for i, cell in enumerate(nb.cells):
        for output in cell.get("outputs", []):
            if output.output_type == "stream":
                text += output.text
            elif output.output_type == "error":
                text += "\n[cell %d] %s: %s\n" % (i, output.ename, output.evalue)
    write("log", text)


done = threading.Event()


def loop():
    while not done.wait(5):
        try:
            snapshot()
        except Exception:
            pass


thread = threading.Thread(target=loop)
thread.start()
status = "failed"
try:
    NotebookClient(
        nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": repo}}
    ).execute()
    status = "finished"
except BaseException:
    write("traceback", traceback.format_exc())
finally:
    done.set()
    thread.join()
    snapshot()
    write("output.ipynb", nbformat.writes(nb))
    write("status", status + "\n")
"""


def retry(command, **kwargs):
    # 255 is ssh itself failing, 12 and 30 are rsync losing the connection
    for attempt in range(40):
        result = subprocess.run(command, capture_output=True, **kwargs)
        if result.returncode not in (255, 12, 30):
            return result
        time.sleep(min(3 + attempt, 15))
    sys.exit("could not reach the GPU machine: " + result.stderr.decode()[-300:])


def ssh(script, data=None, check=True):
    result = retry(["ssh", "-o", "ConnectTimeout=15", HOST, script], input=data)
    if check and result.returncode:
        sys.exit("remote command failed: " + result.stderr.decode()[-600:])
    return result.stdout


def rsync(*args):
    result = retry(["rsync", "-az", "--partial", *args], cwd=REPO)
    if result.returncode:
        sys.exit("rsync failed: " + result.stderr.decode()[-600:])


def find(name):
    matches = sorted(REPO.glob(f"{name}*.ipynb"))
    if len(matches) != 1:
        sys.exit(f"{name!r} matches {len(matches)} notebooks")
    return matches[0]


def start(notebook):
    run = f"{RUNS}/{notebook.stem}"
    state = ssh(f"cat {run}/current/status 2>/dev/null || true").decode().strip()
    if state == "running":
        sys.exit("already running: use pull to follow it, or stop it first")

    print("sending code")
    data_files = [p.name for p in REPO.glob("inputs-*")]
    rsync("--exclude", "__pycache__", "modules", *data_files, f"{HOST}:{REMOTE}/")

    # a fresh folder per run; mkdir fails on a retry, so a run never starts twice
    this_run = f"{run}/{time.strftime('%Y%m%d-%H%M%S')}"
    ssh(f"mkdir -p {this_run}")
    ssh(f"cat > {this_run}/runner.py", RUNNER.encode())
    ssh(f"cat > {this_run}/input.ipynb", notebook.read_bytes())
    ssh(
        f"mkdir {this_run}/started 2>/dev/null || exit 0; cd {this_run}; "
        f"echo running > status; ln -sfn {this_run} {run}/current; "
        f"mkdir -p {REMOTE}/checkpoints; "
        f"setsid nohup /usr/bin/python3 runner.py {this_run} {REMOTE} "
        f"> runner.log 2>&1 < /dev/null & echo $! > {this_run}/pid"
    )
    print("running; Ctrl-C only stops watching, the run keeps going")


def follow(notebook):
    current = f"{RUNS}/{notebook.stem}/current"
    seen = 0
    while True:
        # status first, then the log, so a finished run's log is complete
        reply = ssh(
            f"cat {current}/status 2>/dev/null || echo missing; "
            f"kill -0 $(cat {current}/pid) 2>/dev/null && echo alive || echo dead; "
            f"tail -c +{seen + 1} {current}/log 2>/dev/null || true"
        )
        status, alive, text = reply.split(b"\n", 2)
        status = status.decode()
        sys.stdout.write(text.decode(errors="replace"))
        sys.stdout.flush()
        seen += len(text)
        if status == "missing":
            sys.exit("no run found for this notebook")
        if status != "running":
            return status
        if alive == b"dead":
            # it may have finished between the two checks
            status = ssh(f"cat {current}/status").decode().strip()
            return "died" if status == "running" else status
        time.sleep(10)


def source(cell):
    return "".join(cell["source"])


def clean(outputs):
    # join consecutive prints, the way Jupyter saves them
    merged = []
    for output in outputs:
        last = merged[-1] if merged else None
        if (
            last
            and output["output_type"] == last["output_type"] == "stream"
            and output["name"] == last["name"]
        ):
            last["text"] = "".join(last["text"]) + "".join(output["text"])
        else:
            merged.append(dict(output))
    for output in merged:
        if output["output_type"] == "stream":
            output["text"] = "".join(output["text"]).splitlines(keepends=True)
    return merged


def save_outputs(notebook):
    remote = f"{RUNS}/{notebook.stem}/current/output.ipynb"
    executed = [
        cell
        for cell in json.loads(ssh(f"cat {remote}"))["cells"]
        if cell["cell_type"] == "code"
    ]
    local = json.loads(notebook.read_text(encoding="utf-8"))

    # only outputs change, and only in cells whose code is what actually ran
    changed = 0
    for cell in local["cells"]:
        if cell["cell_type"] != "code":
            continue
        match = next((c for c in executed if source(c) == source(cell)), None)
        if match is None:
            changed += 1
            continue
        executed.remove(match)
        cell["outputs"] = clean(match["outputs"])
        cell["execution_count"] = match["execution_count"]

    temporary = notebook.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(local, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temporary.replace(notebook)
    print(f"\noutputs saved to {notebook.name}")
    if changed:
        print(f"{changed} cells edited since the run started, left as they were")


def pull(notebook):
    status = follow(notebook)
    current = f"{RUNS}/{notebook.stem}/current"
    if status != "finished":
        log = ssh(
            f"tail -n 25 {current}/traceback 2>/dev/null || tail -n 25 {current}/runner.log"
        )
        sys.exit(f"\nrun {status}, local notebook not changed\n{log.decode()}")
    save_outputs(notebook)

    number = notebook.name.split("-")[0]
    print("copying checkpoints")
    (REPO / "checkpoints").mkdir(exist_ok=True)
    # only checkpoints written by this run
    names = ssh(
        f"cd {REMOTE}/checkpoints && find . -name '{number}-*.pth' -newer {current}/input.ipynb"
    ).decode()
    for name in names.split():
        rsync(f"{HOST}:{REMOTE}/checkpoints/{name}", "checkpoints/")
        print(" ", name)


def stop(notebook):
    current = f"{RUNS}/{notebook.stem}/current"
    ssh(
        f'[ "$(cat {current}/status)" = running ] || exit 0; '
        f"kill -INT $(cat {current}/pid); sleep 8; "
        f"pkill -KILL -s $(cat {current}/pid); echo stopped > {current}/status; true"
    )
    print("stopped")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("run", "pull", "stop"):
        sys.exit(__doc__)
    path = find(sys.argv[2])
    try:
        if sys.argv[1] == "run":
            start(path)
        if sys.argv[1] == "stop":
            stop(path)
        else:
            pull(path)
    except KeyboardInterrupt:
        print(f"\nstill running on the GPU: python3 gpu.py pull {sys.argv[2]}")
