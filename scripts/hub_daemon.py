#!/usr/bin/env python3
"""Ebruli 3.0.0 multi-GPU async delta hub (SSH/SCP transport, zero open ports)."""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ortak import Hub
from safetensors.numpy import load_file, save_file

STORE = Path("/home/halilerdemyanik/ebruli-hub/store")
PEERS = [
    {
        "name": "l40s",
        "target": "halil@3.125.49.49",
        "port": "22",
        "remote_dir": "/opt/dlami/nvme/ebruli3/ebruli-300-768/ortak",
    },
    {
        "name": "a100",
        "target": "root@192.165.134.28",
        "port": "12315",
        "remote_dir": "/workspace/ebruli3/ebruli-300-768/ortak",
    },
]
SSH_OPTS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=10"]


def ssh_cmd(peer, cmd):
    return subprocess.run(
        ["ssh", *SSH_OPTS, "-p", peer["port"], peer["target"], cmd],
        capture_output=True, text=True, timeout=30,
    )


def scp_from(peer, remote_name, local_path):
    r = subprocess.run(
        ["scp", "-q", *SSH_OPTS, "-P", peer["port"], f"{peer['target']}:{peer['remote_dir']}/{remote_name}", str(local_path)],
        capture_output=True, text=True, timeout=180,
    )
    return r.returncode == 0


def scp_to(peer, local_path, remote_name):
    r = subprocess.run(
        ["scp", "-q", *SSH_OPTS, "-P", peer["port"], str(local_path), f"{peer['target']}:{peer['remote_dir']}/{remote_name}"],
        capture_output=True, text=True, timeout=180,
    )
    return r.returncode == 0


def main():
    hub = Hub(STORE)
    last_seen = {}
    print(f"[hub] started, store={STORE}, surum={hub.s['surum']}, toplam={hub.s['toplam']}", flush=True)
    while True:
        for peer in PEERS:
            name = peer["name"]
            try:
                chk = ssh_cmd(peer, f"cat {peer['remote_dir']}/cikan.json 2>/dev/null || true")
                if chk.returncode != 0 or not chk.stdout.strip():
                    continue
                msg = json.loads(chk.stdout.strip())
                if last_seen.get(name) == msg["id"]:
                    continue
                print(f"[hub] incoming from {name}: id={msg['id']} n={msg['n']} surum={msg['surum']} tam={msg['tam']}", flush=True)
                with tempfile.TemporaryDirectory() as td:
                    td = Path(td)
                    st_in = td / "cikan.safetensors"
                    if not scp_from(peer, "cikan.safetensors", st_in):
                        print(f"[hub] warn: failed scp cikan.safetensors from {name}", flush=True)
                        continue
                    data = load_file(str(st_in))
                    reply = hub.merge(msg, data)
                    st_out = td / "gelen.safetensors"
                    js_out = td / "gelen.json"
                    save_file(hub.w, str(st_out))
                    js_out.write_text(json.dumps(reply), encoding="utf-8")
                    if scp_to(peer, st_out, "gelen.tmp") and scp_to(peer, js_out, "gelen.json.tmp"):
                        ssh_cmd(peer, f"mv {peer['remote_dir']}/gelen.tmp {peer['remote_dir']}/gelen.safetensors && mv {peer['remote_dir']}/gelen.json.tmp {peer['remote_dir']}/gelen.json && rm -f {peer['remote_dir']}/cikan.json")
                        last_seen[name] = msg["id"]
                        print(f"[hub] merged {name} -> surum={reply['surum']} toplam={reply['toplam']} pay={reply['pay']} kart={reply['kart']} {reply.get('not','')}", flush=True)
                    else:
                        print(f"[hub] warn: failed pushing reply to {name}", flush=True)
            except Exception as e:
                print(f"[hub] error on {name}: {type(e).__name__}: {e}", flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
