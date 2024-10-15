#!/usr/bin/env python3
import sys, os
import debugpy
import json
from pathlib import Path
try:
    import jsonc
except ImportError:
    jsonc = None

def test_rank0():
    import torch.distributed
    return (not torch.distributed.is_initialized()) or (torch.distributed.get_rank() == 0)

def E(name):
    return bool(json.loads(os.environ.get(name, '0')))

def start_debugger_server():
    if E('DEBUGPY_ENABLED') and (not E('DEBUGPY_RANK0') or test_rank0()):
        debug_addr = os.environ.get('DEBUG_ADDR', 'localhost')
        debug_port = os.environ.get('DEBUGPY_PORT', None)
        wait_for_client = E('DEBUGPY_WAIT')
        if debug_port is None:
            debug_port = 5678
            while True:
                try:
                    debugpy.listen((debug_addr, debug_port))
                    break
                except Exception:
                    debug_port += 1
        else:
            debug_port = int(debug_port)
            debugpy.listen((debug_addr, debug_port))

        inject_vscode_debugger_config(debug_port)
        print(f"[debugpy] Listening for debugger on \"{debug_addr}:{debug_port}\" ...", file=sys.stderr, flush=True)
        if wait_for_client:
            print(f"[debugpy] Waiting for debug client...", file=sys.stderr, flush=True, end='')
            debugpy.wait_for_client()
            print(f'Connected.', file=sys.stderr, flush=True)




VSCODE_CONFIG_NAME = '🐍🔪🐛: 🎐🍃 Attach 🍃🎐'

def inject_vscode_debugger_config(port):
    vscode_config_path = Path(os.environ.get('DEBUGPY_VSCODE_CONFIG_PATH', ''))
    if vscode_config_path.exists() and vscode_config_path.is_file():
        vscode_config = jsonc.loads(vscode_config_path.read_text())
        for i in range(len(vscode_config['configurations'])):
            if vscode_config['configurations'][i].get('name') == VSCODE_CONFIG_NAME:
                current_config = vscode_config['configurations'].pop(i)
                break
        else:
            current_config = {}
        current_config.update({
            'name': VSCODE_CONFIG_NAME,
            'type': "debugpy",
            "request": 'attach',
            "connect": {
                "host": "localhost",
                "port": port
            },
            "justMyCode": False,
            "pathMappings": [
                {
                    "localRoot": '/',
                    "remoteRoot": "/"
                },
            ]
        })
        vscode_config['configurations'].append(current_config)
        vscode_config_path.write_text(jsonc.dumps(vscode_config, indent=4))
        print(f"[debugpy] Injected vscode debugger config to \"{vscode_config_path}\"", file=sys.stderr, flush=True)



            