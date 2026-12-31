"""Command line entry point for 3dmine-mcp.

The server runs from its own folder under %LOCALAPPDATA%\\3dmine-mcp, so logs,
checkpoints and settings survive when the package cache is cleaned.
"""

import hashlib
import os
import shutil
import sys
import tempfile
from importlib.metadata import distribution

NAME = "3dmine-mcp"
CLIENT_KEY = "3dmine"
PACKAGE = os.path.dirname(os.path.abspath(__file__))


def data_home():
    configured = os.environ.get("DMINE_HOME")
    return configured or os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), NAME)


def installed_root():
    """Unpack this release once. Clients that start at the same moment share the result."""
    package = distribution(NAME)
    files = sorted(line for line in (package.read_text("RECORD") or "").splitlines() if "/app/" in line)
    digest = hashlib.sha256("\n".join(files).encode()).hexdigest()[:8]
    target = os.path.join(data_home(), f"{package.version}-{digest}")
    if not os.path.isdir(target):
        os.makedirs(data_home(), exist_ok=True)
        staging = tempfile.mkdtemp(prefix=".installing-", dir=data_home())
        shutil.copytree(os.path.join(PACKAGE, "app"), staging, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__"))
        try:
            os.rename(staging, target)
        except OSError:
            shutil.rmtree(staging, ignore_errors=True)
            if not os.path.isdir(target):
                raise
    return target


def prepare():
    root = installed_root()
    sys.path[:0] = [os.path.join(root, "src")]
    from pathlib import Path

    from dmine_agent.catalog_fts import build_command_catalog

    catalog = Path(root, ".wave1", "catalog.sqlite")
    if not catalog.is_file():
        build_command_catalog(Path(root, "data", "reachability-ledger.json"), catalog)
    if not any(arg == "--assets" or arg.startswith("--assets=") for arg in sys.argv):
        folder = os.environ.get("DMINE_ASSETS") or documents()
        if os.path.isdir(folder):
            sys.argv[1:1] = ["--assets", folder]
    return root


def documents():
    """The real Documents folder: OneDrive and company policies often move it."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
            return os.path.expandvars(winreg.QueryValueEx(key, "Personal")[0])
    except OSError:
        return os.path.join(os.path.expanduser("~"), "Documents")


def _folder(path):
    """A folder typed by hand: check it and write it in full."""
    path = os.path.abspath(path)
    if not os.path.isdir(path):
        sys.exit(f"Folder not found: {path} / 找不到这个文件夹")
    return path.replace("\\", "/") if path.endswith("\\") else path


def _welcome(version, *options):
    """Started by hand in a terminal: confirm the install and show how to connect an AI app."""
    import json

    command = [sys.argv[0] + ("" if sys.argv[0].lower().endswith(".exe") else ".exe")]
    if not os.path.isfile(command[0]):
        command = [sys.executable, "-m", __package__]
    command += options
    server = {"command": command[0]} | ({"args": command[1:]} if command[1:] else {})
    line = " ".join(part if part.startswith("-") else f'"{part}"' for part in command)
    sys.stdout.reconfigure(errors="replace")
    print(f"{NAME} {version} is installed and working. / 安装成功。")
    print("\nConnect your AI app: run the line for it, or paste the JSON into its MCP settings.")
    print("连接 AI 软件：运行对应的一行，或者把 JSON 粘贴到它的 MCP 设置里。\n")
    print(f"Claude Code:  claude mcp add --scope user {CLIENT_KEY} -- {line}")
    print(f"Codex:        codex mcp add {CLIENT_KEY} -- {line}\n")
    print(json.dumps({"mcpServers": {CLIENT_KEY: server}}, indent=2, ensure_ascii=False))
    print(f"\nhttps://github.com/Nolanlaw/{NAME}#install")


def main():
    args = sys.argv[1:]
    if args in (["--version"], ["-V"]):
        print(NAME, distribution(NAME).version)
        return
    by_hand = sys.stdin is not None and sys.stdin.isatty()
    if by_hand and (not args or len(args) == 2 and args[0] == "--assets"):
        options = [args[0], _folder(args[1])] if args else []
        prepare()
        _welcome(distribution(NAME).version, *options)
        return
    prepare()
    from dmine_agent.mcp_server import main as serve

    raise SystemExit(serve())


def cli():
    """The command-line client uses the same installed files as the server."""
    prepare()
    from dmine_agent.cli import main as run

    raise SystemExit(run())
