"""CLI and stateful JSON-lines REPL for 3DMine workspaces."""

import argparse
import json
import os
from pathlib import Path
import sys


def _write(value, compact):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False,
                      **({"separators": (",", ":")} if compact else {"indent": 2}))
    # Pipes on Windows may default to a locale encoding.
    if compact and hasattr(sys.stdout, "buffer"):
        sys.stdout.buffer.write((text + "\n").encode("utf-8"))
        sys.stdout.buffer.flush()
    else:
        print(text, flush=True)


def _repl(service):
    from .surfaces import error_envelope

    if sys.stdin.isatty():
        print('Enter {"tool":"dmine_status","arguments":{}} or exit.', file=sys.stderr)
    source = sys.stdin if sys.stdin.isatty() else getattr(sys.stdin, "buffer", sys.stdin)
    for line in source:
        try:
            if isinstance(line, bytes):
                line = line.decode("utf-8")
            if line.strip() in {"exit", "quit"}:
                break
            request = json.loads(line)
            result = service.call(request["tool"], request.get("arguments", {}))
        except Exception as exc:
            result = error_envelope(exc)
        _write(result, True)
    return 0


def main(argv=None):
    from .surfaces import PROFILES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--profile", choices=PROFILES, default="hybrid")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--native", action="store_true", default=os.environ.get("DMINE_NATIVE_RUNTIME") == "1",
                        help="enable the private Windows runtime and native plan operations")
    parser.add_argument("--auth-token", help="HTTP Bearer token for serve (default DMINE_HTTP_TOKEN)")
    commands = parser.add_subparsers(dest="command", required=True)
    discover = commands.add_parser("discover")
    discover.add_argument("query")
    discover.add_argument("--limit", type=int, default=5)
    call = commands.add_parser("call")
    call.add_argument("name")
    call.add_argument("--args", type=json.loads, default={})
    commands.add_parser("tools")
    commands.add_parser("repl")
    serve = commands.add_parser("serve", help="serve loopback HTTP for a single trusted user",
                                description="All clients share one workspace. Use DMINE_HTTP_TOKEN for Bearer auth.")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--auth-token", default=argparse.SUPPRESS, help="require this HTTP Bearer token")
    args = parser.parse_args(argv)
    if args.command == "serve":
        from .mcp_server import serve_http

        if not 1 <= args.port <= 65535:
            parser.error("--port must be in 1–65535")
        return serve_http(args)

    from .sdk import DEFAULT_CATALOG, DEFAULT_DIRECTORY, Workspace
    from .surfaces import ToolService

    factory = Workspace.native if args.native else Workspace.demo
    with factory(args.assets or DEFAULT_DIRECTORY, catalog=args.catalog or DEFAULT_CATALOG) as workspace:
        service = ToolService(workspace, args.profile)
        if args.command == "repl":
            return _repl(service)
        if args.command == "tools":
            _write({"tools": service.describe()}, args.json)
            return 0
        result = (service.call("dmine_discover", {"query": args.query, "limit": args.limit}) if args.command == "discover"
                  else service.call(args.name, args.args))
        _write(result, args.json)
        return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())
