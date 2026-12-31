"""Loopback-only HTTP. Default clients share one trusted user's workspace."""

from collections.abc import Mapping
from contextlib import ExitStack, asynccontextmanager
from hmac import compare_digest

import anyio
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route

from ..observability import request_traceparent


def _headers(scope, key):
    return [value for name, value in scope["headers"] if name.lower() == key]


def _local(scope, authorities):
    peer = scope.get("client")
    if peer and peer[0] not in ("127.0.0.1", "::1", "localhost"):
        return False
    hosts = [value.lower() for value in _headers(scope, b"host")]
    return (len(hosts) == 1 and hosts[0] in authorities
            and _headers(scope, b"origin") in ([], [b"http://" + hosts[0]]))


def _credentials(token, factory):
    if token is None:
        return ()
    if isinstance(token, Mapping):
        if not token or factory is None:
            raise ValueError("tenant tokens require a nonempty mapping and a service factory")
        pairs = token.items()
    else:
        pairs = [(token, "local")]
    credentials = []
    for secret, principal in pairs:
        if (not isinstance(secret, str) or not secret or not secret.isascii() or not secret.isprintable()
                or " " in secret or not isinstance(principal, str) or not principal):
            raise ValueError("invalid HTTP token or principal")
        credentials.append((b"Bearer " + secret.encode("ascii"), principal))
    return credentials


def _principal(scope, credentials, factory):
    if not credentials:
        if factory is None:
            return "local"
        # Only trust the authenticated ASGI user set by an outer middleware.
        user = scope.get("user")
        return user.identity if getattr(user, "is_authenticated", False) else None
    supplied = _headers(scope, b"authorization")
    if len(supplied) != 1:
        return None
    principal = None
    for expected, name in credentials:
        if compare_digest(supplied[0], expected):
            principal = name
    return principal


async def _bounded_receive(scope, receive, limit):
    lengths = _headers(scope, b"content-length")
    if lengths:
        if len(lengths) != 1 or not lengths[0].isdigit():
            return 400
        if len(lengths[0]) > 20 or int(lengths[0]) > limit:
            return 413
    body = bytearray()
    while True:
        message = await receive()
        if message["type"] == "http.disconnect":
            return None
        chunk = message.get("body", b"")
        if len(body) + len(chunk) > limit:
            return 413
        body.extend(chunk)
        if not message.get("more_body", False):
            break

    async def replay():
        nonlocal body
        if body is None:
            return await receive()
        payload = bytes(body)
        body = None
        return {"type": "http.request", "body": payload, "more_body": False}

    return replay


def _manager(server):
    return StreamableHTTPSessionManager(
        app=server, json_response=True, stateless=True,
        security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )


class _Tenants:
    """The app owns each factory-created service until lifespan shutdown."""

    def __init__(self, factory, make_server):
        self.factory = factory
        self.make_server = make_server
        self.lock = anyio.Lock()
        self.servers = {}
        self.workspaces = []
        self.lifetime = ExitStack()

    async def server(self, principal):
        async with self.lock:
            if principal not in self.servers:
                service = await anyio.to_thread.run_sync(self.factory, principal)
                workspace = service.workspace
                if any(workspace is existing for existing in self.workspaces):
                    raise PermissionError("tenant workspace already assigned")
                self.workspaces.append(workspace)
                if hasattr(workspace, "close"):
                    self.lifetime.callback(workspace.close)
                self.servers[principal] = self.make_server(service)
            return self.servers[principal]


def build_app(server, port, credentials, factory, limit, make_server):
    credentials = _credentials(credentials, factory)
    manager = _manager(server)
    tenants = _Tenants(factory, make_server)
    authorities = {f"127.0.0.1:{port}".encode(), f"localhost:{port}".encode()}
    if port == 80:
        authorities |= {b"127.0.0.1", b"localhost"}

    @asynccontextmanager
    async def lifespan(_app):
        with tenants.lifetime:
            async with manager.run():
                yield

    class Endpoint:
        async def __call__(self, scope, receive, send):
            if factory is None:
                return await manager.handle_request(scope, receive, send)
            try:
                selected = await tenants.server(scope["dmine.principal"])
            except PermissionError:
                return await PlainTextResponse("Forbidden", 403)(scope, receive, send)
            # Each stateless request gets its own transport task group. Even
            # the MCP server's tool cache is private to the selected tenant.
            isolated = _manager(selected)
            async with isolated.run():
                await isolated.handle_request(scope, receive, send)

    app = Starlette(routes=[Route("/mcp", Endpoint())], lifespan=lifespan)

    async def guarded(scope, receive, send):
        if scope["type"] != "http":
            return await app(scope, receive, send)
        if not _local(scope, authorities):
            return await PlainTextResponse("Forbidden Host or Origin", 403)(scope, receive, send)
        principal = _principal(scope, credentials, factory)
        if not principal:
            denial = PlainTextResponse("Unauthorized", 401, headers={"WWW-Authenticate": "Bearer"})
            return await denial(scope, receive, send)
        limited = await _bounded_receive(scope, receive, limit)
        if limited is None:
            return
        if isinstance(limited, int):
            message = "Content Too Large" if limited == 413 else "Invalid Content-Length"
            return await PlainTextResponse(message, limited)(scope, receive, send)
        parents = _headers(scope, b"traceparent")
        header = parents[0].decode("ascii", errors="replace") if len(parents) == 1 else None
        context = request_traceparent.set(header)
        try:
            await app(scope | {"dmine.principal": principal}, limited, send)
        finally:
            request_traceparent.reset(context)

    return guarded
