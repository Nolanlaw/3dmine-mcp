"""Plan fencing, ordered parallel waves, and compensation of native effects."""

from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import json

from ..camel_ir import OUTPUT, thaw_value
from ..executors.ports import Dispatch, Route
from ..executors.py27_sandbox import Py27SandboxError
from ..observability import CircuitOpen, Trace, request_traceparent
from .cache import _cache_restore, _cache_snapshot, _json_tree


def _waves(nodes):
    """Partition the compiled order at native nodes and intra-wave dependencies."""
    wave = {}
    for node in nodes:
        if wave and (node.route != Route.L0 or not wave.keys().isdisjoint(node.depends_on)):
            yield tuple(wave.values())
            wave.clear()
        if node.route == Route.L0:
            wave[node.id] = node
        else:
            yield (node,)
    if wave:
        yield tuple(wave.values())


def _blocked(response):
    return response.get("blocked") is True or response.get("status") == "blocked"


def _invoke(executor, request):
    response = executor.execute(request)
    if not isinstance(response, Mapping):
        raise TypeError(f"executor for {request.node_id} must return a Mapping")
    if response.get("status") == "blocked" and response.get("blocked") is not True:
        return {**response, "blocked": True}
    return response if type(response) is dict else dict(response)


def _finish_wave(pool, jobs, trace):
    # Only the ordered consumer observes exceptions. Wait for in-flight work
    # before merging diagnostic spans, even if that consumer stopped early.
    pool.shutdown(wait=True, cancel_futures=True)
    for local, future in jobs.values():
        if not future.cancelled():
            trace.spans.extend(local.spans)


class PlanRunner:
    def _arguments(self, node, outputs, assets):
        args = {}
        for name, value in node.inputs.items():
            port = self.operations[node.op].inputs[name]
            ref = OUTPUT.fullmatch(value) if type(value) is str and (port.data or port.output_kind) else None
            if ref:
                upstream, field_name = ref.groups()
                if port.output_kind == "ui_state" and (outputs[upstream].get("live_ui_state") is False
                                                        or field_name not in outputs[upstream]):
                    raise ValueError("historical receipt has no live UI revision; observe the active session again")
                result = outputs[upstream][field_name]
                args[name] = result[name] if port.output_kind else result
            elif port.data:
                args[name] = assets[value]
                if port.kind == "mesh":
                    args[name] = json.loads(args[name])
                    _json_tree(args[name])
            else:
                args[name] = thaw_value(value)
        return args

    def _dispatch(self, request):
        executor = self._executors[request.route]
        # An absent interpreter is a local configuration error. It must not
        # trip the breaker that also protects delegated document calls.
        unavailable = (request.route == Route.L2 and getattr(executor, "available", True) is False
                       and request.inputs.get("procedure", {}).get("operation") != "document")
        if request.route == Route.L0 or request.operation == "bridge.observe_outcome@1" or unavailable:
            return _invoke(executor, request)
        try:
            return self._circuits[request.route].call(
                lambda: _invoke(executor, request),
                invalidate=getattr(executor, "invalidate_connection", None),
                is_failure=lambda response: response.get("code") == "OUTCOME_UNKNOWN",
                transport_errors=(OSError, Py27SandboxError),
            )
        except CircuitOpen:
            return {"blocked": True, "code": "CIRCUIT_OPEN"}

    def _compensate(self, changes, pending, *, uncertain=False, residuals=()):
        saga = {"state": "ROLLED_BACK", "cache_entries_discarded": len(pending), "compensations": []}
        if not changes and not uncertain and not residuals:
            return saga
        residuals = list(residuals)
        events = saga["compensations"]
        retired = set()
        for node, session in reversed(changes):
            if session in retired:
                state = "SESSION_ALREADY_RETIRED"
            else:
                try:
                    state = self._executors[node.route].compensate_session(session)
                    retired.add(session)
                except Exception as exc:
                    state = "FAILED"
                    residuals.append({"node": node.id, "operation": node.op, "session_id": session, "state": state})
                    events.append({"node": node.id, "state": state, "error_type": type(exc).__name__})
                    continue
            events.append({"node": node.id, "state": state})
        if uncertain or any(e["state"] == "FAILED" for e in events):
            saga["state"] = outcome = "RECONCILE_REQUIRED"
        elif residuals:
            saga["state"] = outcome = "PARTIAL_COMMIT"
        else:
            outcome = "SESSION_RETIRED"
        return saga | {"compensation_outcome": outcome, "residual_side_effects": residuals}

    @staticmethod
    def _persistent_effects(node, response):
        if node.route == Route.L0:
            return
        products = list(response.get("receipt", {}).get("artifacts", []))
        if "artifact" in response:
            products.append(response["artifact"])
        if node.op == "py27.exec@1" and node.inputs["procedure"]["operation"] == "document" and "result" in response:
            products.append(response["result"])
        for product in products:
            yield {"node": node.id, "operation": node.op, "state": "COMMITTED",
                   **{key: product[key] for key in ("path", "sha256", "filename") if key in product}}
        if response.get("evidence"):
            yield {"node": node.id, "operation": node.op, "state": "UNVERIFIED", "path": response["evidence"]}

    def run(self, plan, *, traceparent=None) -> dict:
        trace = Trace(request_traceparent.get() if traceparent is None else traceparent)
        try:
            with trace.span("mcp.request"):
                return self._run(plan, trace)
        finally:
            self.traces.record(trace)

    def _run(self, plan, trace):
        with trace.span("camel.compile"):
            # Keep the verified token stable even if the caller edits a queued plan.
            if type(plan) is dict:
                plan = plan.copy()
            compiled = self.compile(plan)
        receipt = compiled.receipt()
        if compiled.elicitation:
            return receipt

        with ExitStack() as lifetime:
            with trace.span("ledger.fence", generation=compiled.expected_generation):
                if any(node.route != Route.L0 for node in compiled.nodes):
                    lifetime.enter_context(self._native_lock)
                    # A queued capability may have expired behind a native subprocess.
                    self._authority.verify(plan["capability_token"], self.name, self.generation)
                assets = self._snapshot_assets(compiled, lifetime)
            return self._execute_nodes(compiled, receipt, assets, trace)

    def _execute_node(self, compiled, node, outputs, assets, trace, entry=None):
        with trace.span("tier.dispatch", node=node.id, route=node.route.value, cache_hit=entry is not None) as span:
            if entry is not None:
                return _cache_restore(entry)
            args = self._arguments(node, outputs, assets)
            if self.operations[node.op].requires_crs:
                from ..headless.crs_guard import check_point

                mesh = args["mesh_ref"] if "mesh_ref" in args else args["solid_ref"]
                for point in mesh["vertices"]:
                    check_point(point, compiled.spatial_reference)
            response = self._dispatch(Dispatch(compiled.operation_id, compiled.expected_generation, node.id,
                                               node.route, node.op, args, thaw_value(node.checks)))
            if _blocked(response):
                span["status"] = {"code": 2}
            return response

    def _dispatch_nodes(self, compiled, outputs, assets, pending, trace):
        for wave in _waves(compiled.nodes):
            with self._cache_lock:
                hits = {n.cache_key: self._cache[n.cache_key] for n in wave
                        if n.cacheable and n.cache_key not in pending and n.cache_key in self._cache}
            # Identical nodes share their first result, just as in serial execution.
            to_run, scheduled = [], set()
            for node in wave:
                key = node.cache_key
                if node.cacheable:
                    if key in pending or key in hits or key in scheduled:
                        continue
                    scheduled.add(key)
                to_run.append(node)

            with ExitStack() as workers:
                jobs = {}
                if len(to_run) >= 2:
                    pool = ThreadPoolExecutor(max_workers=min(4, len(to_run)))
                    workers.callback(_finish_wave, pool, jobs, trace)
                    inputs = outputs.copy()
                    for node in to_run:
                        # Trace owns a mutable span stack. Only merge a worker's finished spans.
                        local = Trace(trace.traceparent)
                        jobs[node.id] = local, pool.submit(self._execute_node, compiled, node, inputs, assets, local)
                for node in wave:
                    key = node.cache_key
                    entry = pending.get(key, hits.get(key)) if node.cacheable else None
                    if node.cacheable:
                        with self._cache_lock:
                            if entry is None:
                                self._cache_misses += 1
                            else:
                                self._cache_hits += 1
                                if self._cache.get(key) is entry:
                                    self._cache.move_to_end(key)
                    if node.id in jobs:
                        local, future = jobs.pop(node.id)
                        try:
                            response = future.result()
                        finally:
                            trace.spans.extend(local.spans)
                    else:
                        response = self._execute_node(compiled, node, outputs, assets, trace, entry)
                    yield node, response, entry is not None

    def _execute_nodes(self, compiled, receipt, assets, trace):
        outputs, pending, changes, residuals = {}, {}, [], []
        accessed = OrderedDict()
        cache_hits = []
        try:
            with closing(self._dispatch_nodes(compiled, outputs, assets, pending, trace)) as results:
                for node, response, cached in results:
                    spec = self.operations[node.op]
                    if cached:
                        cache_hits.append(node.id)
                    else:
                        residuals.extend(self._persistent_effects(node, response))
                        if (spec.changes_session and not _blocked(response) and not response.get("replayed")
                                and "ui_state" in response):
                            changes.append((node, response["ui_state"]["session_id"]))
                    with trace.span("l0.verify", node=node.id) as span:
                        if _blocked(response):
                            span["status"] = {"code": 2}
                        elif spec.outputs.keys() - spec.optional_outputs - response.keys():
                            raise ValueError(f"executor omitted a declared output of {node.id}")
                    outputs[node.id] = response
                    if _blocked(response):
                        _json_tree(response)
                        results.close()
                        with trace.span("twin.commit", committed=False):
                            uncertain = (response.get("state") in {"DISPATCHING", "OUTCOME_UNKNOWN"} or
                                         response.get("code") in {"OUTCOME_UNKNOWN", "RECONCILE_REQUIRED"})
                            if uncertain:
                                residuals.append({"node": node.id, "operation": node.op, "state": "OUTCOME_UNKNOWN",
                                                  "dispatch_id": response.get("operation_id",
                                                                              compiled.operation_id + "/" + node.id)})
                            saga = self._compensate(changes, pending, uncertain=uncertain, residuals=residuals)
                        return receipt | {"status": "blocked", "outputs": outputs, "blocked_node": node.id,
                                          "cache_hits": cache_hits, "saga": saga}
                    if node.cacheable:
                        accessed[node.cache_key] = None
                        accessed.move_to_end(node.cache_key)
                        if not cached:
                            pending[node.cache_key] = _cache_snapshot(response, budget=self._cache_max_bytes)
                    else:
                        _json_tree(response)
            # Executors can share mutable outputs. Check again after their last
            # consumer has exited, before publishing even the first staged entry.
            if pending:
                _json_tree(outputs)
        except Exception as exc:
            with trace.span("twin.commit", committed=False):
                exc.saga = self._compensate(changes, pending, residuals=residuals)
            raise

        with trace.span("twin.commit", committed=True):
            self._commit_cache(pending, accessed)
        return receipt | {"status": "completed", "outputs": outputs, "cache_hits": cache_hits}
