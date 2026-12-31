"""Finite two-operation abstraction mirrored by docs/formal/dmine_full_protocol.tla."""

from collections import defaultdict, deque
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class State:
    generation: int = 0
    phase: tuple[str, str] = ("NEW", "NEW")
    expected: tuple[int, int] = (-1, -1)
    receipt: tuple[int, int] = (0, 0)
    slot: tuple[str, str] = ("CLEAN", "CLEAN")


def update(state, index, **changes):
    return replace(state, **{
        field: tuple(value if i == index else old for i, old in enumerate(getattr(state, field)))
        for field, value in changes.items()
    })


def successors(s):
    active = {"DISPATCHING", "OUTCOME_UNKNOWN"}
    for i, phase in enumerate(s.phase):
        slot = s.slot[i]
        if phase == "NEW":
            yield "Prepare", update(s, i, phase="PREPARED", expected=s.generation)
        if phase == "PREPARED":
            if s.expected[i] != s.generation:
                yield "RejectStale", update(s, i, phase="ABORTED")
            elif not active.intersection(s.phase) and slot == "CLEAN":
                yield "Dispatch", update(s, i, phase="DISPATCHING")
        if phase == "DISPATCHING":
            if s.receipt[i] == 0 and s.expected[i] == s.generation:
                next_state = update(s, i, receipt=s.generation + 1)
                yield "Apply", replace(next_state, generation=s.generation + 1)
            if s.receipt[i]:
                yield "Ack", update(s, i, phase="COMMITTED")
            yield "Timeout", update(s, i, phase="OUTCOME_UNKNOWN", slot="DIRTY")
        if slot == "DIRTY":
            yield "Exit", update(s, i, slot="EXITED")
        if phase == "OUTCOME_UNKNOWN" and slot == "EXITED":
            target = "COMMITTED" if s.receipt[i] else "ABORTED"
            yield "Reconcile", update(s, i, phase=target)
        if slot == "EXITED" and phase in {"COMMITTED", "ABORTED"}:
            yield "Reclaim", update(s, i, slot="CLEAN")


def terminal(s):
    return all(p in {"COMMITTED", "ABORTED"} for p in s.phase) and all(
        slot == "CLEAN" for slot in s.slot
    )


def verify():
    def require(condition, message):
        if not condition:
            raise RuntimeError(message)

    initial = State()
    states = {initial}
    pending = deque([initial])
    predecessors = defaultdict(set)
    finals = set()
    edges = 0
    outdegree = {}
    while pending:
        s = pending.popleft()
        require(sum(p in {"DISPATCHING", "OUTCOME_UNKNOWN"} for p in s.phase) <= 1, "multiple active writers")
        require(sorted(r for r in s.receipt if r) == list(range(1, s.generation + 1)), "non-contiguous receipts")
        for phase, expected, receipt, slot in zip(s.phase, s.expected, s.receipt, s.slot):
            require(not receipt or receipt == expected + 1, "receipt generation mismatch")
            require(phase != "COMMITTED" or receipt, "committed without a receipt")
            require(phase != "ABORTED" or not receipt, "aborted with a receipt")
            require(slot != "DIRTY" or phase == "OUTCOME_UNKNOWN", "dirty session has a known outcome")
            require(phase != "OUTCOME_UNKNOWN" or slot in {"DIRTY", "EXITED"}, "unknown outcome in clean session")
        transitions = list(successors(s))
        outdegree[s] = len({target for _, target in transitions})
        if terminal(s):
            finals.add(s)
            require(not transitions, "terminal state has successors")
        else:
            require(transitions, f"nonterminal deadlock: {s}")
        for action, target in transitions:
            edges += 1
            require(target.generation - s.generation == (action == "Apply"), "invalid generation change")
            require(all(a == 0 or a == b for a, b in zip(s.receipt, target.receipt)), "receipt rewritten")
            require(all(a != "DIRTY" or b != "CLEAN" for a, b in zip(s.slot, target.slot)), "reclaimed live session")
            predecessors[target].add(s)
            if target not in states:
                states.add(target)
                pending.append(target)
    # Remove terminal sinks backwards. If anything remains, a non-stuttering
    # execution can avoid settling some operation indefinitely.
    settled = set(finals)
    pending = deque(finals)
    while pending:
        for source in predecessors[pending.popleft()]:
            outdegree[source] -= 1
            if outdegree[source] == 0:
                settled.add(source)
                pending.append(source)
    require(settled == states, "nonterminal cycle prevents eventual recovery")
    return {"states": len(states), "transitions": edges, "terminal_states": len(finals),
            "invariant_violations": 0, "eventual_settlement_under_weak_fairness": True}


if __name__ == "__main__":
    import json
    print(json.dumps(verify(), sort_keys=True))
