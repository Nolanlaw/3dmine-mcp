"""Independent checks for native session, sign-off, and artifact evidence."""

from ...baseline import is_link, sha256
from ...command_registry import ENGINEERING_SIGNOFF, RESTRICTED, SIGNOFF_DRAFT_STATUS
from ...interchange import decode_json


def artifact(project, record, folder, kind):
    path = project / record["path"]
    if (not path.resolve().is_relative_to(folder) or is_link(path) or
            [path.stat().st_size, sha256(path)] != [record["bytes"], record["sha256"]] or not record["bytes"]):
        raise ValueError(f"{kind} artifact differs from its native receipt")
    return path


def _check_products(case, receipt, paths, kind, step_key):
    if [path.name for path in paths] != case["products"] or len({path.parent for path in paths}) != 1:
        raise ValueError(f"{kind} products do not match the benchmark case")
    raw = paths[0].parent
    if decode_json((raw / "result.json").read_bytes()) != receipt:
        raise ValueError(f"{'native operation' if kind == 'modeling' else kind} receipt differs from the acceptance report")
    opens = []
    for path in raw.glob("*-steps.json"):
        stages = decode_json(path.read_bytes())
        opens.extend(row for row in stages if "pid" in row and step_key in row)
    if sorted(row["pid"] for row in opens) != sorted(receipt["native_pids"]) or any(
            not row["desktop"].startswith("WinSta0\\Dmine-") for row in opens):
        label = "native workflow" if kind == "modeling" else kind
        raise ValueError(f"{label} phases do not match their owned process identities")


def _field(value, field):
    for part in field.split("."):
        value = value[part]
    return value


def check_model(case, data, baseline, wave5, verify):
    topic = case["topic"]
    fixture, receipt = data["fixture"], data["receipt"]
    pids = receipt["native_pids"]
    if (receipt["schema"] != "dmine-modeling/v1" or receipt["inputs"]["operation"] != f"workflow.{topic}@1" or
            len(pids) != case["sessions"] or len(set(pids)) != len(pids) or
            any(type(pid) is not int or pid <= 0 for pid in pids)):
        raise ValueError("Wave 5 workflow lacks independent native sessions")
    verify(fixture["source"], wave5 / "staged")
    verify(fixture["working"], wave5 / "staged")
    frozen = baseline[fixture["source_relative"]]
    if (frozen[1:] != [fixture["source"]["bytes"], fixture["source"]["sha256"]] or
            fixture["working"]["sha256"] != receipt["inputs"]["source_sha256"]):
        raise ValueError("modeling evidence is not bound to its frozen and working inputs")
    products = [verify(item, wave5 / "modeling") for item in receipt["artifacts"]]
    _check_products(case, receipt, products, "modeling", "opened")
    for field, expected in case["equals"].items():
        if _field(receipt["l0"], field) != expected:
            raise ValueError(f"{topic} benchmark field {field} differs")
    for field, limit in case["maximum"].items():
        if not 0 <= _field(receipt["l0"], field) <= limit:
            raise ValueError(f"{topic} benchmark field {field} exceeds tolerance")


def _check_signoff(case, receipt):
    if (receipt["engineering_signoff"] != ENGINEERING_SIGNOFF or
            receipt["signoff_status"] != SIGNOFF_DRAFT_STATUS):
        raise ValueError("blasting receipt is missing the enforced sign-off stamp")
    if {row["command"] for row in receipt["denials"]} != set(case["denial_commands"]) or any(
            row["code"] not in (RESTRICTED, "CAPABILITY_REQUIRED") for row in receipt["denials"]):
        raise ValueError("blasting default interception evidence differs")
    drafts = {row["command"]: row for row in receipt["drafts"]}
    if (set(drafts) != set(case["drafts"]) or any(
            row["status"] not in ("OK", "MODAL_INTERCEPTED") or
            row["engineering_signoff"] != ENGINEERING_SIGNOFF or
            not ("modal" in row or "observation" in row) for row in receipt["drafts"])):
        raise ValueError("blasting draft dispatches lack stamped dialog evidence")


def check_blasting(case, data, baseline, wave5, verify):
    variant = case["variant"]
    fixture, receipt = data["fixture"], data["receipt"]
    pids = receipt["native_pids"]
    if (receipt["schema"] != "dmine-blasting-cad/v1" or receipt["inputs"]["variant"] != variant or
            len(pids) != case["sessions"] or len(set(pids)) != len(pids) or
            any(type(pid) is not int or pid <= 0 for pid in pids)):
        raise ValueError("Wave 5B draft lacks independent native sessions")
    for port, record in fixture.items():
        source = verify(record["source"], wave5 / "staged" / "blasting")
        working = verify(record["working"], wave5 / "staged" / "blasting")
        frozen = baseline[record["source_relative"]]
        if (frozen[1:] != [record["source"]["bytes"], record["source"]["sha256"]] or
                record["working"]["sha256"] != receipt["inputs"]["sources"][port]["sha256"] or
                source.name != "source-" + working.name):
            raise ValueError("blasting evidence is not bound to its frozen and working inputs")
    _check_signoff(case, receipt)
    products = [verify(item, wave5 / "blasting") for item in receipt["artifacts"]]
    _check_products(case, receipt, products, "blasting", "desktop")
    for field, expected in case["equals"].items():
        root = receipt["l0"] if field.split(".")[0] in receipt["l0"] else receipt
        if _field(root, field) != expected:
            raise ValueError(f"{variant} benchmark field {field} differs")
    for field, minimum in case["minimum"].items():
        if not _field(receipt["l0"], field) >= minimum:
            raise ValueError(f"{variant} benchmark field {field} fell below the threshold")
