"""The user's own folder: any file name Windows allows, and files that change while the server runs."""

import os
import stat
from types import SimpleNamespace

import pytest

from dmine_agent._infra.files import is_reparse
from dmine_agent._mcp.service import ToolService
from dmine_agent.sdk import Workspace

WINDOWS_ONLY = pytest.mark.skipif(os.name != "nt", reason="needs Windows")
BLOCKS = "X,Y,Z,Au\n10,20,30,1.5\n20,20,30,2.5\n"


def refs(workspace):
    workspace.refresh()
    return {asset["ref"].rpartition("/")[2] for asset in workspace.assets()}


@pytest.mark.parametrize("name", ["新建 文本文档.txt", "块体 (1).csv", "A-3 & B, final.txt", "[草稿] 品位.csv"])
def test_ordinary_windows_file_names_are_usable(tmp_path, name):
    (tmp_path / name).write_text(BLOCKS, encoding="utf-8")
    with Workspace.demo(tmp_path) as workspace:
        assert refs(workspace) == {name}
        service = ToolService(workspace)
        listed = service.call("dmine_workspace_assets", {})["data"]
        assert listed["folder"] == str(workspace.root) and [a["ref"] for a in listed["assets"]] == [f"work://copy/{name}"]
        result = service.call("dmine_block_text_stats", {"ref": listed["assets"][0]["ref"]})
        assert result["status"] == "ok" and result["data"]["rows"] == 2


@pytest.mark.parametrize("name", ["..", "../x.csv", "a/b.csv", "a\\b.csv", "C:x.csv", "x.csv ", "x.csv."])
def test_names_that_leave_the_folder_are_refused(tmp_path, name):
    with Workspace.demo(tmp_path) as workspace, pytest.raises(ValueError, match="simple filename"):
        workspace.register(name, "block_text")


def test_new_changed_and_deleted_files_are_noticed(tmp_path):
    with Workspace.demo(tmp_path) as workspace:
        assert refs(workspace) == set()
        path = tmp_path / "blocks.csv"
        path.write_text(BLOCKS, encoding="utf-8")
        assert refs(workspace) == {"blocks.csv"}
        generation = workspace.generation
        assert refs(workspace) == {"blocks.csv"} and workspace.generation == generation

        path.write_text(BLOCKS + "30,20,30,0.5\n", encoding="utf-8")
        with pytest.raises(PermissionError, match="changed"):
            workspace.path_for("work://copy/blocks.csv", "block_text")
        assert refs(workspace) == {"blocks.csv"}
        assert workspace.path_for("work://copy/blocks.csv", "block_text").is_file()

        path.unlink()
        assert refs(workspace) == set()
        assert workspace.generation > generation


@WINDOWS_ONLY
def test_onedrive_files_are_files_and_links_are_links():
    cloud = SimpleNamespace(st_mode=stat.S_IFREG, st_reparse_tag=0x9000601A,
                            st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
    junction = SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=stat.IO_REPARSE_TAG_MOUNT_POINT,
                               st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
    assert not is_reparse(cloud)
    assert is_reparse(junction)


@WINDOWS_ONLY
def test_a_missing_access_driver_is_explained(tmp_path, monkeypatch):
    from dmine_agent.headless._drillhole import odbc

    failed = SimpleNamespace(returncode=1, stdout=b"", stderr="ERROR [IM002] [Microsoft][ODBC 驱动程序管理器]".encode())
    monkeypatch.setattr(odbc.subprocess, "run", lambda *args, **kwargs: failed)
    monkeypatch.setattr(odbc, "_SCRATCH", tmp_path / "scratch")
    monkeypatch.setitem(odbc.read_mdb.__kwdefaults__, "scratch", tmp_path / "scratch")
    (tmp_path / "钻孔 数据库.mdb").write_bytes(b"\0")
    with Workspace.demo(tmp_path) as workspace:
        result = ToolService(workspace).call("dmine_mdb_audit", {"ref": "work://copy/钻孔 数据库.mdb"})
    assert result["status"] == "error"
    assert "accessdatabaseengine_X64.exe" in result["data"]["message"] and odbc.DRIVER_PAGE in result["data"]["message"]
