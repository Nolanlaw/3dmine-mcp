"""Read Access tables via the Windows ACE driver on an isolated copy."""

from base64 import b64encode
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from ...baseline import PROJECT

DRIVER_PAGE = "https://www.microsoft.com/download/details.aspx?id=54920"
_SCRATCH = Path(os.environ.get("DMINE_ODBC_SCRATCH", PROJECT / ".wave5/odbc"))

BRIDGE = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
function Read-Tables {
    $builder = [System.Data.Odbc.OdbcConnectionStringBuilder]::new()
    $builder.Driver = 'Microsoft Access Driver (*.mdb, *.accdb)'
    $builder['DBQ'] = $env:DMINE_READONLY_MDB
    $builder['ReadOnly'] = '1'
    $connection = [System.Data.Odbc.OdbcConnection]::new($builder.ConnectionString)
    $tables = [ordered]@{}
    try {
        $connection.Open()
        foreach ($table in $connection.GetSchema('Tables').Rows) {
            if ($table.TABLE_TYPE -ne 'TABLE') { continue }
            $name = [string]$table.TABLE_NAME
            if ($name -match '[\[\]\x00]') { throw 'Unsupported Access identifier' }
            $command = $connection.CreateCommand()
            $command.CommandText = 'SELECT * FROM [' + $name + ']'
            try {
                $reader = $command.ExecuteReader()
                try {
                    $columns = @(for ($i = 0; $i -lt $reader.FieldCount; $i++) { $reader.GetName($i) })
                    $rows = [Collections.Generic.List[object]]::new()
                    while ($reader.Read()) {
                        $row = [ordered]@{}
                        for ($i = 0; $i -lt $reader.FieldCount; $i++) {
                            $value = $reader.GetValue($i)
                            if ($value -is [DBNull]) { $value = $null }
                            if ($value -is [byte[]]) { $value = [Convert]::ToBase64String($value) }
                            if ($value -is [datetime]) { $value = $value.ToString('o') }
                            $row[$columns[$i]] = $value
                        }
                        $rows.Add($row)
                    }
                    $tables[$name] = @{ columns = $columns; rows = $rows.ToArray() }
                } finally { $reader.Dispose() }
            } finally { $command.Dispose() }
        }
    } finally { $connection.Dispose() }
    ConvertTo-Json -InputObject $tables -Depth 12 -Compress
}
try { Read-Tables } catch { [Console]::Error.WriteLine($_.ToString()); exit 1 }
exit 0
"""


def read_mdb(path: Path, *, scratch: Path = _SCRATCH) -> dict:
    """Read user tables through 64-bit ACE using a disposable physical copy."""
    path = Path(path)
    if os.name != "nt":
        raise OSError("Windows Access ODBC is required for .mdb readback")
    if path.suffix.lower() != ".mdb" or not path.is_file():
        raise ValueError("an existing .mdb sample is required")
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="dmine-odbc-", dir=scratch) as directory:
        copy = Path(directory) / "drillholes.mdb"
        shutil.copyfile(path, copy)
        result = subprocess.run(
            [str(shell), "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand",
             b64encode(BRIDGE.encode("utf-16-le")).decode("ascii")],
            capture_output=True, timeout=120,
            env={**os.environ, "DMINE_READONLY_MDB": str(copy)},
        )
    if result.returncode or not result.stdout.strip():
        detail = result.stderr.decode("utf-8", "replace").strip()
        if "IM002" in detail:
            raise OSError("The 64-bit Microsoft Access driver is missing. Install the free Access Database Engine 2016, "
                          "file accessdatabaseengine_X64.exe, from " + DRIVER_PAGE)
        raise OSError(f"Access ODBC failed ({result.returncode}): " + detail)
    return json.loads(result.stdout.decode("utf-8-sig"))
