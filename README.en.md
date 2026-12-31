# 3DMine MCP

**Let your AI check drill holes, estimate grades and verify orebodies**

**English** · [中文](README.md)

![A section with 13 drill holes and kriged block grades, computed by this tool](docs/images/overview.en.png)

[![Install test](https://github.com/Nolanlaw/3dmine-mcp/actions/workflows/install.yml/badge.svg)](https://github.com/Nolanlaw/3dmine-mcp/actions/workflows/install.yml) [![Licence](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) ![Windows 10 | 11](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4)

Hand your drill hole database, block model or orebody mesh to the AI to be checked and calculated. Every parameter and result can be inspected. **None of this needs 3DMine to be installed.**

## Things you can ask

- “Check `holes.mdb`: do any sample intervals overlap, and are the surveys and collars right?”
- “Composite the samples to 6 m, fit a variogram and tell me the nugget, sill and range.”
- “Estimate these blocks by ordinary kriging and compare the result with inverse distance.”
- “Is this orebody mesh closed? Does it intersect itself? What is its volume?”
- “Are the units and the encoding of this DXF file right?”
- “Which 3DMine menu has the ring blasting commands?”

<a id="install"></a>

## Install

You need 64-bit Windows 10 or 11. 3DMine is not required. Reading `.mdb` databases needs the 64-bit Access driver, see [Troubleshooting](#troubleshooting).

**The easy way: let your AI install it.** Send this to Claude Code, Codex or any other AI that can run commands:

```text
Install 3dmine-mcp for me and connect it to yourself. Instructions:
https://github.com/Nolanlaw/3dmine-mcp#install
```

**Doing it yourself takes a few steps.** Press the `Win` key, type `cmd` and press Enter to open the Command Prompt.

**1.** Install [uv](https://docs.astral.sh/uv/). It takes care of Python for you. Then close the window and open a new one.

```bat
winget install astral-sh.uv
```

**2.** Install 3dmine-mcp. Again, open a new window afterwards.

```bat
uv tool install --python 3.12 https://github.com/Nolanlaw/3dmine-mcp/archive/refs/heads/main.zip
uv tool update-shell
```

**3.** Run it once. It says that it is installed and prints the line for your AI app.

```bat
3dmine-mcp
```

By default it reads the files directly inside your Documents folder. To use your own project folder, run:

```bat
3dmine-mcp --assets "D:\my mine"
```

It prints the connect lines and the JSON with that folder included. Use those.

**4.** Connect your AI app:

| AI app | How |
| --- | --- |
| Claude Code | Run the printed `claude mcp add …` line |
| Codex | Run the printed `codex mcp add …` line |
| Claude Desktop | Settings → Developer → Edit Config, paste the printed JSON, save, then quit from the tray and open it again |
| Cursor | Paste the JSON into `%USERPROFILE%\.cursor\mcp.json` |
| VS Code | `Ctrl+Shift+P` → **MCP: Add Server** → **Command (stdio)**, enter the full path of the `.exe` that was printed |

If the file already lists other servers, add only the inner entry to `mcpServers`. The JSON looks like this:

```json
{
  "mcpServers": {
    "3dmine": {
      "command": "C:\\Users\\you\\.local\\bin\\3dmine-mcp.exe"
    }
  }
}
```

Start a new chat and ask: **“List the files the 3DMine tool can see”** If you get an answer, you are ready.

<details>
<summary>For an AI doing the installation</summary>

Outside an interactive window `3dmine-mcp` starts as an MCP server and prints nothing, so connect it directly. Use the folder shown by `uv tool dir --bin` and write the full path:

```bat
claude mcp add --scope user 3dmine -- "C:\Users\you\.local\bin\3dmine-mcp.exe"
codex mcp add 3dmine -- "C:\Users\you\.local\bin\3dmine-mcp.exe"
```

`--assets "D:\my mine"` from above can also go at the end of these two lines.

winget asks about its terms on first use, `--accept-source-agreements --accept-package-agreements` answers that. `3dmine-mcp --version` confirms the installation.

</details>

## What it can do

| Area | Details |
| --- | --- |
| **Drill holes** | Checks collars, surveys and sample intervals in `.mdb` databases, composites samples by length |
| **Grade estimation** | Experimental and fitted variograms, ordinary kriging, inverse distance, kriging neighbourhood analysis, swath comparison |
| **Orebody meshes** | Finds holes, self-intersections and duplicate faces, computes volumes, corrects face orientation |
| **Resource checks** | Checks density data and supporting evidence against GB/T 17766-2020 or JORC 2012 |
| **Files and coordinates** | Reads the headers of `.blk`, `.3dm` and `.3ds` files, summarises block text files, checks DXF files and CGCS2000 settings |
| **Command search** | Searches 753 3DMine commands and shows the interface and menu they are in |

## Good to know

- It only reads the one folder you give it and never changes the files in it.
- Results are for checking and reference. A formal resource report still has to be reviewed and signed by a qualified person.
- Driving 3DMine itself (`--native`) is experimental. It has only worked with the author’s own copy of 3DMine 2017.5 and will probably not start on another computer. Blast design commands are switched off by default.
- Text, numbers and previews that the AI reads become part of the chat and go to your AI provider. The tool itself runs on your computer and uploads nothing on its own. Check whether that is allowed before you use it with confidential files.

## Troubleshooting

<details>
<summary>Reading an <code>.mdb</code> file reports a missing Access driver</summary>

Download the free [Access Database Engine 2016](https://www.microsoft.com/download/details.aspx?id=54920) from Microsoft, choose `accessdatabaseengine_X64.exe`, and restart your AI app afterwards. Computers with 64-bit Office including Access usually have it already.

</details>

<details>
<summary>“'3dmine-mcp' is not recognized as an internal or external command”</summary>

Close the Command Prompt and open a new one. If that does not help, run `uv tool update-shell` and open another new window, or restart the computer.

</details>

<details>
<summary>Smart App Control blocks the program</summary>

Install and start it through Python itself:

```bat
winget install Python.Python.3.12
```

Open a new window, then run:

```bat
py -3.12 -m pip install https://github.com/Nolanlaw/3dmine-mcp/archive/refs/heads/main.zip
py -3.12 -m dmine_mcp_app
```

The last line prints how to connect your AI app.

</details>

<details>
<summary>The AI cannot find the tool</summary>

Restart the AI app after changing its settings, then start a new chat. In Claude Code, `/mcp` shows the connection.

</details>

Still stuck? [Open an issue](https://github.com/Nolanlaw/3dmine-mcp/issues) with the error message and the output of `3dmine-mcp --version`.

## Update and remove

```bat
uv tool upgrade 3dmine-mcp
uv tool uninstall 3dmine-mcp
```

The first line updates, the second removes. Quit your AI app first, otherwise Windows reports that a file is in use.

When you remove it, delete its entry from the AI app too, for example with `claude mcp remove --scope user 3dmine`. Settings and records are in `%LOCALAPPDATA%\3dmine-mcp`, delete that folder if you no longer need them.

## More

How it works: your AI app calls this tool through [MCP](https://modelcontextprotocol.io), all calculations run in Python on your machine.

Documentation: [Command coverage](docs/REACHABILITY_LEDGER.md) · [Exchange format](docs/GEO_ICD_V2.md) · [Test report](docs/DMINE_BENCH_V1.md) · [Design decisions](docs/adr/README.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

Released under the [Apache 2.0](LICENSE) licence. This is an independent project, not affiliated with or endorsed by 3DMine. Product names belong to their owners.
