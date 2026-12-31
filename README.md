# 3DMine MCP

**让 AI 检查钻孔、估算品位、核对矿体**

[English](README.en.md) · **中文**

![13 个钻孔的品位剖面，由 AI 调用本工具用克里金法估算](docs/images/overview.zh.png)

[![安装测试](https://github.com/Nolanlaw/3dmine-mcp/actions/workflows/install.yml/badge.svg)](https://github.com/Nolanlaw/3dmine-mcp/actions/workflows/install.yml) [![许可证](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) ![Windows 10 | 11](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4)

把钻孔数据库、块体模型和矿体网格交给 AI 检查和计算，参数和结果都能逐项查看。**这些功能不需要安装 3DMine。**

## 可以这样说

- “检查 `钻孔.mdb`：样品区间有没有重叠或缺口，测斜和孔口坐标对不对？”
- “按 6 m 组合样品，拟合变差函数，把块金、基台和变程告诉我。”
- “用普通克里金估算这些块段的品位，再和距离反比法比一比。”
- “这个矿体网格封闭吗？有没有自相交？体积是多少？”
- “这份 DXF 的单位和编码有没有问题？”
- “3DMine 里“中深孔爆破”在哪个菜单？”

<a id="install"></a>

## 安装

需要 Windows 10 或 11（64 位）。不需要安装 3DMine。读取 `.mdb` 钻孔库要用到 64 位 Access 驱动，见[遇到问题](#遇到问题)。

**省事的办法：让 AI 替你装。** 把下面这句话发给 Claude Code、Codex 这类能运行命令的 AI：

```text
帮我装好 3dmine-mcp，并接到你自己身上。安装说明：
https://github.com/Nolanlaw/3dmine-mcp#install
```

**自己动手也只要几步。** 按 `Win` 键，输入 `cmd`，回车，打开命令提示符。

**1.** 安装 [uv](https://docs.astral.sh/uv/)，它会自动准备好 Python。装完关掉窗口，重新打开一个。

```bat
winget install astral-sh.uv
```

**2.** 安装 3dmine-mcp。装完同样重新打开一个窗口。

```bat
uv tool install --python 3.12 https://github.com/Nolanlaw/3dmine-mcp/archive/refs/heads/main.zip
uv tool update-shell
```

**3.** 运行一次。看到“安装成功”就装好了，窗口里还会列出接入 AI 软件的命令。

```bat
3dmine-mcp
```

它默认读取“文档”文件夹最外层的文件。要换成自己的工程文件夹，就运行：

```bat
3dmine-mcp --assets "D:\我的矿山"
```

它会打印带有这个文件夹的接入命令和 JSON，用它们接入就行。

**4.** 接到你的 AI 软件上：

| AI 软件 | 怎么接 |
| --- | --- |
| Claude Code | 运行打印出来的 `claude mcp add …` 那一行 |
| Codex | 运行打印出来的 `codex mcp add …` 那一行 |
| Claude 桌面版 | 设置 → 开发者 → 编辑配置，贴入打印出来的 JSON，保存后从托盘彻底退出再打开 |
| Cursor | 把 JSON 贴进 `%USERPROFILE%\.cursor\mcp.json` |
| VS Code | `Ctrl+Shift+P` → **MCP: Add Server** → **Command (stdio)**，填刚才打印的 `.exe` 完整路径 |

配置文件里已经有别的服务时，只把里面那一段加进 `mcpServers`。JSON 长这样：

```json
{
  "mcpServers": {
    "3dmine": {
      "command": "C:\\Users\\你的用户名\\.local\\bin\\3dmine-mcp.exe"
    }
  }
}
```

开一个新对话，先问一句：**“列出 3DMine 工具现在能看到的文件”** 能答上来就可以用了。

<details>
<summary>给代为安装的 AI 看</summary>

不在交互窗口中运行 `3dmine-mcp` 时，它会作为 MCP 服务启动，不打印说明，所以请直接用下面的命令接入。把路径换成 `uv tool dir --bin` 显示的文件夹，要写完整路径。

```bat
claude mcp add --scope user 3dmine -- "C:\Users\你的用户名\.local\bin\3dmine-mcp.exe"
codex mcp add 3dmine -- "C:\Users\你的用户名\.local\bin\3dmine-mcp.exe"
```

上面提到的 `--assets "D:\我的矿山"` 也可以直接加在这两行命令的末尾。

winget 首次运行会询问是否同意条款，可以加上 `--accept-source-agreements --accept-package-agreements`。`3dmine-mcp --version` 可以确认安装。

</details>

## 它能做什么

| 方面 | 内容 |
| --- | --- |
| **钻孔** | 检查 `.mdb` 钻孔库的孔口、测斜和样品区间，按长度组合样品 |
| **品位估算** | 变差函数计算与拟合、普通克里金、距离反比、克里金邻域分析、条带（Swath）对比 |
| **矿体网格** | 检查是否封闭、有无自相交和重复面，计算体积，修正面的朝向 |
| **资源量核对** | 对照 GB/T 17766-2020 或 JORC 2012，核对体重数据和依据是否齐全 |
| **文件与坐标** | 读取 `.blk`、`.3dm`、`.3ds` 的基本信息，统计块体文本，检查 DXF 和 CGCS2000 坐标系设置 |
| **命令速查** | 用中文搜索 753 条 3DMine 命令，告诉你在哪个界面和菜单里 |

## 用之前先了解

- 它只读你指定的那一个文件夹，不改动里面的文件。
- 计算结果用于检查和参考。正式的资源储量报告仍要由有资质的人员审核签字。
- 让 AI 直接操作 3DMine 软件的部分（`--native`）还在试验，只在作者自己的 3DMine 2017.5 上跑通过，换一台电脑多半启动不了。爆破设计命令默认关闭。
- AI 读到的文字、数据和预览图会作为对话内容发给你使用的 AI 服务商。工具本身只在你的电脑上运行，不会另外上传文件。涉密资料请先确认能不能这样用。

## 遇到问题

<details>
<summary>读取 <code>.mdb</code> 时提示缺少 Access 驱动</summary>

从微软下载免费的 [Access 数据库引擎 2016](https://www.microsoft.com/download/details.aspx?id=54920)，选 `accessdatabaseengine_X64.exe`，装完重启 AI 软件。装有 64 位 Office（含 Access）的电脑一般已经自带。

</details>

<details>
<summary>提示“‘3dmine-mcp’ 不是内部或外部命令”</summary>

关掉命令提示符，重新打开一个再试。还不行就运行 `uv tool update-shell`，再重新打开一次，或者重启电脑。

</details>

<details>
<summary>下载很慢，或者中途断开（国内网络）</summary>

先在同一个窗口里运行这两行，换成国内镜像，再重新执行第 2 步：

```bat
set UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple
set UV_PYTHON_INSTALL_MIRROR=https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone
```

GitHub 本身打不开时，用浏览器下载 [ZIP 文件](https://github.com/Nolanlaw/3dmine-mcp/archive/refs/heads/main.zip)，再从本地安装：

```bat
uv tool install --python 3.12 "%USERPROFILE%\Downloads\3dmine-mcp-main.zip"
```

</details>

<details>
<summary>Windows 的“智能应用控制”拦截了程序</summary>

换用 Python 自带的方式安装和启动：

```bat
winget install Python.Python.3.12
```

重新打开一个窗口，再运行：

```bat
py -3.12 -m pip install https://github.com/Nolanlaw/3dmine-mcp/archive/refs/heads/main.zip
py -3.12 -m dmine_mcp_app
```

最后一行会打印接入 AI 软件的命令，照着用就行。

</details>

<details>
<summary>AI 说找不到这个工具</summary>

改完配置要重启 AI 软件，再开一个新对话。在 Claude Code 里输入 `/mcp` 可以看到连接状态。

</details>

没解决？[提一个 issue](https://github.com/Nolanlaw/3dmine-mcp/issues)，附上报错内容和 `3dmine-mcp --version` 的结果。

## 更新和卸载

```bat
uv tool upgrade 3dmine-mcp
uv tool uninstall 3dmine-mcp
```

第一行更新，第二行卸载。运行前先退出 AI 软件，否则会提示文件正在使用。

卸载时也把 AI 软件里的那段配置删掉，例如 `claude mcp remove --scope user 3dmine`。设置和记录在 `%LOCALAPPDATA%\3dmine-mcp`，不需要了可以一起删。

## 更多

工作方式：AI 软件通过 [MCP](https://modelcontextprotocol.io) 调用本工具，计算都在本机的 Python 里完成。

文档：[命令覆盖台账](docs/REACHABILITY_LEDGER.md) · [跨软件交换格式](docs/GEO_ICD_V2.md) · [测试报告](docs/DMINE_BENCH_V1.md) · [设计决定](docs/adr/README.md) · [更新记录](CHANGELOG.md) · [参与开发](CONTRIBUTING.md)

以 [Apache 2.0](LICENSE) 许可证发布。本项目与 3DMine 没有关系，也未获得其认可，软件名称归各自所有者。
