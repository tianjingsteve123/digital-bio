# WSL Ubuntu Connection Guide / WSL Ubuntu 连接指南

## English Summary

This workspace **must** run inside WSL (Windows Subsystem for Linux), not
via SSH.  All conda environments, GPU/CUDA access, and build scripts are
designed for the WSL Ubuntu environment.

**Quick connect:**

1. Open Cursor, press `Ctrl+Shift+P`.
2. Type **WSL: Connect to WSL using Distro...** and select **Ubuntu**.
3. Open the folder `/mnt/c/coding`.
4. Verify the bottom-left corner shows `WSL: Ubuntu`.

Alternatively, from a WSL terminal:

```bash
cursor /mnt/c/coding
```

---

> [!IMPORTANT]
> **不要使用 SSH 连接 WSL。** WSL 有专用连接协议，SSH 仅用于远程服务器。

## 打开完整工作区

### 方法 1: 命令面板（推荐）

1. 打开 Cursor → `Ctrl+Shift+P`
2. 输入 **WSL: Connect to WSL using Distro...**
3. 选择 **Ubuntu**
4. 打开文件夹 `/mnt/c/coding`

### 方法 2: WSL 终端

```bash
cursor /mnt/c/coding
```

## SSH vs WSL 对比

| 连接方式 | 命令参数 | 用途 |
|----------|----------|------|
| **WSL** | `--remote wsl+Ubuntu` | 本机 WSL 环境（正确） |
| **SSH** | `--remote ssh-remote+...` | 远程服务器（不适用于 WSL） |

## 验证连接

打开 Cursor 后，左下角应显示：

```
WSL: Ubuntu
```

如果显示 `SSH: ...` 则连接方式不正确。

## 为什么必须用 WSL？

- Conda 环境在 Linux 中：`~/miniconda3/envs/`
- GPU/CUDA 通过 WSL2 直通访问
- 所有工具链（nvmolkit, rdkit, torch, jax）都在 WSL 内安装和运行
- Build scripts（`scripts/build/wsl_*.sh`）为 bash 编写
