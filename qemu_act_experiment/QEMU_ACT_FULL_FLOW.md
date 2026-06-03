# Proj57 ACT QEMU/StarryOS 实验完整流程

本文档记录从当前已跑通的 PyTorch/ONNX 推理，到后续在 QEMU 中启动 StarryOS 并完成 ACT CPU 推理的完整路线。

当前实验包位置：

```bash
~/proj57-work/proj57/qemu_act_experiment
```

实验包内容：

```text
qemu_act_experiment/
├── QEMU_ACT_FULL_FLOW.md
├── data/
│   ├── frame_000227.jpg
│   └── stats.json
├── models/
│   └── act.onnx
└── scripts/
    ├── export_onnx.py
    └── test_onnx.py
```

## 0. 当前状态

你已经完成了：

```text
1. WSL2 Ubuntu 里克隆 proj57
2. 下载官方模型和数据
3. 跑通 infer.ipynb 的 PyTorch 推理
4. 导出 act.onnx
5. 用 onnxruntime 跑通 test_onnx.py
```

这说明目前已经完成：

```text
PyTorch model.pt -> ONNX act.onnx -> WSL2 CPU ONNX Runtime 推理
```

还没有完成：

```text
ONNX Runtime C/C++ 推理程序
StarryOS 交叉编译
把程序和模型放入 StarryOS rootfs
QEMU 中运行 ACT 推理
```

## 1. 重新验证当前 ONNX 实验包

进入项目目录：

```bash
cd ~/proj57-work/proj57
```

含义：进入比赛项目根目录。

启用 Python 虚拟环境：

```bash
source .venv/bin/activate
```

含义：使用当前项目里的 Python 环境，里面已经安装了 torch、onnx、onnxruntime 等依赖。

重新导出 ONNX：

```bash
python qemu_act_experiment/scripts/export_onnx.py
```

含义：读取 `output/train/model.pt`，加载 ACT PyTorch 模型，导出到：

```text
qemu_act_experiment/models/act.onnx
```

用 ONNX Runtime 验证推理：

```bash
python qemu_act_experiment/scripts/test_onnx.py
```

含义：读取实验包里的：

```text
models/act.onnx
data/frame_000227.jpg
data/stats.json
```

然后执行一次 CPU 推理，输出：

```text
ONNX 输出 shape: (1, 8, 3)
第一步: left_vel=... | right_vel=... | gripper_target=...
```

如果这一步成功，说明 ONNX 模型、图片预处理、state 归一化、action 反归一化都能在普通 Linux 环境中工作。

## 2. 为什么不能直接把 Python 脚本放进 StarryOS

当前 `test_onnx.py` 依赖：

```text
Python
numpy
Pillow
onnxruntime Python wheel
```

StarryOS/QEMU 任务要求是：

```text
QEMU + StarryOS + CPU + C/C++/Rust
```

所以后续不能把 `test_onnx.py` 当作最终提交程序。它只是验证逻辑用的参考实现。

后续要把它改写成 C/C++/Rust 程序，核心逻辑保持一样：

```text
读取图片
resize 到 224x224
RGB 转 float32
ImageNet normalize
读取/内置 stats.json
归一化 state
ONNX Runtime CPU 推理
反归一化 action
打印 left_vel/right_vel/gripper_target
```

## 3. 安装 StarryOS/QEMU 宿主依赖

回到 WSL2 Ubuntu：

```bash
cd ~
```

含义：回到 Linux 用户主目录，避免把 StarryOS 放进 proj57 项目里混在一起。

安装基础编译工具和 QEMU：

```bash
sudo apt update
sudo apt install -y build-essential cmake clang qemu-system git make curl
```

含义：

```text
build-essential: gcc/g++/make 等基础编译工具
cmake: 后续构建 C/C++ 项目常用
clang: StarryOS 官方手动安装依赖之一
qemu-system: 启动 QEMU 虚拟机
git: 克隆仓库
make: 执行 StarryOS Makefile
curl: 下载工具链或脚本时常用
```

## 4. 克隆 StarryOS

创建工作目录：

```bash
mkdir -p ~/starryos-work
```

含义：新建一个专门放 StarryOS 的目录。

进入该目录：

```bash
cd ~/starryos-work
```

含义：后续 StarryOS 仓库会克隆到这里。

克隆 StarryOS：

```bash
git clone --recursive https://github.com/Starry-OS/StarryOS.git
```

含义：克隆 StarryOS 仓库，并递归下载子模块。StarryOS 官方 README 的 Quick Start 也是使用 `--recursive`。

进入 StarryOS：

```bash
cd StarryOS
```

含义：进入 StarryOS 源码根目录。

如果你之前克隆时忘了 `--recursive`，补执行：

```bash
git submodule update --init --recursive
```

含义：下载 StarryOS 需要的子模块依赖。

## 5. 准备 StarryOS rootfs

默认先做 RISC-V 64，因为 StarryOS 官方 README 把它作为默认目标之一，比赛任务三也只要求 QEMU CPU 跑通。

准备 rootfs：

```bash
make ARCH=riscv64 rootfs
```

含义：下载并准备 StarryOS 在 QEMU 中使用的根文件系统镜像。

如果网络失败，先重复执行一次。rootfs 下载是外部资源，偶发失败很常见。

## 6. 构建并启动 StarryOS QEMU

构建 StarryOS：

```bash
make ARCH=riscv64 build
```

含义：编译 RISC-V 64 目标的 StarryOS。

启动 QEMU：

```bash
make ARCH=riscv64 run
```

含义：用 QEMU 启动 RISC-V 64 的 StarryOS。官方 README 说明 `run` 会在需要时自动重新构建，所以平时也可以直接执行这一条。

如果成功，你会进入 StarryOS 的终端或看到系统启动日志。

退出 QEMU 的常见方式：

```text
Ctrl+A，然后按 X
```

含义：这是 QEMU 终端模式下的退出快捷键。

## 7. 下一步必须做的 C/C++ 推理程序

当前 `test_onnx.py` 已经证明算法链路可行，但 StarryOS 目标程序应该是类似：

```text
act_onnx_infer
```

它需要完成：

```text
1. 加载 act.onnx
2. 读取 frame_000227.jpg 或预处理后的 raw tensor
3. 读取 stats.json 或把 q01/q99 写死进代码
4. 执行 ONNX Runtime CPU 推理
5. 输出第一步动作
```

建议先不要直接上 StarryOS，先在 WSL2 Linux 写 C++ 版并跑通。

建议目录：

```bash
mkdir -p ~/proj57-work/proj57/qemu_act_experiment/cpp_onnx_demo
```

含义：创建 C++ ONNX Runtime 推理程序目录。

后续 C++ 程序最小文件结构：

```text
cpp_onnx_demo/
├── CMakeLists.txt
└── main.cpp
```

推荐先把图片预处理简化：不要一开始在 C++ 里解 JPEG。可以先在 Python 里把图片预处理结果保存成二进制 float32：

```text
image_1x1x3x224x224.bin
state_1x2.bin
```

这样 C++ 第一版只需要：

```text
读 float32 bin
ONNX Runtime 推理
反归一化 action
打印结果
```

这个策略能减少干扰，先验证模型运行，再补 JPEG 解码。

## 8. ONNX Runtime C/C++ 依赖路线

在普通 Linux 里验证 C++ 程序时，可以使用 ONNX Runtime 官方 Linux x64 包。

但是 StarryOS/QEMU 的目标是 RISC-V 64，因此后续要解决：

```text
ONNX Runtime 是否能为 StarryOS/riscv64 构建
libonnxruntime 是否能在 StarryOS 用户态运行
C/C++ 程序如何链接 libc/musl
动态链接还是静态链接
```

如果 ONNX Runtime 直接移植到 StarryOS 难度过高，备选路线是：

```text
1. 进一步简化 ONNX 图
2. 只实现本模型需要的算子
3. 使用更轻量的推理引擎
4. 或把模型拆成更容易部署的计算图
```

但比赛 README 对任务三建议的是 ONNX Runtime，所以第一优先级仍然是尝试 ONNX Runtime CPU。

## 9. 把程序和模型放入 StarryOS rootfs

当你已经有目标架构可运行的：

```text
act_onnx_infer
act.onnx
stats.json
image_1x1x3x224x224.bin
```

下一步是放入 StarryOS rootfs。

先在 StarryOS 仓库里找 rootfs 镜像位置：

```bash
cd ~/starryos-work/StarryOS
find . -iname "*rootfs*" -o -iname "*.img" -o -iname "*.qcow2"
```

含义：查找 rootfs、磁盘镜像或 QEMU 使用的镜像文件。

如果找到的是可 loop mount 的 `.img`，可以尝试：

```bash
sudo mkdir -p /mnt/starry-rootfs
```

含义：创建临时挂载目录。

挂载镜像：

```bash
sudo mount -o loop path/to/rootfs.img /mnt/starry-rootfs
```

含义：把 StarryOS rootfs 镜像挂载到 Linux 目录。

创建应用目录：

```bash
sudo mkdir -p /mnt/starry-rootfs/root/act
```

含义：在 StarryOS rootfs 里创建 `/root/act`。

复制文件：

```bash
sudo cp act_onnx_infer act.onnx stats.json image_1x1x3x224x224.bin /mnt/starry-rootfs/root/act/
```

含义：把推理程序、模型和输入数据放进 StarryOS rootfs。

卸载镜像：

```bash
sudo umount /mnt/starry-rootfs
```

含义：写入完成后安全卸载镜像。

注意：实际镜像路径和格式以 StarryOS 当前构建输出为准。如果不是普通 ext 镜像，不能强行 mount，要先看 StarryOS 的 rootfs 生成脚本。

## 10. 在 QEMU StarryOS 中运行推理

重新启动 QEMU：

```bash
cd ~/starryos-work/StarryOS
make ARCH=riscv64 run
```

含义：启动包含推理程序和模型文件的 StarryOS。

进入系统后，执行：

```sh
cd /root/act
```

含义：进入放置 ACT 推理文件的目录。

增加可执行权限：

```sh
chmod +x act_onnx_infer
```

含义：确保程序能执行。

运行推理：

```sh
./act_onnx_infer
```

含义：在 StarryOS 用户态执行 ACT ONNX CPU 推理。

期望输出类似：

```text
image: frame_000227
output shape: [1, 8, 3]
first_step: left_vel=... right_vel=... gripper_target=...
```

比赛最关心的是动作方向是否和参考一致，例如：

```text
left_vel > right_vel: 右转趋势
left_vel < right_vel: 左转趋势
```

## 11. 最终提交建议

建议最终仓库至少包含：

```text
README_QEMU.md
src/
  act_onnx_infer.cpp
CMakeLists.txt 或 Makefile
models/
  act.onnx
data/
  stats.json
  sample input
docs/
  运行截图
  PyTorch/ONNX/StarryOS 输出对比
```

文档里必须写清楚：

```text
1. 使用的 StarryOS commit
2. 使用的 QEMU 架构
3. 使用的 ONNX Runtime 版本和构建方式
4. 如何把文件放入 rootfs
5. 在 QEMU 里执行什么命令
6. 输出结果如何判断方向正确
```

## 12. 参考

- 比赛仓库：`https://github.com/chenlongos/proj57`
- StarryOS 官方仓库：`https://github.com/Starry-OS/StarryOS`
- StarryOS README 当前说明支持 RISC-V 64、LoongArch64、AArch64，并提供 `make ARCH=riscv64 rootfs/build/run` 的 QEMU 快速启动流程。
