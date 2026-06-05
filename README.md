

# ACT 模型在 StarryOS/QEMU 上的部署全过程总结

本文档总结当前 C 语言版本的 ACT 模型部署流程。当前目标是把 PyTorch 训练得到的 ACT 模型导出为 ONNX，然后使用 ONNX Runtime C API 在 StarryOS/QEMU/RISC-V 环境中完成推理。

整体流程：

```text
PyTorch ACT 模型
-> 导出 ONNX
-> 准备 float32 输入数据
-> 交叉编译 ONNX Runtime RISC-V 动态库
-> 编写 C 语言 ONNX Runtime 推理程序
-> 交叉编译 C 程序为 RISC-V 可执行文件
-> 写入 StarryOS rootfs
-> 在 QEMU/StarryOS 中执行 ACT 推理
```

当前 StarryOS 中跑通的输出形式：

```text
ACT ONNX C inference start
model: /root/act/act.onnx
ORT version: 1.26.0
ONNX C output shape: [1, 8, 3]
first step: left_vel=+0.006228 | right_vel=-0.000566 | gripper_target=-0.000000
```

## 一、当前目录结构

WSL2 Ubuntu 中的项目部署包目录：

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment
├── QEMU_ACT_FULL_FLOW.md
├── build_ort_riscv64_musl.sh
├── install_build_helpers.sh
├── scripts/
│   └── export_onnx.py
├── models/
│   └── act.onnx
├── data/
│   ├── frame_000227.jpg
│   └── stats.json
├── c_onnx/
│   ├── act_onnx_c.c
│   ├── act_onnx_c_riscv64
│   ├── prepare_inputs.py
│   └── input_bins/
│       ├── image_1x1x3x224x224.bin
│       ├── state_1x2.bin
│       ├── action_q01_3.bin
│       └── action_q99_3.bin
└── runtime_libs/
    └── riscv64/
        ├── libonnxruntime.so.1
        ├── libatomic.so.1
        ├── libstdc++.so.6
        └── libgcc_s.so.1
```

StarryOS 中的部署目录：

```text
/root/act
├── act.onnx
├── act_onnx_c_riscv64
└── input_bins/
    ├── image_1x1x3x224x224.bin
    ├── state_1x2.bin
    ├── action_q01_3.bin
    └── action_q99_3.bin
```

StarryOS 中的运行时动态库目录：

```text
/lib/libonnxruntime.so.1
/lib/libatomic.so.1
/lib/libstdc++.so.6
/lib/libgcc_s.so.1
```

## 二、模型导出为 ONNX

原始模型是 PyTorch 的 `model.pt`。StarryOS 上不部署 PyTorch，而是部署 ONNX Runtime，所以需要先把 PyTorch 模型导出成 ONNX。

导出脚本：

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment/scripts/export_onnx.py
```

核心导出逻辑：

```python
torch.onnx.export(
    wrapper,
    (dummy_image, dummy_state),
    ONNX_PATH,
    input_names=["image", "state"],
    output_names=["action"],
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,
)
```

导出结果：

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment/models/act.onnx
```

## 三、输入数据处理

当前 C 语言推理程序不直接处理 JPEG 图片、JSON 文件和归一化逻辑，而是先用 Python 把输入转换成 float32 二进制文件。

输入处理脚本：

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment/c_onnx/prepare_inputs.py
```

生成文件：

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment/c_onnx/input_bins/image_1x1x3x224x224.bin
/home/czw1/proj57-work/proj57/qemu_act_experiment/c_onnx/input_bins/state_1x2.bin
/home/czw1/proj57-work/proj57/qemu_act_experiment/c_onnx/input_bins/action_q01_3.bin
/home/czw1/proj57-work/proj57/qemu_act_experiment/c_onnx/input_bins/action_q99_3.bin
```

各文件含义：

```text
image_1x1x3x224x224.bin
  预处理后的图片输入。
  类型是 float32。
  shape 是 [1, 1, 3, 224, 224]。
  含义是 [batch, camera, channel, height, width]。

state_1x2.bin
  归一化后的状态输入。
  类型是 float32。
  shape 是 [1, 2]。

action_q01_3.bin
  action 的 1% 分位数，用于反归一化。

action_q99_3.bin
  action 的 99% 分位数，用于反归一化。
```

反归一化公式：

```text
real = (normalized + 1) / 2 * (q99 - q01) + q01
```

模型输出的 `action` 是归一化值，不是直接控制量。C 程序会用 `action_q01/action_q99` 把第一步动作还原为真实动作值。

## 四、交叉编译 ONNX Runtime

StarryOS/QEMU 的目标平台是 RISC-V，因此不能使用 x86_64 Linux 的 ONNX Runtime 动态库，需要交叉编译 RISC-V 版本。

ONNX Runtime 源码目录：

```text
/home/czw1/ort-work/onnxruntime
```

交叉编译工具链：

```text
/opt/riscv64-linux-musl-cross/bin/riscv64-linux-musl-gcc
/opt/riscv64-linux-musl-cross/bin/riscv64-linux-musl-g++
```

交叉编译脚本：（这里非常非常慢 给我的wsl2跑崩了一次 我的5070的电脑跑了半个多小时）

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment/build_ort_riscv64_musl.sh
```

编译出的 ONNX Runtime 主库：

```text
/home/czw1/ort-work/onnxruntime/build/Linux/MinSizeRel/libonnxruntime.so.1.26.0
```

当前部署包中保存的 RISC-V 运行库：

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment/runtime_libs/riscv64/libonnxruntime.so.1
/home/czw1/proj57-work/proj57/qemu_act_experiment/runtime_libs/riscv64/libatomic.so.1
/home/czw1/proj57-work/proj57/qemu_act_experiment/runtime_libs/riscv64/libstdc++.so.6
/home/czw1/proj57-work/proj57/qemu_act_experiment/runtime_libs/riscv64/libgcc_s.so.1
```

这些动态库的作用：

```text
libonnxruntime.so.1
  ONNX Runtime 主库，负责加载 ONNX 模型并执行推理。

libatomic.so.1
  原子操作运行库。RISC-V 上部分 atomic 操作需要它。

libstdc++.so.6
  C++ 标准库。虽然推理程序是 C 写的，但 ONNX Runtime 内部是 C++ 实现。

libgcc_s.so.1
  GCC 运行时库，提供底层运行时支持。
```

## 五、C 语言推理程序

当前正式使用的推理源码：

```text
/home/czw1/proj57-work/proj57/qemu_act_experiment/c_onnx/act_onnx_c.c
```

该程序直接使用 ONNX Runtime C API：

```c
#include <onnxruntime_c_api.h>
```

选择 C 语言版本的原因：

```text
1. 生成的 ELF 更简单，StarryOS 加载器更容易兼容。
2. 不依赖 C++ wrapper、异常、RTTI、iostream 等复杂 C++ 机制。（我用c++复杂的机制会出问题 没整明白为啥）
3. ONNX Runtime 官方提供 C API，C 程序可以直接完成模型加载和推理。
```

推理程序核心流程：

```text
1. 拼出模型和输入文件路径。
2. 读取 image/state/action_q01/action_q99 四个 float32 bin 文件。
3. 通过 OrtGetApiBase()->GetApi(ORT_API_VERSION) 获取 ONNX Runtime C API 函数表。
4. 创建 OrtEnv。
5. 创建 OrtSessionOptions。
6. 加载 /root/act/act.onnx，创建 OrtSession。
7. 创建 image/state 输入 Tensor。
8. 调用 g_ort->Run(...) 执行推理。
9. 从 output_tensor 中取出 action。
10. 对第一步 action 做反归一化。
11. 打印 left_vel/right_vel/gripper_target。
12. 释放 ONNX Runtime 对象和 malloc 内存。
```

输出 shape：

```text
[1, 8, 3]
```

含义：

```text
1 = batch size
8 = 一次预测未来 8 个动作步
3 = 每步 3 个动作值
```

动作维度：

```text
left_vel
right_vel
gripper_target
```

第一步动作对应：

```text
action[0] = 第 1 步 left_vel
action[1] = 第 1 步 right_vel
action[2] = 第 1 步 gripper_target
```

## 六、交叉编译 C 推理程序

进入 C 推理目录：

```bash
cd ~/proj57-work/proj57/qemu_act_experiment/c_onnx
```

交叉编译命令：

```bash
/opt/riscv64-linux-musl-cross/bin/riscv64-linux-musl-gcc \
  -O2 \
  -no-pie \
  act_onnx_c.c \
  -I/home/czw1/ort-work/onnxruntime/include/onnxruntime/core/session \
  -L/home/czw1/ort-work/onnxruntime/build/Linux/MinSizeRel \
  -lonnxruntime \
  -Wl,-rpath,/lib \
  -o act_onnx_c_riscv64
```

检查编译结果：

```bash
file act_onnx_c_riscv64
readelf -d act_onnx_c_riscv64 | grep NEEDED
```

正常应看到：

```text
ELF 64-bit LSB executable, UCB RISC-V
NEEDED Shared library: [libonnxruntime.so.1]
NEEDED Shared library: [libc.so]
```

## 七、写入 StarryOS 镜像

StarryOS 镜像路径：

```text
/home/czw1/starryos-work/StarryOS/make/disk.img
```

需要写入 StarryOS 的文件：

```text
/root/act/act.onnx
/root/act/act_onnx_c_riscv64
/root/act/input_bins/image_1x1x3x224x224.bin
/root/act/input_bins/state_1x2.bin
/root/act/input_bins/action_q01_3.bin
/root/act/input_bins/action_q99_3.bin
/lib/libonnxruntime.so.1
/lib/libatomic.so.1
/lib/libstdc++.so.6
/lib/libgcc_s.so.1
```

写入方式是在 WSL2 中使用 `debugfs` 直接修改 StarryOS 的 ext4 镜像。

基本流程：

```bash
cd ~/starryos-work/StarryOS

e2fsck -f -y make/disk.img || true
debugfs -w -f install_commands.debugfs make/disk.img
e2fsck -f -y make/disk.img || true
```

命令含义：

```text
e2fsck -f -y make/disk.img
  检查并修复 ext4 镜像。

debugfs -w -f install_commands.debugfs make/disk.img
  以写模式打开镜像，并根据命令文件写入部署文件。

再次 e2fsck
  写入完成后再次检查文件系统一致性。
```

## 八、在 StarryOS/QEMU 中运行

启动 StarryOS：

```bash
cd ~/starryos-work/StarryOS
make ARCH=riscv64 run
```

进入 StarryOS shell 后执行：

```sh
cd /root/act
./act_onnx_c_riscv64
```

成功输出示例：

```text
ACT ONNX C inference start
model: /root/act/act.onnx
ORT version: 1.26.0
ONNX C output shape: [1, 8, 3]
first step: left_vel=+0.006228 | right_vel=-0.000566 | gripper_target=-0.000000
```

黄色 warning：

```text
Unknown CPU vendor. cpuinfo_vendor value: 0
```

这是 ONNX Runtime 识别不到 StarryOS/QEMU 的 CPU vendor，不影响推理结果。

## 九、当前效果及本项目原创性说明

可执行文件大小12648个字节

![8d687a70ed259ac566613ce08d033823](D:\WeChat_chatting_record\xwechat_files\wxid_ga7m4erhycxr22_5f4a\temp\RWTemp\2026-06\9e20f478899dc29eb19741386f9343c8\8d687a70ed259ac566613ce08d033823.png)

推理时间这里显示25秒 但是我觉得这个time函数有问题 明显没有这么久 可能是因为qemu模拟的问题

![ea204bcaeabe13f282e51fa65d17f612](D:\WeChat_chatting_record\xwechat_files\wxid_ga7m4erhycxr22_5f4a\temp\RWTemp\2026-06\9e20f478899dc29eb19741386f9343c8\ea204bcaeabe13f282e51fa65d17f612.png)



> **本项目在文档撰写 ，排查bug方面使用ai编辑器 但是都是一些体力活 在核心的代码编写 流程设计 交叉编译上均由我个人独立完成 并且本项目没有借鉴任何开源代码 均由自己设计编写**
## 10 补充试验
待验证图片：

![待验证图片 frame_000001](qemu_act_experiment/data/frame_000001.jpg)



左转推理结果：

![左转推理结果](docs/images/left_turn_inference_result.png)

实验参数：
可执行文件大小：12648字节

推理耗时：
real    0m 26.94s
user    0m 0.00s
sys     0m 0.1717986s


左转输出：
left_vel=-0.001547 
right_vel=+0.007225
gripper_target=-0.000000