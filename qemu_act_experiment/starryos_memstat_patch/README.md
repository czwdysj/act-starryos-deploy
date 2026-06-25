# StarryOS /proc 内存统计最小补丁

本目录保存本项目在 StarryOS/QEMU 上统计 ACT 推理进程运行时内存所用的最小内核补丁快照。

目标不是完整复刻 Linux `/proc`，而是满足比赛文档要求的运行时内存统计：让 `/proc/self/status` 能输出 `VmSize`、`VmHWM`、`VmRSS`。

## 文件说明

```text
kernel/src/task/memstat.rs
  新增文件。
  遍历进程地址空间里的 memory area，并逐页查询页表。
  查询成功的页计入 resident memory，也就是 VmRSS 的来源。

kernel/src/task/mod.rs
  在 ProcessData 中新增 rss_high_water 字段。
  该字段记录进程历史峰值 RSS，用于输出 VmHWM。
  同时导出 ProcessMemStat，供 /proc 代码调用。

kernel/src/pseudofs/proc.rs
  修改 /proc/[pid]/status 的生成逻辑。
  读取 ProcessMemStat 后，在 status 中输出 VmSize、VmHWM、VmRSS。
```

## 核心原理

`VmSize` 是进程虚拟地址空间中已经映射的总字节数。

`VmRSS` 是当前真实驻留在内存中的页数。补丁通过：

```rust
aspace.page_table().query(vaddr)
```

逐页查询页表。能查到物理页的虚拟页，说明它当前实际占用了内存。

`VmHWM` 是历史峰值 RSS。每次读取 `/proc/[pid]/status` 时，用当前 RSS 更新 `rss_high_water`。

## 迁移方式

在 StarryOS 源码根目录中，把本目录下的文件按路径合入：

```text
kernel/src/task/memstat.rs
kernel/src/task/mod.rs
kernel/src/pseudofs/proc.rs
```

注意：`mod.rs` 和 `proc.rs` 是当前项目使用的 StarryOS 版本快照。迁移到其他 StarryOS 版本时，不建议无脑覆盖，应重点合入以下几处：

1. 在 `kernel/src/task/mod.rs` 中添加 `mod memstat;`。
2. 在 `kernel/src/task/mod.rs` 中导出 `ProcessMemStat`。
3. 在 `ProcessData` 中添加 `rss_high_water: AtomicUsize`。
4. 在 `ProcessData::new()` 中初始化 `rss_high_water`。
5. 添加 `update_rss_high_water()` 方法。
6. 在 `kernel/src/pseudofs/proc.rs` 的 `task_status()` 中输出 `VmSize`、`VmHWM`、`VmRSS`。

## 构建命令

当前 WSL2 环境下需要显式加入 RISC-V musl 工具链路径，并规避当前 nightly 的 warning 渲染 ICE：

```bash
cd ~/starryos-work/StarryOS
export PATH=/opt/riscv64-linux-musl-cross/bin:/home/czw1/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export RUSTFLAGS=-Awarnings
make ARCH=riscv64 build
```

## 验证命令

启动 QEMU：

```bash
make ARCH=riscv64 run
```

进入 StarryOS 后执行：

```sh
cat /proc/self/status
```

成功时应看到类似：

```text
Tgid:   10
Pid:    10
VmSize: 1996 kB
VmHWM:  376 kB
VmRSS:  376 kB
```

ACT 左转补充实验中，本项目已验证补丁内核下可以继续运行：

```sh
cd /root/act
./act_onnx_c_profile_riscv64
```

实测推理结果仍为左转趋势：

```text
first step: left_vel=-0.001547 | right_vel=+0.007225 | gripper_target=-0.000000
```

其中 `left_vel < right_vel`，符合差速小车左转判断。
