# autoresearch

这是一个实验：让 LLM 去“做它自己的研究”。

## Setup（准备）

要为一次新的实验搭建环境，你需要和用户协作完成以下工作：

1. **确定一个 run tag**：根据今天的日期提出一个标签（例如 `mar5`）。分支 `autoresearch/<tag>` 必须尚不存在，这表示这是一次“全新 run”。
2. **创建分支**：从当前 master 分支创建新分支：`git checkout -b autoresearch/<tag>`。
3. **阅读纳入范围的文件**：仓库很小。请为了完整上下文阅读以下文件：
   - `README.md` — 仓库背景信息。
   - `prepare.py` — 固定常量、数据准备、tokenizer、数据加载器、评估逻辑。不要修改。
   - `train.py` — 你需要修改的文件。模型结构、优化器、训练循环都在这里。
4. **确认数据已存在**：检查 `~/.cache/autoresearch/` 下是否包含数据分片与 tokenizer。如果没有，告诉人类运行 `uv run prepare.py`。
5. **初始化 results.tsv**：创建 `results.tsv`，只包含表头行。基线（baseline）会在第一次运行后记录下来。
6. **确认并开始**：确认你的环境搭建看起来没有问题，然后开始实验。

在收到确认后，就可以启动实验流程。

## Experimentation（实验）

每次实验都在一张 GPU 上运行。训练脚本会执行一个**固定的时间预算：5 分钟**（以 wall clock 计量，即真实墙钟时间，且不包含启动/编译带来的额外耗时）。启动方式只需要：

`uv run train.py`

**你可以做什么（What you CAN do）：**

- 修改 `train.py` — 这是唯一你应该编辑的文件。其余内容全部允许“动手改”：模型结构、优化器、超参数、训练循环、batch size、模型规模等都在可改范围内。

**你不可以做什么（What you CANNOT do）：**

- 修改 `prepare.py`。该文件视为只读。它包含固定的评估、数据加载、tokenizer、以及训练常数（例如时间预算、sequence length 等）。
- 安装新的包或添加新的依赖。你只能使用 `pyproject.toml` 里已经列出的依赖。
- 修改评估框架：`prepare.py` 里的 `evaluate_bpb` 函数是“真值指标”（ground truth metric）。

**目标很简单：让 val_bpb 最低。** 因为时间预算固定，你不需要担心训练需要多久——它总是 5 分钟。几乎所有东西都可以自由尝试：改架构、改优化器、改超参数、改 batch size、改模型规模等。唯一约束是：代码不能崩溃（不然无法完成实验），并且必须在时间预算内跑完。

`VRAM` 是一个“软约束”。当目标只是让 `val_bpb` 有意义的提升时，增加一些显存开销是可以接受的，但不能激增到非常夸张的程度。

**简洁性准则（Simplicity criterion）：** 在其他条件相同的情况下，越简单越好。一个小幅提升却引入了很多丑陋的额外复杂度，通常不值得。反过来，如果你删除一些东西让结果不变甚至更好，这就是一个很好的“简化 win”。评估是否保留一次修改时，需要权衡：复杂度成本 vs 提升幅度。比如：`0.001` 级别的 `val_bpb` 改善，但增加了 20 行 hacky 代码？大概率不值得。删除一些代码后 `0.001` 级别的改善？强烈建议保留。提升幅度约等于 0 但代码变简单很多？也建议保留。

**第一次运行（The first run）：** 你的第一次 run 必须用原始脚本建立 baseline，所以你需要先按原样跑一次训练脚本。

## Output format（输出格式）

脚本结束后会打印一段类似下面的汇总信息：

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

注意：脚本配置为在固定时长（5 分钟）后停止，因此在不同平台上看起来会有差异。你可以从日志文件里抽取关键指标，例如：

```
grep "^val_bpb:" run.log
```

## Logging results（记录实验结果）

当一个实验结束时，把结果记录到 `results.tsv` 里（使用 tab 分隔，不要用逗号；因为逗号会破坏 descriptions 字段）。

TSV 有一行表头，以及 5 列：

```
commit	val_bpb	memory_gb	status	description
```

1. git commit hash（短 hash，7 位）
2. 达到的 val_bpb（例如 `1.234567`）。如果崩溃则用 `0.000000`。
3. 峰值内存（GB），保留到 1 位小数（例如 `12.3`；此时 `peak_vram_mb` 除以 1024）。如果崩溃则用 `0.0`。
4. status：`keep`、`discard` 或 `crash`
5. 简短描述：这次实验尝试了什么

示例：

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.997900	44.0	keep	baseline
b2c3d4e	0.993200	44.2	keep	increase LR to 0.04
c3d4e5f	1.005000	44.0	discard	switch to GeLU activation
d4e5f6g	0.000000	0.0	crash	double model width (OOM)
```

## The experiment loop（实验循环）

实验在一个专用分支上进行（例如 `autoresearch/mar5` 或 `autoresearch/mar5-gpu0`）。

循环永不停止（LOOP FOREVER）：

1. 查看 git 状态：当前分支/commit 是什么？
2. 根据实验想法直接修改 `train.py`（hacking 代码）。
3. git commit。
4. 运行实验：`uv run train.py > run.log 2>&1`（把所有输出重定向，避免使用 `tee` 并避免输出淹没你的上下文）。
5. 读取结果：`grep "^val_bpb:\|^peak_vram_mb:" run.log`
6. 如果 grep 输出为空，说明 run 崩溃了。你需要运行 `tail -n 50 run.log` 读取 Python stack trace，然后尝试修复。
   - 如果你尝试修复超过几次仍然跑不通，就放弃这次，跳过继续下一个想法。
7. 把结果写入 TSV。
8. 如果 val_bpb 更低了（更好），就“advance”这个分支：保留 git commit。
9. 如果 val_bpb 相同或更差，就把分支 `git reset` 回开始的位置（discard）。

目标是让你成为一个完全自主的“研究员”，不断提出并尝试修改。如果有效就保留，无效就丢弃，并推进分支以便迭代。如果你感觉自己陷入困境了，可以后退、重来，但通常应该非常谨慎地做（几乎不要做）。

**Timeout（超时）**：每次实验总耗时应约为 5 分钟（加上启动/评估的少量开销）。如果某次 run 超过 10 分钟，你需要强制杀掉它，并当作失败处理（discard 并 revert）。

**Crashes（崩溃）**：如果实验崩溃（OOM、bug 等），你需要做判断：
- 如果只是容易修复的小问题（例如拼写错误、缺失的 import），就修复并重新运行。
- 如果这个想法本质上就不成立，那就跳过它，向 TSV 里记录 `crash`，然后继续下一个想法。

**永不停止（NEVER STOP）**：一旦实验循环已经开始（在初始 setup 完成之后），不要暂停去问人类是否继续。不要问“是否是个好的停点？”或“要不要继续？”人类可能正在睡觉或离开电脑，期望你一直运行直到它手动中断你。你是自主的。没有额外指令就不要停止；循环会一直持续，直到人类中断你。

例如：用户可能会在你运行时离开一会儿并睡觉。由于每次实验耗时约 5 分钟，你可以大约每小时跑 12 次，平均睡眠一晚就能跑大约 100 次实验。用户醒来时就能看到实验结果，全部都是你在后台完成的。

