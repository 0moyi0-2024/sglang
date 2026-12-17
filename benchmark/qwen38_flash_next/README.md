# 在 NPU 上跑 Qwen3.8-Flash-Next V3

## 1. 准备框架和算子

2026-12-17 交接版使用 CANN 9.2.0。下面两个 PR 对应这次优化，复现请用表里的提交号。

| 仓库 | PR | 提交号 |
|---|---|---|
| SGLang | [#52107](https://github.com/sgl-project/sglang/pull/52107) | [`f0b3e9302581bedad8a16dcd4a310c329fc13bbe`](https://github.com/sgl-project/sglang/commit/f0b3e9302581bedad8a16dcd4a310c329fc13bbe) |
| sgl-kernel-npu | [#1076](https://github.com/sgl-project/sgl-kernel-npu/pull/1076) | [`d98167b8c3cb73a6b78f8daac1ff6f2c2cef3e68`](https://github.com/sgl-project/sgl-kernel-npu/commit/d98167b8c3cb73a6b78f8daac1ff6f2c2cef3e68) |

**直接用这个交接分支就能跑。** 框架代码和表里相同，另外带了本目录的启动脚本。已有表中框架版本，也可以只复制本目录。

```bash
git clone --depth 1 --branch repro/qwen38-flash-next-npu-20261217 \
    https://github.com/fishAndShrimp/sglang.git sglang
```

A3 和 950DT 用同一份算子代码，编译时要选各自的芯片架构。A3 用 `2201`，950DT 用 `3510`。**按机器选下面一段，整段复制运行即可。** 在启动服务的 Python 环境里安装，已装好对应版本可跳过。

### A3 编译并安装算子

```bash
git clone --depth 1 https://github.com/sgl-project/sgl-kernel-npu.git
cd sgl-kernel-npu
git fetch --depth 1 origin d98167b8c3cb73a6b78f8daac1ff6f2c2cef3e68
git checkout d98167b8c3cb73a6b78f8daac1ff6f2c2cef3e68
git submodule update --init --recursive

# 在 sgl-kernel-npu 仓库根目录编译并安装
python3 setup.py --arch-version 2201 --third-party ops_transformer
python3 -m pip install --no-deps --force-reinstall output/sgl_kernel_npu-*.whl
cd ..
```

### 950DT 编译并安装算子

```bash
git clone --depth 1 https://github.com/sgl-project/sgl-kernel-npu.git
cd sgl-kernel-npu
git fetch --depth 1 origin d98167b8c3cb73a6b78f8daac1ff6f2c2cef3e68
git checkout d98167b8c3cb73a6b78f8daac1ff6f2c2cef3e68
git submodule update --init --recursive

# 在 sgl-kernel-npu 仓库根目录编译并安装
python3 setup.py --arch-version 3510 --third-party ops_transformer
python3 -m pip install --no-deps --force-reinstall output/sgl_kernel_npu-*.whl
cd ..
```

## 2. 启动服务

服务和测速两个终端都从刚才执行 `git clone` 的目录开始，运行下面三行。把 `MODEL_PATH` 填成本机的权重目录。

```bash
cd sglang
export PYTHONPATH="$(realpath python)${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH=/path/to/Qwen3.8-Flash-Next
```

在服务端按机器选一组命令，设备号换成空闲的 die。脚本已开启双流和 NEXTN 三步投机解码，关闭了 Radix Cache 和图片 embedding 缓存。

**A3，TP8 / EP8（8 个 die）**

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash benchmark/qwen38_flash_next/serve_a3_tp8.sh
```

**A3，TP16 / EP16 / attention DP2（16 个 die）**

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
bash benchmark/qwen38_flash_next/serve_a3_tp16.sh
```

**950DT，TP8 / EP8（8 个 die）**

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
bash benchmark/qwen38_flash_next/serve_950dt_tp8.sh
```

## 3. 用 SGLang 官方客户端测速

等服务就绪，在同一台机器的第二个终端运行。两种测试都用 [ShareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/main)，每轮 32 条请求、并发 32。首次运行会自动下载数据。已有数据时可先设置 `export SHAREGPT_FILE=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json`。

**快速测一轮短回答**，每条输入 1024、输出 128 个 token。

```bash
python3 -m sglang.benchmark.serving --backend sglang \
    --host 127.0.0.1 --port "${PORT:-30000}" \
    --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
    --dataset-name random --dataset-path "${SHAREGPT_FILE:-}" \
    --tokenize-prompt --random-range-ratio 1 --seed 42 \
    --num-prompts 32 --max-concurrency 32 \
    --random-input-len 1024 --random-output-len 128
```

**复现 950DT TP8 长回答性能**，每条输出 4096 个 token。整段复制到 Bash 里运行。先把三档输入各预热一轮，再按相同顺序各测两轮。

```bash
(
    set -e
    out=$(mktemp -d)
    echo "测速结果目录 $out"
    bench_long() {
        python3 -m sglang.benchmark.serving --backend sglang \
            --host 127.0.0.1 --port "${PORT:-30000}" \
            --model "$MODEL_PATH" --tokenizer "$MODEL_PATH" \
            --dataset-name random --dataset-path "${SHAREGPT_FILE:-}" \
            --tokenize-prompt --random-range-ratio 1 --seed 42 \
            --num-prompts 32 --max-concurrency 32 \
            --random-input-len "$1" --random-output-len 4096 \
            --warmup-requests "$2" --output-file "$out/$1.jsonl"
    }
    for n in 1024 8192 4096; do
        bench_long "$n" 1
    done
    for n in 1024 8192 4096; do
        bench_long "$n" 0
        bench_long "$n" 0
    done
)
```

每档输入对应一个 JSONL 文件。例如，`1024.jsonl` 的第 1 行是预热结果，第 2、3 行是正式结果。取后两行 `output_throughput` 的平均值，就能对照下表的输出吞吐。

## 4. 性能和精度

### 950DT 长回答性能

使用 `serve_950dt_tp8.sh`，TP8 / EP8，8 张物理卡。三档输入共跑了 9 轮，每轮都完成 32 条请求，共输出 32 × 4096 = 131072 个 token。下表取每档第 2、3 轮的平均值。

| 每条输入 (token) | 每条输出 (token) | MTP 接受长度 (token) | TTFT (s) | TPOT (ms) | 输出吞吐 (tok/s) | 物理卡均输出吞吐 (tok/s) | 整批耗时 (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 4096 | 2.846 | 1.635 | 9.82 | 2310.71 | 288.84 | 56.73 |
| 4096 | 4096 | 2.867 | 4.409 | 10.56 | 2024.34 | 253.04 | 64.76 |
| 8192 | 4096 | 2.869 | 8.455 | 11.16 | 1832.16 | 229.02 | 71.76 |

这组数据使用 torch / torch_npu 2.14.0。sgl-kernel-npu 的 Python 代码为 `d98167b8`，原生库沿用了 `48466f56` 编译的版本。

### A3 短回答性能对比

在 [ShareGPT](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/tree/main) 纯文本测试中，并发为 32，输入长度分别为 1024、4096 和 8192 个 token，每条只输出 128 个 token。**TP8 的输出吞吐达到主线的 2.18～3.89 倍，TP16 / attention DP2 达到主线的 2.12～3.17 倍。**

短回答场景下，处理输入的时间占比较大，所以输出吞吐看起来可能较低。本次只在 950DT 上测了 ShareGPT 每条输出 4096 个 token 的场景，两组结果不能直接比较。

数据来自 [SGLang PR #52107 的性能对比](https://github.com/sgl-project/sglang/pull/52107)。当时对比的是主线 `1f02e92a47` 和 PR `db185b9d55`，本次交接版尚未重测这组对照。

### 交接版精度

SGLang PR 还在继续完善。时间有限，2026-12-17 交接版的精度只测了一轮，结果供参考。

| 配置 | GPQA Diamond 全部 198 题 | MathVision testmini 单图五选一 134 题 |
|---|---:|---:|
| A3 TP8 | 184/198（92.93%） | 114/134（85.07%） |
| A3 TP16 / attention DP2 | 180/198（90.91%） | 未完成 |
| 950DT TP8 | 179/198（90.40%） | 116/134（86.57%） |

- [GPQA Diamond](https://www.modelscope.cn/datasets/AI-ModelScope/gpqa_diamond) 从 ModelScope 下载 `train.jsonl`。用 EvalScope 跑全部 198 题，开启思考，温度 0.9，每题采样一次。评测时上下文开到 262144，启动脚本默认是 65536。
- [MathVision testmini](https://www.modelscope.cn/datasets/Misraj/MathVision_testmini) 从 ModelScope 下载 `data/testmini-00000-of-00001.parquet`。这是 Misraj 去掉多图题后整理的单图版，共 246 题。我们只测了其中的 134 道五选一题，开启思考，推理强度为 `low`，温度为 0。

**复现时注意**

- 三组 GPQA 都按第 1 节的提交重新编译了算子。A3 TP8 前 150 题用 prefill 分块 8192，显存不足后用 2048 跑完剩下 48 题。950DT TP8 用 128。
- A3 TP16 跑 GPQA 时关闭了启动时的 TP 显存均衡检查。之后复测 ShareGPT 和 MathVision 时，服务在捕图阶段遇到 HCCL 错误，因此这两项没有成绩。
- 950DT 的 MathVision 沿用上面长回答测速的环境。GPQA 使用 torch / torch_npu 2.13.0。
