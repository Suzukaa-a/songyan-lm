<div align="center">

# songyan-lm

**端侧听写、中英文语言模型（`.sylm`）、语法模型（`.sygr`）、C++ `mmap` 运行时与 `librime` 插件。**

[![Hugging Face 模型](https://img.shields.io/badge/Hugging%20Face-Suzukaa--a%2Fsongyan--lm-yellow)](https://huggingface.co/Suzukaa-a/songyan-lm)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

[English](README.md) · 简体中文

<br>

<img src=".github/screenshots/demo.png" width="820" alt="SongyanLM 实测演示 — 热词长句、冷门科技术语与生僻字整句重排">

</div>

为 [松烟 Android 版](https://github.com/Suzukaa-a/songyan-android)、[松烟 iOS 版](https://github.com/Suzukaa-a/songyan-ios) 与桌面端 `librime` 提供整句重排、错键纠正与上屏联想能力。

## 核心特性

- **离线听写**支持边说边预览，松手后可以校对。ARM64 设备上长句定稿更快。
- **零依赖 C++17/20 `mmap` 运行时：** 独立单文件推理引擎（`sylm_engine.cc`、`sygr_engine.cc`），只读 `mmap` 零拷贝加载、ARM64 NEON / i8mm 向量加速、候选前缀 KV-Cache 共享，并支持移动端低内存回收。
- **整句重排与上屏联想：** `.sygr` 字符 n-gram 语法打分（支持 CJK 扩展 A/B 与普粤联合叠加）配合 `.sylm` 因果 GQA Transformer 整句重排、复用缓存的局部 Tier-3 补全与连续上屏联想预测。
- **噪声信道错键纠正（有无 `.sylm` 均可用）：** 结合高斯按键落点概率与音节纠错（破音节、多键、漏键、`-ian`/`-ain` 换位、`t`/`y` 滑键），覆盖全拼及小鹤 / 自然码 / 微软双拼，精确命中始终优先、不误抢准确输入。
- **引擎侧隐私保护：** 通过 `RimeSetProperty`（`songyan_lm.enabled`）在密码框与无痕场景直通绕过并立即清空缓存上下文。

## 目录结构

- `runtime/` — C++ 打字与语法引擎（`sylm_engine.cc`、`sygr_engine.cc`）、`songyan_speech` 的[听写接口](runtime/include/songyan_dictation.h)和测试
- `rime-plugin/` — `librime` 插件（`songyan_lm_filter`、`songyan_lm_predictor`、`songyan_lm_predict_translator`、`songyan_grammar`）与真实 `librime` 端到端测试
- `src/songyan_lm/` — 模型训练、导出与 `.sygr` 构建脚本
- `eval/` — 输入法错键与候选评测集（`typo_benchmark_v1.json`）
- `scripts/` — 端到端基准测试（`run_e2e_benchmark.py`）与评测工具

## RIME 接入

1. 将本仓库放到 `librime/plugins/songyan-lm` 并正常编译 `librime`。
2. 从 [huggingface.co/Suzukaa-a/songyan-lm](https://huggingface.co/Suzukaa-a/songyan-lm) 下载预训练模型到 RIME 用户数据目录。
3. 在 `<schema>.custom.yaml` 中加入补丁：

```yaml
patch:
  engine/processors/@before 0: songyan_lm_predictor
  engine/translators/@before 0: songyan_lm_predict_translator
  engine/filters/@after last: songyan_lm_filter
  songyan_lm/model: songyan_lm_30m_q4.sylm
  songyan_lm/prediction: true
  songyan_lm/tier3: true
  songyan_lm/tier3_on_demand: true   # 移动端停顿按需触发；设为 false 则桌面端同步（带分差门控）
  songyan_grammar/model: songyan_gram_12m.sygr
  translator/max_homophones: 8
  # 可选的方案级切分边扣分（取值 [-30, 0]，两个键各自独立、互不影响）：
  # songyan_grammar/edge_penalty: -8.0            # 仅在加载 .sygr 模型时生效
  # songyan_grammar/no_model_edge_penalty: -5.0   # 仅在未加载语法模型时生效（未设时沿用 librime 默认 -13.8155）
```

前端可通过标准 `RimeSetProperty` 传递光标前文、隐私状态和按需 Tier-3 触发信号：

- `songyan_lm.context`：光标前的 UTF-8 文本
- `songyan_lm.enabled`：`"1"` 或 `"0"`（密码 / 无痕输入框关闭并清空缓存）
- `songyan_lm.prediction`：`"1"` 或 `"0"`
- `songyan_lm.tier3_trigger`：在 `songyan_lm/tier3_on_demand: true` 下，输入停顿约 100 ms 后设为 `"1"` 触发候选补充

## 编译与测试

### 运行时测试

```bash
cmake -B runtime/build -S runtime -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build -j
ctest --test-dir runtime/build --output-on-failure
./runtime/build/test_runtime path/to/songyan_lm_30m_q4.sylm
./runtime/build/test_grammar path/to/songyan_gram_12m.sygr
./runtime/build/test_mobile --review path/to/mandarin.syad path/to/voice.syav < mono-16k-s16le.pcm
```

### 插件端到端测试（真实 `librime`）

`rime-plugin/tests/e2e/` 使用真实 `librime` 加载插件，覆盖整句重排、隐私直通与错键纠正：

```bash
cmake -S rime-plugin -B build/rime-plugin -DCMAKE_BUILD_TYPE=Release \
  -DSONGYAN_LM_LIBRIME_PREFIX=<librime 前缀或 songyan-ios 的 engine 目录> \
  -DSONGYAN_LM_TEST_MODEL=path/to/songyan_lm_30m_q4.sylm
cmake --build build/rime-plugin -j
ctest --test-dir build/rime-plugin --output-on-failure
```

`SONGYAN_LM_LIBRIME_PREFIX` 可以是安装前缀（`include/rime_api.h`、`lib/lib{rime,glog,leveldb,marisa,opencc,yaml-cpp}`）或 `songyan-ios` 的 `.local/engine` 目录；未自动找到时可通过 `SONGYAN_LM_LIBRIME_SOURCE`、`SONGYAN_LM_LIBRIME_GEN_DIR` 与 `SONGYAN_LM_BOOST_ROOT` 指定。

### 错键基准

将 `eval/typo_benchmark_v1.json` 经 `librime` 与插件按三种触点模式（`none`、`full`、`holes`）回放，输出准确率与延迟表：

```bash
python3 scripts/run_e2e_benchmark.py --librime-prefix <前缀> \
  --model path/to/songyan_lm_30m_q4.sylm --grammar path/to/songyan_gram_12m.sygr \
  --scheme-zip path/to/songyan-pinyin.zip [--baseline <git-ref>]
```

## 松烟生态

| 仓库 | 说明 |
| --- | --- |
| **songyan-lm**（本仓库） | 端侧 `.sylm` 语言模型、`.sygr` 语法模型、C++ `mmap` 运行时与 `librime` 插件 |
| [songyan-android](https://github.com/Suzukaa-a/songyan-android) | 松烟输入法 Android 版 |
| [songyan-ios](https://github.com/Suzukaa-a/songyan-ios) | 松烟输入法 iPhone / iPad 版 |
| [songyan-pinyin](https://github.com/Suzukaa-a/songyan-pinyin) | 松烟拼音与双拼 RIME 输入方案、词库、粤语词表与热词库 |
| [songyan-asr](https://github.com/Suzukaa-a/songyan-asr) | 松烟键盘的离线语音润色、标点和数字格式处理 |
| [songyan-themes](https://github.com/Suzukaa-a/songyan-themes) | 网页外观编辑器（[在线打开](https://suzukaa-a.github.io/songyan-themes/)），Android 与 iOS 通用 |

## 许可

Copyright © 2026 Suzukaa-a。本仓库源代码及 Hugging Face（`Suzukaa-a/songyan-lm`）发布的预训练模型权重均采用 [GPL-3.0-only](LICENSE) 许可。
