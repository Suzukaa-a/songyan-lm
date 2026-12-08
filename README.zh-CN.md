# songyan-lm

[English](README.md)

面向[松烟输入法](https://github.com/Suzukaa-a/songyan-android)（[iOS](https://github.com/Suzukaa-a/songyan-ios)）和 `librime` 的端侧语言模型（`.sylm`）、字符 n-gram 语法模型（`.sygr`）、C++ `mmap` 运行时、`librime` 插件与训练脚本。

- **预训练模型下载**：[huggingface.co/Suzukaa-a/songyan-lm](https://huggingface.co/Suzukaa-a/songyan-lm)

## 目录结构

- `runtime/` — 独立 C++17/20 `mmap` 运行时（`sylm_engine.cc`、`sygr_engine.cc`）及测试
- `rime-plugin/` — `librime` 插件（`songyan_lm_filter`、`songyan_lm_predictor`、`songyan_lm_predict_translator`、`songyan_grammar`）
- `src/songyan_lm/` — 模型训练、导出与 `.sygr` 构建脚本
- `eval/` — 输入法评测集

## Rime 接入

1. 将本仓库放到 `librime/plugins/songyan-lm` 并正常编译 `librime`。
2. 从 [huggingface.co/Suzukaa-a/songyan-lm](https://huggingface.co/Suzukaa-a/songyan-lm) 下载模型到 Rime 用户数据目录。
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
- `songyan_lm.enabled`：`"1"` 或 `"0"`（密码/无痕输入框关闭并清空缓存）
- `songyan_lm.prediction`：`"1"` 或 `"0"`
- `songyan_lm.tier3_trigger`：在 `songyan_lm/tier3_on_demand: true` 下，输入停顿约 100 ms 后设为 `"1"` 触发候选补充

## 编译运行时测试

```bash
cmake -B runtime/build -S runtime -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build -j
./runtime/build/test_runtime path/to/songyan_lm_30m_q4.sylm
./runtime/build/test_grammar path/to/songyan_gram_12m.sygr
```

## 插件测试（真实 librime）

`rime-plugin/tests/e2e/` 用真实的 librime 加载插件，覆盖重排、隐私场景直通与错键纠正。需要一份 librime 构建和一个 `.sylm` 模型：

```bash
cmake -S rime-plugin -B build/rime-plugin -DCMAKE_BUILD_TYPE=Release \
  -DSONGYAN_LM_LIBRIME_PREFIX=<librime 前缀或 songyan-ios 的 engine 目录> \
  -DSONGYAN_LM_TEST_MODEL=path/to/songyan_lm_30m_q4.sylm
cmake --build build/rime-plugin -j
ctest --test-dir build/rime-plugin --output-on-failure
```

`SONGYAN_LM_LIBRIME_PREFIX` 可以是安装前缀（`include/rime_api.h`、`lib/lib{rime,glog,leveldb,marisa,opencc,yaml-cpp}`），也可以是 songyan-ios 的 `.local/engine` 目录。插件还需要 librime 源码头文件和 Boost；找不到时用 `SONGYAN_LM_LIBRIME_SOURCE`、`SONGYAN_LM_LIBRIME_GEN_DIR`（含 `rime/build_config.h`）和 `SONGYAN_LM_BOOST_ROOT` 指定。没有前缀或模型时，`e2e_*` 测试显示为跳过。运行时测试同样用 `-DSONGYAN_LM_TEST_MODEL` / `-DSONGYAN_LM_TEST_GRAMMAR`（`cmake -S runtime -B runtime/build`，再 `ctest --test-dir runtime/build`）。

## 错键基准

把 `eval/typo_benchmark_v1.json` 经 librime 与插件按三种触点模式（none、full、holes）回放，输出准确率与延迟表：

```bash
python3 scripts/run_e2e_benchmark.py --librime-prefix <前缀> \
  --model path/to/songyan_lm_30m_q4.sylm --grammar path/to/songyan_gram_12m.sygr \
  --scheme-zip path/to/songyan-pinyin.zip [--baseline <git-ref>]
```

中间文件写在 `.scratch/e2e_benchmark/`。`--baseline` 会用该 git ref 另建一个 harness，用于前后对比。`scripts/eval_typo_benchmark.py` 是另一套 Python 侧的多策略对比，依赖 Squirrel 的 librime，予以保留。

## 许可

本仓库源代码及 Hugging Face（`Suzukaa-a/songyan-lm`）上发布的预训练模型权重均采用 GNU General Public License v3.0（`GPL-3.0-only`）许可，详见 [LICENSE](LICENSE)。
