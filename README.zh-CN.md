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

## 许可

本仓库源代码及 Hugging Face（`Suzukaa-a/songyan-lm`）上发布的预训练模型权重均采用 GNU General Public License v3.0（`GPL-3.0-only`）许可，详见 [LICENSE](LICENSE)。
