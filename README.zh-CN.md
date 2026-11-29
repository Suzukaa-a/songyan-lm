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
  songyan_lm/model: songyan_lm_18m_q4.sylm
  songyan_lm/prediction: true
  songyan_grammar/model: songyan_gram_2m.sygr
```

前端可通过标准 `RimeSetProperty` 传递光标前文和隐私状态：

- `songyan_lm.context`：光标前的 UTF-8 文本
- `songyan_lm.enabled`：`"1"` 或 `"0"`（密码/无痕输入框关闭并清空缓存）
- `songyan_lm.prediction`：`"1"` 或 `"0"`

## 编译运行时测试

```bash
cmake -B runtime/build -S runtime -DCMAKE_BUILD_TYPE=Release
cmake --build runtime/build -j
./runtime/build/test_runtime path/to/songyan_lm_18m_q4.sylm
./runtime/build/test_grammar path/to/songyan_gram_2m.sygr
```

## 许可

MIT，详见 [LICENSE](LICENSE)。
