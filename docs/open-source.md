# GitHub 源码发布清单

[← 返回 README](../README.md) · [贡献指南](../CONTRIBUTING.md) · [安全说明](../SECURITY.md)

开发者：Jan。本文只讨论公开源码；发布模型、开放语料和部署服务是独立决策。

## 1. 哪些文件进入源码包

[`export_source.py`](../export_source.py) 中的 `PUBLIC_FILES` 是逐文件清单。新增文件不会自动进入公开版本。
不要递归复制工作区、打包全部 `output/`，也不要直接在混有实验资料的目录执行全量暂存。

| 公开内容 | 保留原因 |
|---|---|
| 模型、数据处理、训练、推理、评估和正式流程的通用 Python 代码 | 可阅读、修改和复现实验流程；导入工具不附带第三方正文 |
| `configs/mini.json`、`configs/small-zh-v1.json`、`requirements.txt` | 通用结构、训练示例和依赖，不绑定本地词表或设备路径 |
| `make_demo_data.py`、`qa_data.py`、清单内的测试与文档 | 可生成合成夹具并用自有数据验证，无需本地实验目录 |
| `LICENSE`、`NOTICE.md`、`README.md`、贡献与安全说明、Git 规则、源码导出工具 | 说明许可、运行方式与发布边界 |

**只保留在本地：**

- `data/`、`dataset*/`、散落的 JSONL、CSV、TSV、Parquet、数据清单、授权凭据、盲评资料：可能含第三方正文、个人信息、私有问答或尚未取得再分发许可的内容。
- `output/`、模型、优化器断点、词表、日志、内部审阅记录、旧源码副本、导出包：可能包含原文、路径或过期版本。只有新导出的独立源码目录是审阅对象。
- 固定来源的历史会话准备、评估、专用配置及对应测试，身份问答专用准备和评估脚本，历史实验报告：绑定私有样本、行号或留出题，不是通用运行依赖。
- 机器专用配置、部署命令、环境文件、密钥、数据库、压缩包、虚拟环境、编辑器文件及缓存。

[`.gitignore`](../.gitignore) 是日常防误加规则，不能防止强制添加、已跟踪文件或历史提交泄露。
`*.json` 默认忽略，仅显式放行两个通用配置。新增公开配置需同时复核忽略规则和导出清单。

## 2. 导出和验证

在项目根目录使用已激活的 Python 环境。导出工具只需要标准库，不会安装依赖、初始化仓库、提交或联网。

```bash
# 开发者：Jan。先检查拟公开文件清单，选择一个不存在的目标目录。
python export_source.py
DEST="output/source-$(date +%Y%m%d-%H%M%S)"
python export_source.py --output "$DEST"
python export_source.py --verify "$DEST"
```

`--verify` 逐字节对照当前源码，拒绝缺失、额外项与符号链接。应在产生缓存、执行示例或初始化 Git **之前**核对。
它不会判断文件中的内容是否应该公开。导出后若修改源码，须换一个新目录重新导出、验证。

```bash
# 开发者：Jan。仅在导出的源码中运行；不要把解释器缓存写回源码目录。
cd "$DEST"
python -m pip install -r requirements.txt
export PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s tests -v
python smoke_test.py
```

也可在另一份临时副本中按 [README 快速开始](../README.md#快速开始) 走完小预算训练、微调和推理，避免把演示输出带进发布目录。

## 3. 人工复核后才提交

1. 核实作者、版权归属及第三方来源。原创软件与配套文档使用 [MIT](../LICENSE)，保留 `Copyright (c) 2026 octopuses` 和许可正文。第三方依赖、真实语料与权重适用各自条款，见 [NOTICE](../NOTICE.md)。
2. 查看所有拟公开文件，尤其是注释、测试夹具、配置和文档中的账号、机器路径、服务地址、凭据、私人问答及评测内容。配合凭据扫描工具；没有命中不等于没有风险。
3. 只在审阅通过、没有 `.git` 的独立导出目录初始化**新仓库**。如果要延续既有仓库，先另查全部分支、标签、历史、LFS 和子模块，不要把快照检查视为历史审计。

```bash
# 开发者：Jan。以下为 Bash 手动步骤，仅在审核后的全新导出目录内执行。
git init -b main
python export_source.py | git add --pathspec-from-file=-
git diff --cached --check
diff -u <(python export_source.py) <(git ls-files | LC_ALL=C sort)
git diff --cached
```

如检查失败、清单不一致或发现非公开内容，停止发布。已暴露的凭据应先撤销或轮换，再处理历史和已分发副本。

目标仓库为 [octopuses-vip/octopuses-llm](https://github.com/octopuses-vip/octopuses-llm)。复核通过且确认远端为空后，在上述新仓库中配置 `origin`。已有远端或提交历史时，先核对，不要覆盖。

```bash
# 开发者：Jan。仅配置并核对本地远端地址，不提交或推送。
git remote add origin https://github.com/octopuses-vip/octopuses-llm.git
git remote get-url origin
```

由仓库所有者决定提交、推送和可见性，建议先进行私有审阅。公开前配置可用的私密问题报告渠道；公开后抽查下载包是否包含 `LICENSE` 且没有额外资料。

## 4. 数据与模型另行审批

源码校验成功不等于有权分发语料、已经训练出正式模型或通过独立评测。涉及真实语料请先核对权利、隐私和留出边界，参见[正式语料接收](formal-corpus-intake.md)。若另行发布模型，按[验收与离线发布](formal-release.md)执行，随推理源码保留 `LICENSE`，并单独审核权重范围、署名和 `NOTICE.md`。
