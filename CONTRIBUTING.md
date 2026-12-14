# 贡献指南

欢迎提交问题、文档改进和代码贡献。项目原创软件及配套文档采用 [MIT License](LICENSE)，
版权署名为 `octopuses`；第三方内容按 [NOTICE.md](NOTICE.md) 处理。

## 提交之前

- 确认你有权提交内容，并同意将提交给本项目的原创贡献按 MIT 授权。
- 保留其他作者的版权、许可证和署名，不把第三方内容改标为自己的原创。
- 不提交 API key、口令、`.env`、私钥、私人会话、训练原文、授权回件、盲评题目或模型权重。
- 如涉及外部语料或模型，只提供公开的来源及许可说明，不在 Issue 或 PR 中粘贴敏感正文。
- 安全漏洞请遵循 [SECURITY.md](SECURITY.md)，不要公开可利用细节或真实凭据。

本项目目前不要求另签 CLA，也不要求转让版权。上述贡献许可不修改根目录 MIT 条款。

## 本地检查

本地已验证环境为 Python 3.12 / PyTorch 2.2.2；`requirements.txt` 声明的依赖范围
不代表其中每个版本组合都已测试。建议在独立虚拟环境中，从项目根目录执行：

```bash
# 开发者：Jan。安装依赖并验证，不依赖私有语料或已训练权重。
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python smoke_test.py
```

单元测试使用测试夹具和临时目录，不应要求贡献者下载私有数据。
`train.py` 是随机数据的短训练演示，不是正式训练或质量验收。

## 代码与文档要求

- 让 PR 聚焦于一个目的，并说明动机、变化和验证结果。
- 新增或修改函数、方法时，提供函数级文档字符串，说明用途、关键参数、返回值及必要限制。
- 延续现有工程约定，在函数级注释中标明“开发者：Jan”；保留真实贡献者及原作者署名，
  不删除第三方声明，也不将已有第三方作者替换成项目署名。
- 修改训练、推理、分词或数据逻辑时，增加对应回归测试。
- 不把单测通过、玩具训练或开发集指标描述为正式模型达标。
- 修改参与训练哈希校验的源码可能导致旧任务无法断点恢复；不要改写历史断点来绕过校验。

## 报告问题和提交 PR

仓库公开后，可通过 [GitHub Issues](https://github.com/octopuses-vip/octopuses-llm/issues) 报告非敏感问题，通过 [Pull Request](https://github.com/octopuses-vip/octopuses-llm/pulls) 提交修改。
涉及敏感信息的问题请按[安全说明](SECURITY.md)私下报告。
请提供操作系统、Python/PyTorch 版本、最小复现步骤、预期与实际行为，以及脱敏后的错误摘要。
报告训练或推理问题时，还应说明结构配置及使用的模式，不上传完整会话、原文或私有权重。

新增可公开的文件时，请在审阅内容和授权后更新 [`export_source.py`](export_source.py) 的
`PUBLIC_FILES`；新增示例配置还需确认 `.gitignore` 放行。请在独立导出目录复跑测试，
确保没有遗漏导入依赖和文档链接。
提交前运行 `git diff --cached --check` 并检查 `git diff --cached --name-only`。
`.gitignore` 不会移除已经被跟踪的文件，也不能防止 `git add -f` 强制添加；
公开范围的人工复核见 [GitHub 开源准备清单](docs/open-source.md)。
