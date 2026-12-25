# AGENTS.md

## 1. 项目概述

本项目为 SillyTavern 中文 RAG 扩展。

主要技术栈：
- JavaScript
- Python
- FastAPI
- Milvus
- uv

目标平台：
- Windows
- Linux

## 2. 项目文档

开始任务前根据任务需要阅读：

- docs/architecture.md 项目架构
- docs/requirements.md 功能需求
- docs/progress.md 当前进度
- docs/api.md 接口规范
- docs/testing.md 测试规范

## 3. 开发原则

- 优先复用已有模块。
- 保持现有项目架构和代码风格。
- 避免修改与当前任务无关的代码。
- 避免不必要的抽象和过度设计。
- 不擅自引入大型依赖。
- 保持 Windows 与 Linux 兼容性。
- 保持旧版本用户配置兼容性。
- 不随意删除或覆盖用户数据。
- Python 路径处理优先使用 pathlib。

## 4. 开发流程

简单任务可以直接实现。

复杂任务应先完成：
1. 阅读相关代码和文档。
2. 分析需求及影响范围。
3. 制定实现方案。
4. 确定验收标准。
5. 分阶段实现。

## 5. 检查规范

每次完成代码修改后：

1. 检查 Git 变更内容。
2. 逐条核对原始需求。
3. 检查异常处理及边界条件。
4. 执行相关静态检查。
5. 执行相关自动化测试。
6. 检查已有功能是否受到影响。
7. 修复发现的问题并重新测试。

后端检查命令：

uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest

新增核心业务逻辑时补充自动化测试。

## 6. 文档维护

- 功能完成后更新 progress.md。
- 接口发生变化时更新 api.md。
- 架构发生变化时更新 architecture.md。
- 新增重要技术决策时记录原因。
- 版本发布时更新 CHANGELOG.md。

## 7. 任务完成报告

完成任务后说明：

- 已实现的功能
- 修改的主要文件
- 执行的测试及结果
- 已知问题
- 尚未验证的内容

不得虚构测试结果。



