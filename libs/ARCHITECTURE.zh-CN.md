# Deep Agents 核心 SDK 架构与设计（中文版）

本文档面向两类读者：想快速建立心智模型的新贡献者，以及需要核对行为契约的维护者。它先给出全景，再分「架构设计」与「功能设计」两篇展开，最后用设计决策总表与修改指南收束。

## 前言

- **范围**：`libs/deepagents/` 核心 SDK。不覆盖 `libs/code`（dcode）、`libs/acp`、`libs/evals`、`libs/talon` 等周边包。
- **与英文版的关系**：`libs/ARCHITECTURE.md` 是面向新贡献者的叙述性地图；本文是设计详解，补充动机、取舍与行为契约。两者不是逐段对应关系。
- **文档基线**：`27bfd7e7`（2026-12-03）。代码演进后，请以符号名而非行号为准。
- **引用约定**：正文用「文件 + 符号」定位（如 `graph.py` 的 `create_deep_agent()`），不引用行号；常量直接给值。设计理由以 `〔证据：…〕` 标注出处；源码没有解释性注释的，会明确写「代码未说明」，不做推断性补全。
- **关于 `openwiki/`**：该目录是自动生成的证据索引（已含大量 Mermaid），请勿手工编辑；需要更新时改源码/文档，让工作流重新生成。本文只把其页面作为旁证。
- **术语**：`harness`（承托运行时行为的框架层）、`middleware`（中间件）、`backend`（文件/状态/执行后端）、`profile`（按 provider/模型调优的声明式配置）、`subagent`（子代理）、`skill`（技能）、`memory`（记忆）、`HITL`（human-in-the-loop，人工审批）、`checkpoint`（LangGraph 检查点）。

## 目录

**全景（1）→ 架构设计（2）→ 功能设计（3）→ 行为契约（4）→ 总结（5）→ 附录**。第一部分先给定位、三层结构、设计原则、目标与落地场景、阅读路线；第二、三部分展开结构与能力的设计理由；第四部分列不可破坏的行为约束；第五部分用决策总表、已知限制与修改指南收束；附录收中间件参考、后端参数与证据索引。

---

# 第一部分 全景（总）

## 1.1 一页定位：harness，不是 runtime

Deep Agents 是一个 **batteries-included、有主张的 agent harness**，构建在 LangChain 的 `create_agent()` 与 LangGraph 运行时之上。它不引入新的运行时，也不接管图的执行；它做的事情是：为长任务智能体预装一套默认能力（文件系统、子代理、上下文压缩、技能、记忆、人工审批），并把这些能力封装成可替换的中间件、后端与 Profile。

根命题可以概括为一句话：**Deep Agents 是装配层，不是执行引擎。** `create_deep_agent()` 负责组装，执行、状态、检查点、流式与中断全部交给 LangGraph。

实践上有两个推论：判断问题时先问「行为属于哪一层」（装配在 `graph.py`，请求期在中间件，存储/执行在 backend，模型构造在 ProviderProfile）；扩展时优先复用 LangChain/LangGraph 的既有机制（middleware 协议、state、checkpoint、interrupt），而不是另起炉灶。

〔证据：`README.md` 的定位陈述；`libs/ARCHITECTURE.md` 的 "It does not introduce a new runtime"；openwiki `architecture/sdk-construction-execution.md` 的 "assembly boundary" 断言〕

## 1.2 三层结构与一次运行的生命周期

```mermaid
flowchart TB
    subgraph DA["Deep Agents · 有主张的 harness"]
        A1["create_deep_agent 装配"]
        A2["middleware 栈"]
        A3["backends 存储/执行抽象"]
        A4["profiles 模型与运行时调优"]
    end
    subgraph LC["LangChain · agent 抽象"]
        B1["create_agent：model + tools + middleware → agent loop"]
    end
    subgraph LG["LangGraph · 运行时"]
        C1["state / checkpoint"]
        C2["streaming"]
        C3["interrupts"]
    end
    DA --> LC --> LG
    A2 -. "wrap_model_call / wrap_tool_call 介入" .-> B1
```

图 1-1　三层结构与依赖方向

| 层 | 拥有什么 | 在本仓库中的位置 |
|---|---|---|
| LangGraph | 图执行、状态、检查点、流式、中断 | 依赖（安装的 `langgraph`） |
| LangChain | `create_agent()`、middleware 协议、agent loop | 依赖（安装的 `langchain`） |
| Deep Agents | 默认中间件栈、后端、子代理、技能、记忆、Profile | `graph.py`、`middleware/`、`backends/`、`profiles/` |

一次完整运行分为两个阶段：

```mermaid
flowchart TD
    S(["create_deep_agent"]) --> R["解析模型与 Harness Profile"]
    R --> B["解析 backend（默认 StateBackend）"]
    B --> P["组装系统提示词 USER → BASE → SUFFIX"]
    P --> SA["构建子代理（默认 general-purpose）"]
    SA --> ST["组装主中间件栈（core → caller → tail）"]
    ST --> CA["create_agent(...) + with_config(recursion_limit=9999)"]
    CA --> G(["CompiledStateGraph"])

    G --> INV(["invoke(state)"])
    INV --> BA["before_agent：加载技能/记忆"]
    BA --> LOOP{"agent loop"}
    LOOP --> BM["before_model → wrap_model_call 链 → 模型"]
    BM --> TC{"有 tool_calls?"}
    TC -->|是| WT["wrap_tool_call 链 → 工具/后端"]
    WT --> LOOP
    TC -->|否| AA["after_agent → 返回最终状态"]
```

图 1-2　构造与执行的生命周期

要点：构造阶段只发生在 `create_deep_agent()` 调用时，产出 `CompiledStateGraph`；执行阶段由 LangGraph 驱动，中间件在请求边界与工具执行边界介入。两个阶段的职责分离，是理解后续所有设计的前提。

## 1.3 设计原则一页表

仓库 README 给出四条产品原则；本文把它们映射到具体机制：

| 原则 | 含义 | 落地机制 | 详见 |
|---|---|---|---|
| Opinionated（有主张） | 开箱即用，默认值就是推荐配置 | 默认中间件栈、必需脚手架、默认 `StateBackend`、默认 `general-purpose` 子代理 | §2.4、§2.6 |
| Extensible（可扩展） | 任何一块都可替换或增量定制 | 按名替换中间件、自定义 `tools`、可插拔 backend、Profile 覆盖 | §2.6、§3.5 |
| Model-agnostic（模型无关） | 同一 harness 适配不同 provider/模型 | 双 Profile、prompt caching、内容兼容、拒答处理 | §3.5 |
| Production-ready（可用于生产） | 长任务需要可恢复、可观测、可审批 | LangGraph 检查点/流式/中断、HITL、权限规则 | §2.5、第四部分 |
| Trust the LLM，边界在工具/沙箱层 | 不指望模型自律；把约束放在执行边界 | 文件权限、HITL、沙箱后端、后端能力过滤 | §3.6 |

〔证据：`README.md` 的四条原则与安全模型；openwiki `concepts/permissions-hitl.md` 的 denial/review/backend authority 分离〕

## 1.4 目标、能力与落地：能用它做什么

本节回答「为什么用它、能做什么、付出什么、不能做什么、已经做成什么」；机制细节见第二、三部分。

### 1.4.1 目标

**一句话**：把长任务 agent 中反复出现的装配（计划、文件、委派、上下文管理）固化成一套与模型无关、开箱即用的默认值，让应用层只写业务增量。

具体目标与 §1.3 的四条原则一一对应：默认栈面向长程、多步任务；任何一块可覆盖而不必 fork；支持任意具备 tool calling 的模型；执行/状态/流式/中断复用 LangGraph，观测、评估、部署可接 LangSmith。〔证据：`README.md` 的原则与 "Inspired by Claude Code" 说明；Deep Agents 文档的 "harness for complex, multi-step work"〕

### 1.4.2 能做什么：能力 → 典型场景

| 典型场景 | 主要用到的能力 | 仓库内示例 / 公开案例 |
|---|---|---|
| 深度研究、知识问答 | `task` 子代理并行调研、文件系统沉淀中间结果、压缩长文 | `examples/deep_research`、`deploy-mcp-docs-agent`；Stripe Kai |
| 编码与软件工程 | shell/沙箱、文件工具、skills、HITL 审批 | `libs/code`（dcode）、Open SWE、`deploy-coding-agent` |
| 销售 / GTM 助手 | 动态技能选择、自主规划、经 API/MCP 分发、定时后台任务 | Apollo AI Assistant |
| 员工 / 业务运营助手（HR、财务、IT） | supervisor + 读/检索/执行子代理、沙箱代码做数据规范化 | Rippling AI |
| 内容生产与营销 | 记忆、技能、子代理、结构化输出 | `content-builder-agent` |
| 数据分析 / Text-to-SQL | 计划、技能工作流、评分子代理 | `text-to-sql-agent`、`rubric_middleware` |

这些场景的共同点：任务跨多步、需要外部工具、产出值得沉淀成文件或记忆；单轮问答并不需要这套 harness。

### 1.4.3 代价与边界

**代价**（采用前应预算）：

- **上下文与 token**：默认提示词、工具 schema、常驻记忆都占窗口；压缩会额外调用模型；工具结果被驱逐后模型可能回读（§3.1.2、§3.4）。
- **延迟**：中间件链、子代理往返、压缩调用都会增加端到端时延；并行子代理可以摊薄，但不能消除。
- **复杂度**：栈序敏感、层次多；排障要先定位层（§5.3），Profile 叠加还需推理最终生效值（§3.5.2）。
- **工程与运维**：生产级文件持久化、执行隔离需要换 backend/沙箱；可观测、评估、部署通常配 LangSmith；异步子代理依赖已部署的远程图，且仍是 Beta（§3.2.3）。
- **模型能力**：harness 不能弥补模型；工具调用与长程规划弱的模型会放大试错与无效调用。
- **安全责任在调用方**：trust-the-LLM；本地 shell 无隔离；权限只覆盖内置文件工具；工具排除不是安全边界（§3.6.3、§5.2）。

**边界**（不适合或不能指望）：

- 不是 runtime、沙箱、ACL 或审批系统，也不替代 LangGraph；简单单轮任务用 `create_agent()` 更轻，图结构本身要定制时用 LangGraph。
- 不提供无限上下文：摘要会丢细节，卸载内容需要回读（§3.1.2）。
- 默认 `StateBackend` 仅 thread 级，跨会话要显式换后端（§2.5.2）。
- `excluded_tools` / `_ToolExclusionMiddleware` 只校准可见面，不能作为安全控制（§3.6.3）。

### 1.4.4 已公开的落地结果

以下为厂商公开材料（2026 年）；数字未经独立审计、口径各异，只作可行性证据，不构成基准承诺。来源链接见附录 C。

| 组织 | 场景 | 公开做法 | 公开结果 |
|---|---|---|---|
| Apollo | GTM AI Assistant | 从固定 supervisor 迁到 Deep Agents + 动态 skills；同一助手经 API/MCP/CLI 分发 | 「初始开发到上线的投入减少约 80–85%」；支持定时/后台任务，如每日推送 top 50 ICP leads |
| Rippling | 员工助手（HR/财务/IT） | supervisor 协调 5–7 个专用子代理（read / RAG / action）；action 子代理用沙箱代码做数据规范化 | 面向全球数百万用户生产运行；约 6 个月交付 |
| Stripe | Kai（公司级知识与工作流助手） | Deep Agents 提供 tool loop、中间件、流式与状态；S3 虚拟文件系统 + 沙箱 + skills | 1 名工程师 1 周做出首版；开放预览 1 周达到季度采用目标，约 4 周从 296 增至 5,000+ 用户（16x） |
| LangChain 内部（自用） | 编码 CLI、LangSmith 助手、个人邮件助手、Agent Builder | 约一个月内交付四个基于 Deep Agents 的应用；公开了长任务 agent 的评估方法 | 单步/整轮/多轮评估与可复现环境实践 |

一个值得注意的共同模式：三个外部案例都把「模型/工具循环、上下文管理、子代理」交给 harness，把「领域工具、上下文数据、权限与评估」留给自己。这也对应本仓库的扩展边界（§2.6.1）。

## 1.5 阅读路线

- **新贡献者**：1.2 → 2.3 → 2.4 → 3.1 → 5.1，先建立「装配—执行—能力」的骨架，再看决策账本。
- **维护者**：4（契约）→ 5.2（已知限制）→ 5.3（修改指南），再按需跳转到具体设计章节。
- **选型/业务评估**：1.1 → 1.4 → 5.2 → 2.4.2，先确认适用性与代价，再看关键机制。
- **排障**：工具缺失看 §3.6.1；工具被拒/暂停看 §3.6.2；上下文溢出看 §3.1.2；模型特化行为看 §3.5；只在委派任务中出现的行为看 §3.2。

---

# 第二部分 架构设计：结构、装配与运行

## 2.1 设计立场：有主张的 harness

**解决什么问题**：长任务智能体需要的默认能力（文件、委派、压缩、技能、记忆）如果每个应用都从零搭建，既重复又容易做出互不兼容的默认值。Deep Agents 的选择是把这些能力预装成一套有立场的默认配置。

**设计**：在 `create_agent()` 之上预装一套默认中间件栈（文件系统、子代理、压缩、技能、记忆、请求收尾）、一套可插拔后端（文件/状态/执行介质）、按 provider/模型调优的 Profile 体系，以及默认 `general-purpose` 子代理与 `task` 工具。

**为什么这样设计**：

- **复用而不是重造运行时**：状态、检查点、流式、中断是 LangGraph 的成熟能力。若 Deep Agents 自带运行时，就要同步维护图引擎、持久化、流式协议与中断语义，成本高且没有差异化收益。〔证据：`libs/ARCHITECTURE.md` 的 "Deep Agents ... does not introduce a new runtime"；openwiki `architecture/sdk-construction-execution.md` 的 "assembly boundary"〕
- **默认值即产品**：OpenAI/Anthropic 等 provider 的差异、长任务的上下文压力、工具面的安全边界，都是每个 agent 应用会遇到的共性问题。把答案固化成默认栈，应用层只做增量定制。〔证据：`README.md` 的 "an opinionated agent that runs out of the box"〕
- **可替换性作为约束**：有主张不等于锁死。按名替换中间件、自定义 backend、Profile 覆盖，让应用层在保留默认能力的同时获得控制权。〔证据：`graph.py` 的 `_apply_custom_middleware` 语义；PR #4251〕

**取舍与边界**：

- 默认栈越完整，应用越需要理解「自己落在栈的哪一段」；顺序敏感是代价（见 §2.4.3）。
- 有主张的默认值可能与个别应用的偏好冲突；替代方案是使用更底层的 `create_agent()` 或 LangGraph，而不是与 harness 对抗。

## 2.2 模块边界与依赖方向

```mermaid
flowchart LR
    G["graph.py<br/>create_deep_agent / DeepAgentState"]
    MW["middleware/<br/>filesystem · subagents · summarization<br/>skills · memory · async_subagents · rubric …"]
    BE["backends/<br/>StateBackend · FilesystemBackend · CompositeBackend<br/>StoreBackend · LocalShellBackend · Sandbox …"]
    PF["profiles/<br/>harness（运行时行为）· provider（模型构造）"]
    AUX["装配辅助<br/>_models.py · _tools.py · _excluded_middleware.py · _api/"]
    G --> MW
    G --> BE
    G --> PF
    G --> AUX
    MW --> BE
```

图 2-1　模块依赖地图（箭头 = 代码依赖，不是调用时序）

> 命名说明：G/MW/BE/PF/AUX 是本文为讨论方便起的代号，不是代码里的包名或公开 API。真实边界是 `graph.py`、`middleware/`、`backends/`、`profiles/` 四个目录/模块，加上一组 `_` 前缀的装配辅助。`middleware/` 内部同时住着公共中间件与私有支撑模块，`graph.py` 内部也不只有装配入口。

本节回答「每个部分负责什么、子项怎么实现、目标/代价/结果是什么、为什么这样分」。单次构造的逐段流程见 §2.3，运行期 hook 细节见 §2.4，各能力的完整机制见第三部分；本节只从模块边界角度做索引与取舍分析。

### 2.2.1 五个部分：职责、主功能与使用时机

| 部分 | 核心职责 | 主要功能 | 何时被使用 | 明确不负责 |
|---|---|---|---|---|
| **G** `graph.py` | 把参数装配成最终 agent graph | 解析模型与 Profile；补默认 backend；拼系统提示词；构建主/子代理中间件栈；合并用户中间件；应用排除；调用 `create_agent` 并加运行配置 | 每次调用 `create_deep_agent()` 一次；图构建完成后不再参与逐请求逻辑 | 不实现具体工具行为、不做文件存储、不实现 LangGraph 运行时 |
| **MW** `middleware/` | 在 agent loop 的 hook 上实现 harness 行为 | 文件工具与卸载；子代理；压缩；技能；记忆；异步子代理；rubric；请求收尾（缓存、内容兼容、工具排除、父通知） | 运行期每个模型请求、每次工具调用、agent 起止；子代理有独立栈 | 不决定文件存在哪、不负责图装配 |
| **BE** `backends/` | 提供文件与命令执行的统一能力 | `ls`/`read`/`write`/`edit`/`delete`/`glob`/`grep`、上传/下载；沙箱后端的 `execute` | 中间件/工具每次读写文件或执行命令；构造期被绑定到消费它的中间件 | 不注入提示词、不管理消息、不感知模型 |
| **PF** `profiles/` | 把 provider/模型差异从核心逻辑里剥离 | ProviderProfile 管模型构造 kwargs；HarnessProfile 管提示词、工具面、额外中间件、GP 子代理 | 模型解析与栈组装时读取；注册表首次访问时惰性加载 | 不逐请求执行；`extra_middleware` 最终变成 MW 的一部分 |
| **AUX** 装配辅助 | 为装配管线提供私有、无状态的小工具 | 模型解析/检视、工具描述改写、排除校验与覆盖审计、弃用告警适配 | 构造期；弃用兼容路径在导入/属性访问时 | 不参与运行时循环；不是用户扩展点 |

判断一个改动该放哪，先问三个问题：它是在决定「agent 长什么样」（G/PF/AUX），还是在每次请求或工具调用时做事（MW），还是只回答「文件/命令去哪」（BE）。三者分别对应构造期、运行期与能力层。

### 2.2.2 怎么读这张图

箭头表示**代码依赖**（import 或装配期调用），不是调用时序或数据流；`flowchart LR` 只是排版，左右不代表流向（执行时序见 §2.4.1，状态流动见 §2.5）。粒度是「目录/模块簇」，`…` 表示未穷举；无出边的 `BE`/`PF` 是底层能力，不反向依赖上层，避免依赖成环。

四条装配边（`G → MW / BE / PF / 辅助`）都来自 `graph.py` 的 import 与构造期调用：导入中间件、`StateBackend`/`BackendConsumer`、harness profiles 与私有辅助。唯一的运行时依赖边是 `MW → BE`：中间件经 backend 读写文件、执行命令。

三个易误读点：它不是调用图/时序图；`PF` 是合并简化（harness 直接 import，provider 经 `_models.resolve_model` 间接使用）；外部依赖 `langchain`/`langgraph` 未入图。另有一个边界渗透点：`graph.py` 直接 import 了 `middleware/_prompt_caching`、`middleware/_parent_notifier`、`middleware/_tool_exclusion` 等私有中间件，说明「五部分」是职责划分，不是严格的模块隔离。

### 2.2.3 G：`graph.py` —— 唯一装配点

**核心职责**：把调用者参数、默认值、Profile、backend、子代理和中间件组合成一个可以直接 `invoke()` 的 LangGraph 图；同时定义主图 state。它只做装配，不执行 agent loop。

| 子项 | 核心职责 | 设计与实现 | 目标 | 代价/边界 | 价值与结果 |
|---|---|---|---|---|---|
| `create_deep_agent()` | 装配入口 | 固定顺序：解析模型与 harness profile → 校验排除配置 → 应用工具描述覆盖 → 选 backend（默认 `StateBackend`）并绑定 `BackendConsumer` → 拼主提示词 → 处理声明式/编译/异步三类子代理（声明式建各自栈） → 补默认 general-purpose 子代理 → 组主栈 → 合并用户中间件并在前后各做一次排除 → 传播私有 state 键 → `create_agent()` → `.with_config(...)` | 让「最终 agent 长什么样」只需读一处 | 函数很长（带 `C901`/`PLR0915` 豁免）；顺序本身是隐式契约；新增能力通常要改这里 | 一次调用得到完整 harness；主代理、默认子代理与声明式子代理共享 backend 与权限继承规则，每个栈按自己的模型应用 Profile 与提示词规则 |
| `DeepAgentState` | 主图 state | `messages` 用 `DeltaChannel(_messages_delta_reducer, snapshot_frequency=50)` | 长会话 checkpoint 增长从 O(N²) 降到 O(N) | 依赖 LangGraph 的 delta channel 语义；快照频率是「重放成本 vs checkpoint 大小」的折中 | 长任务可持久化、可恢复；消息历史不随轮数平方膨胀 |
| 装配函数簇 | 把装配策略写成可复用的小函数 | `_apply_custom_middleware` 按 `.name` 原位替换，新条目插到 core 尾部之前，并对 `FilesystemMiddleware` 做权限一致性检查；`_bind_backend` 给 `BackendConsumer` 注入 backend；`_merge_fs_interrupt_on` 合并权限生成的 HITL 与用户配置；`_passed_skills_sources` 让自定义 SkillsMiddleware 占住技能槽；`_apply_profile_prompt` 统一 USER/BASE/SUFFIX；`private_state_field_names` 收集私有字段 | 把顺序、替换、权限合并变成显式且可测试的规则 | 规则靠名字与位置约定，读代码才知道；辅助函数是私有的 | 用户中间件可按名替换而不改变栈序；权限与 HITL 不打架；私有 state 不泄漏给子代理 |
| `_REQUIRED_MIDDLEWARE` | 必需脚手架清单 | 目前是 `FilesystemMiddleware` 与 `SubAgentMiddleware`；Profile 的 `excluded_middleware` 命中它们时抛 `ValueError` | 防止「排除一个中间件，核心能力静默消失」 | 无法通过排除去掉这两个；要改只能替换实现 | 文件工具/权限与 `task` 工具不会因排除而消失；Profile 配置错误尽早暴露 |
| `_build_default_model()` / `get_default_model()` | 无模型参数时的默认模型 | 懒导入 `ChatAnthropic(model_name="claude-sonnet-4-6")`；`model=None` 自 0.5.3 起弃用，1.0.0 移除 | 兼容零配置启动 | 硬编码 Anthropic 模型与依赖；弃用期需内部绕过双重告警 | 老代码仍能跑；新代码被引导显式传模型 |
| `.with_config(...)` | 运行配置 | `recursion_limit=9_999`；metadata 写 `ls_integration="deepagents"`、`lc_versions`、`lc_agent_name` | 长任务不被默认递归上限截断；trace 可识别 | 9_999 很高，可能掩盖失控循环与成本；代码未注释说明为何是 9_999 | 深度任务能跑完；观测侧能区分 deepagents 运行 |
| 模块级 `__getattr__` | 兼容旧导入 | `BASE_AGENT_PROMPT` 等旧属性经 `warn_deprecated` 转发 | 不破坏旧代码 | 增加模块级魔法；旧名字会一直留在 `__getattr__` | 升级路径平滑 |

**目标**：一个调用点决定整个 agent 的默认形态；默认模型、backend、子代理、提示词、权限、HITL 与 Profile 的应用顺序都在同一处可见。

**代价**：`graph.py` 体量很大，装配顺序是隐式契约，改一处可能影响主栈、GP 子代理与所有声明式子代理；默认模型仍是硬编码 Anthropic，处于弃用期。

**价值与结果**：调用者用一次 `create_deep_agent()` 就得到带文件、子代理、压缩、权限和请求收尾的完整 harness；主代理与默认/声明式子代理共享 backend 与权限继承规则，各栈按自己的模型应用 Profile 与提示词规则；用户中间件可以按名替换而不破坏栈序。

### 2.2.4 MW：`middleware/` —— 运行时行为层

**核心职责**：在模型请求前、工具调用前后、agent 起止等 hook 上实现「普通工具做不到」的行为。模块按能力划分，但会复用少量类型与工具函数（例如 `subagents.py` 复用 `filesystem.py` 的权限类型、`summarization.py` 的压缩引擎）；组合顺序由 `graph.py` 决定，不由模块自己决定。

| 模块 | 一句话职责 | 何时生效 |
|---|---|---|
| `filesystem.py` | 文件工具、路径权限、大结果卸载 | 每次装配；每次文件工具调用 |
| `subagents.py` | `task` 工具与嵌套子代理 | 有子代理时；每次 `task` 调用 |
| `summarization.py` | 自动压缩与 `compact_conversation` | 每次装配；token 达阈值或调用压缩工具 |
| `patch_tool_calls.py` | 修补悬空工具调用 | 每次 agent 启动 |
| `skills.py` | 技能发现、渐进披露与固定 | 传 `skills=` 或自定义 `SkillsMiddleware` 时 |
| `memory.py` | `AGENTS.md` 常驻记忆 | 传 `memory=` 时 |
| `async_subagents.py` | 远程异步子代理任务 | 子代理 spec 带 `graph_id` 时 |
| `rubric.py` | 按 rubric 自评与迭代 | 调用 state 带 `rubric` 时 |
| `_prompt_caching.py` | 按最终模型惰性启用缓存中间件 | 每次装配；按最终模型选择 |
| `unsupported_content.py` | 替换模型不接受的多模态块 | 每次模型请求 |
| `_tool_exclusion.py` | 从请求中剥离被排除的工具 | Profile 配 `excluded_tools` 时 |
| `_parent_notifier.py` | 异步子代理结束时唤醒父 agent | 每次装配；仅带父引用的异步运行生效 |

**A. 默认核心（默认装配进入主栈；`SubAgentMiddleware` 仅在存在子代理时加入）**

**`filesystem.py` —— 文件工具、权限与大结果卸载**
- **核心职责**：提供 `ls`、`read_file`、`write_file`、`edit_file`、`glob`、`grep`；后端支持沙箱时再提供 `execute`；在工具层执行路径权限；把超大工具结果卸载到文件系统。
- **设计与实现**：工具是 `BackendProtocol` 的封装；`FilesystemState.files` 用 `DeltaChannel(..., snapshot_frequency=50)`；`FilesystemPermission` 按声明顺序首条命中，支持 allow/deny/interrupt；符号链接按真实路径匹配；批量删除/glob 用 DOTGLOB 扩大检查范围；大结果经 `_message_eviction`/`_overflow_clip`/`_blob_offload` 写回后端并替换为预览。
- **目标**：给模型一个可读写、可分页、可搜索的「草稿纸」，同时让上下文不被单个大结果撑爆。
- **代价/边界**：权限只覆盖内置文件工具，`execute` 不受约束；权限不是可见性机制；`StateBackend` 下文件进 checkpoint；卸载增加一次后端写入与回读；模块本身很大。
- **价值与结果**：研究/编码类 agent 可以把中间产物落盘，再用 `read_file` 分段读回；单个大工具结果不会永久占满上下文；deny/interrupt 能在工具执行前生效。

**`subagents.py` —— `task` 工具与嵌套代理**
- **核心职责**：提供一个 `task` 工具，让主模型把多步、上下文密集或需要专门工具集的工作交给子代理；子代理返回干净摘要。
- **设计与实现**：`SubAgentMiddleware` 为每个声明式 spec 用 `create_agent` 编译嵌套图；默认模式只把任务说明传给子代理，隔离父上下文；fork 模式复用父消息与字节一致的 system prompt，任务说明随 `task` 消息传入；嵌套栈包含 Filesystem/Summarization/Patch/Profile/Skills/缓存/ModelRefusal 等；权限、工具与 `interrupt_on` 默认继承父级，可被子代理覆盖；`_ForkTaskToolMiddleware` 处理 fork 的专用逻辑。
- **目标**：把上下文密集的工作移出主对话，同时保持主代理的上下文干净。
- **代价/边界**：额外模型调用、token 与延迟；摘要有损；fork 复用前缀缓存但可能带着过期上下文；要同时调试主栈与子栈；子代理数量与工具面会增加成本。
- **价值与结果**：主上下文不被子任务细节污染；可做领域专精与并行 fan-out；子代理可以有自己的模型、工具、权限和 HITL。

**`summarization.py` —— 上下文压缩**
- **核心职责**：token 用量超过阈值时自动压缩历史；提供 `compact_conversation` 工具让 agent 或人工审批主动触发；把完整历史卸载到后端。
- **设计与实现**：`create_summarization_middleware` 按模型选默认参数；`_DeepAgentsSummarizationMiddleware` 计 token、触发 LLM 摘要、把历史写到 `/conversation_history/{session_id}.md`，默认保留最近 20 条消息；`SummarizationToolMiddleware` 暴露压缩工具；同时处理 context overflow 异常与媒体块改写。
- **目标**：让长任务穿过有限上下文窗口，同时不不可逆地丢掉历史。
- **代价/边界**：额外 LLM 调用与延迟；摘要本身有损；卸载依赖 backend；token 计数随模型而异；触发阈值需要调。
- **价值与结果**：对话可以继续；完整历史仍可从文件读回；四条设计理由见 §3.1.2。

**`patch_tool_calls.py` —— 悬空调用修补**
- **核心职责**：`before_agent` 扫描历史中「有 tool call、没有对应 ToolMessage」的 AI 消息，补一条合成错误结果。
- **设计与实现**：只实现 `before_agent`；同时处理 `tool_calls` 与 `invalid_tool_calls`；没有悬空调用时直接返回。
- **目标**：让消息历史在中断、崩溃或工具异常后仍然是 provider 可接受的结构。
- **代价/边界**：合成消息可能掩盖根因；只在 agent 启动时运行，不处理运行中的异常。
- **价值与结果**：HITL 中断或崩溃后可恢复；减少 provider 因未应答 tool call 报错。

**B. 条件能力（由参数或调用 state 启用）**

**`skills.py` —— 技能与渐进披露**
- **核心职责**：从 backend 的多个来源加载 `SKILL.md`，把技能索引注入系统提示词；只有模型需要时才展开完整技能内容。
- **设计与实现**：来源按顺序加载、同名后者覆盖前者；解析 YAML frontmatter 并校验；`SkillsState.skills_metadata` 按线程缓存，设为 `None` 触发重载；`pinned_skills` 可把指定技能正文作为独立 `HumanMessage` 固定进对话；`_tool_disclosure`/`_skill_tools` 负责按需披露技能附带的工具。
- **目标**：让大量可复用流程按需进入上下文，而不是一次性占满提示词。
- **代价/边界**：额外文件读取；缓存需要显式失效；frontmatter 写错会报错；工具披露增加请求变换复杂度。
- **价值与结果**：技能库可以分层覆盖（base → user → project → team）；只在需要时付 token；固定技能让「用户点名」的场景确定生效。

**`memory.py` —— 常驻记忆**
- **核心职责**：加载 `AGENTS.md` 等来源，按顺序拼接后常驻系统提示词。
- **设计与实现**：只通过 backend 读取；`MemoryState.memory_contents` 以私有字段保存已加载内容；`add_cache_control=True` 时在 Anthropic 模型上给系统消息最后一个块加 `cache_control`，形成第二个缓存断点。
- **目标**：把项目/用户约定变成每轮都在的上下文。
- **代价/边界**：常驻内容每轮都花 token；记忆会过期；内容变化会使缓存前缀失效；没有自动整理机制。
- **价值与结果**：agent 稳定遵循项目规范；第二个缓存断点让记忆块边界在轮次间尽量复用。

**`async_subagents.py` —— 远程异步子代理**
- **核心职责**：在远端 Agent Protocol 服务上启动后台任务，并提供启动、查询、更新、取消、列表等工具。
- **设计与实现**：用 LangGraph SDK 调远端；任务 ID 持久化在 `async_tasks` state，能穿过压缩/卸载；`_parent_notifier` 在任务结束时唤醒父 agent；标记为 Beta，通知能力依赖 `ainvoke` 与部署形态。
- **目标**：把长时远端工作变成非阻塞委派。
- **代价/边界**：依赖远端部署；Beta；状态最终一致；`invoke` 下只有工具可用、没有完成通知；多一层基础设施。
- **价值与结果**：主 agent 可以继续工作；任务状态不因上下文压缩丢失；父 agent 空闲时能被完成事件唤醒。

**`rubric.py` —— 按 rubric 自评**
- **核心职责**：当模型即将结束时，用独立 grader 子代理按 rubric 评估对话；不满足则把反馈注入，继续迭代。
- **设计与实现**：没有 `rubric` 时 `before_agent`/`after_agent` 都直接返回，因此可无条件挂载；`GraderResponse` 给出 satisfied/needs_revision/failed；`max_iterations` 限制循环；非满足终止通过 `_rubric_status`、`on_evaluation` 或流事件观察。
- **目标**：把「什么叫完成」显式化，并让 agent 在交付前自我修正。
- **代价/边界**：额外 grader 调用与延迟；grader 可能判错；非满足终止不会改写最后一条 AI 消息，调用方必须自己检查状态；实现复杂。
- **价值与结果**：评估和关键任务可以用显式标准提高质量；不传 rubric 时零开销。

**C. 请求收尾与异步通知（构造期按条件追加，运行期执行）**

**`_prompt_caching.py` —— 惰性启用缓存**
- **核心职责**：按最终模型惰性启用 Anthropic 的 prompt caching；装了 `langchain-aws`/`langchain-fireworks` 时再启用对应实现。
- **设计与实现**：`_LazyAnthropicPromptCachingMiddleware` 在第一次 Anthropic 请求时才 import `langchain_anthropic`，避免非 Anthropic 用户付 SDK 导入成本；Bedrock/Fireworks 用 `unsupported_model_behavior="ignore"`。
- **目标**：降低重复前缀的延迟与成本，同时不拖慢非 Anthropic 路径。
- **代价/边界**：provider 专属；缓存命中依赖提示词顺序稳定；延迟代理多一层间接。
- **价值与结果**：系统提示词与历史前缀可复用；非 Anthropic 模型导入更快。

**`unsupported_content.py` —— 不支持内容替换**
- **核心职责**：按 `model.profile` 判断图片/音频/视频/文件块是否受支持，不支持就替换为文本提示。
- **设计与实现**：每个模型请求检查一次；线程里保留原始内容，只改请求视图；放在栈尾，确保看到最终模型。
- **目标**：一个不受支持的多模态块不要把整个线程永久毒化。
- **代价/边界**：模型看到的是占位文本，不是原内容；依赖 `model.profile` 准确；位置必须在最后。
- **价值与结果**：切换模型后旧线程仍可用；不支持的内容不会导致后续请求连续失败。

**`_tool_exclusion.py` —— 工具排除**
- **核心职责**：在请求发出前按 Profile 的 `excluded_tools` 剥离工具。
- **设计与实现**：放在所有注入工具的中间件之后，保证用户工具与中间件注入的工具都能被过滤；同时拦截被排除工具的调用。
- **目标**：让 Profile 能缩小模型可见工具面。
- **代价/边界**：不是安全边界；依赖位置正确；排除后模型可能仍知道工具存在。
- **价值与结果**：小模型/特定 provider 的工具面更干净；Profile 的工具策略统一生效。

**`_parent_notifier.py` —— 父 agent 通知**
- **核心职责**：异步子代理运行结束时，唤醒启动它的父 agent。
- **设计与实现**：每个 deep agent 都挂载；只有运行携带父引用且不是嵌套运行时才动作；通过 `_notify_parent` 发任务事件。
- **目标**：让异步委派形成闭环，父 agent 不必轮询。
- **代价/边界**：依赖部署形态与父引用；Beta；只在异步路径生效。
- **价值与结果**：父 agent 空闲时也能收到完成/失败/等待用户事件。

**D. 内部支撑（不单独出现在公共栈里）**

| 模块 | 核心职责 | 设计与实现 | 目标 | 代价/边界 | 价值 |
|---|---|---|---|---|---|
| `_fs_interrupt.py` | 把文件权限映射成 HITL 中断配置 | 为精确路径、批量删除、glob 构造不同 predicate | 让权限规则直接生成人工审批 | predicate 组合多，需与文件工具的参数形态保持一致 | 权限规则能直接驱动人工审批 |
| `_message_eviction.py` / `_overflow_clip.py` / `_blob_offload.py` | 大结果/二进制/溢出尾部的卸载与裁剪 | 生成预览、写回 backend、必要时回读；二进制用摘要引用 | 单个结果不撑爆上下文，原文仍可回读 | 多一次后端写入与回读；二进制只剩摘要引用 | 上下文不被单个结果撑爆 |
| `_tool_disclosure.py` / `_skill_tools.py` | 技能工具的按需披露 | 解析技能读取记录、规划披露、按 provider 生成工具块 | 技能工具按需出现，而不是一次性全量暴露 | 依赖技能读取记录与 provider 差异，请求变换更复杂 | 技能工具不必一次性全量暴露 |
| `_state.py` | 识别私有 state 字段 | 通过 `PrivateStateAttr` 标记收集字段名 | 子代理不继承父级私有字段 | 靠标记约定，新增私有字段必须记得标注 | 私有字段不泄漏给子代理 |
| `_video.py` | 视频帧提取 | 用 PyAV 按时间窗采样并编码为图片块 | `read_file` 能读取视频内容 | 依赖 PyAV；抽帧有 CPU 与内存成本 | `read_file` 能读视频 |
| `_utils.py` / `permissions.py` | 系统消息拼接、Anthropic 判定、兼容导出 | 小函数与 re-export | 复用判定逻辑，保持旧导入可用 | 兼容 re-export 会长期保留 | 减少重复；旧导入不破 |

**MW 的目标/代价/价值**：目标是把所有「必须在模型请求前后发生」的行为做成可组合、可替换的单元；代价是模块多、hook 顺序敏感、每个请求都有额外变换，调试子代理时要同时看多层栈；价值是一项能力一个模块，用户可以按名替换、按 Profile 排除（必需脚手架除外），而不用重建整个 harness。

### 2.2.5 BE：`backends/` —— 文件与执行能力层

**核心职责**：回答「文件存在哪、能不能执行命令」，并把这件事抽象成 `BackendProtocol`。它不感知模型、消息或提示词；middleware 通过它读写文件，工具通过它执行命令。

| 后端/协议 | 核心职责 | 设计与实现 | 目标 | 代价/边界 | 价值与结果 |
|---|---|---|---|---|---|
| `protocol.py` | 统一文件与执行契约 | `BackendProtocol` 定义 `ls`/`read`/`grep`/`glob`/`write`/`edit`/`delete`/`upload_files`/`download_files` 及异步版本；`SandboxBackendProtocol` 追加 `execute`/`aexecute` 与 `id`；`BackendConsumer` 让中间件在装配期接收 backend | 让上层不关心存储位置 | 接口面宽；每个实现要处理结果对象与错误；能力差异要靠探测 | 换 backend 不改 middleware；可用内存/磁盘/Store/沙箱实现同一套工具 |
| `StateBackend` | 把文件存在 LangGraph state | 通过 `CONFIG_KEY_READ`/`CONFIG_KEY_SEND` 读写 `files` 通道；随 checkpoint 持久化 | 零基础设施的默认后端 | 仅线程内有效；文件进 checkpoint；不能执行 | 默认无需额外基础设施；文件随线程隔离，适合 Web/多租户；与 checkpoint 天然配合 |
| `FilesystemBackend` | 直接读写真实文件系统 | `root_dir` + `virtual_mode`；默认虚拟根阻止 `..`/`~` 逃逸；`virtual_mode=False` 时无此保护；grep 优先 ripgrep | 本地 CLI/编码 agent | 可读敏感文件、修改不可逆；平台差异；不是沙箱 | 编码 agent 能直接改仓库；grep/glob 快 |
| `StoreBackend` | 把文件存在 LangGraph `BaseStore` | 调用方提供 namespace 工厂；禁止通配符；跨线程持久化 | 长期记忆/跨会话文件 | 需要 store；namespace 设计有成本；延迟高于内存 | 文件可跨线程、跨会话复用；按用户/助手隔离 |
| `CompositeBackend` | 按路径前缀路由到不同后端 | 最长前缀优先；未命中走 `default`；`execute` 只委托 default；grep/glob 做路由重映射与合并 | 混合临时与持久存储 | 路由与路径重映射有边界情况；执行不能按路径路由 | `/memories/` 持久、其余临时；一个逻辑文件系统 |
| `LocalShellBackend` | 本地文件系统 + 无限制 shell | 继承 `FilesystemBackend`，实现 `SandboxBackendProtocol`；子进程、超时、进程组清理；无隔离 | 本地自动化/编码 | 任意命令执行、无资源限制；不适合生产/多租户 | 开发机与 CI 上能跑真实命令 |
| `BaseSandbox` | 用 `execute` 实现文件操作的沙箱基类 | 文件列表/grep/glob 走 shell；读用服务端脚本分页；写走上传；编辑小载荷用脚本、大载荷用临时文件；子类只需实现 `execute`/上传/下载/`id` | 降低新沙箱接入成本 | 依赖 shell/coreutils；命令拼接与编码有边界；不降低 `execute` 的信任边界 | 新沙箱 provider 只需四个方法；文件工具自动可用 |
| `LangSmithSandbox` | 包装 LangSmith Sandbox | 默认 30 分钟超时；支持异步；开启 capture-at-source 卸载 | 托管沙箱 | 依赖厂商与网络；有成本/超时 | 生产隔离环境的低代码接入 |
| `ContextHubBackend` | 把文件存在 LangSmith Hub agent repo | 拉取树快照、变更队列、后台 worker 提交；已导出但 `create_deep_agent()` 不会自动选它 | Hub 侧持久化 | 未接入默认装配；远端同步与冲突语义；依赖 LangSmith Hub | 文件可作为可版本化 repo 管理 |

**BE 的目标/代价/价值**：目标是把「存储位置」和「是否有 shell」从 agent 行为里剥离；代价是协议面宽、不同后端能力不一致（没有 `execute` 时工具会被移除）、安全责任落在后端选择上；价值是同一套文件工具可以跑在内存、磁盘、Store、Composite 和沙箱上，调用者按部署环境换后端即可。

### 2.2.6 PF：`profiles/` —— 模型与 harness 适配层

**核心职责**：把「某个 provider/模型需要特殊对待」的知识从 `graph.py` 与中间件里剥离，分成两个正交阶段：模型构造（ProviderProfile）与运行形态（HarnessProfile）。

| 子项 | 核心职责 | 设计与实现 | 目标 | 代价/边界 | 价值与结果 |
|---|---|---|---|---|---|
| `ProviderProfile` | 控制 `init_chat_model` 如何构造客户端 | `init_kwargs` 静态 kwargs、`init_kwargs_factory` 运行时派生 kwargs、`pre_init` 预检查；frozen dataclass + 防御性拷贝；按 `provider` 或 `provider:model` 注册；重复注册按 key 合并、`pre_init` 链式执行 | 把 provider 怪癖收敛到构造期 | 只影响模型构造；kwargs 对上层不透明；factory 可能依赖环境变量 | OpenAI Responses 默认、OpenRouter 版本/归因、NVIDIA 归因头都由 profile 完成 |
| `HarnessProfile` | 控制模型构造完成后的 agent 形态 | 字段包括 base/suffix 提示词、工具描述覆盖、`excluded_tools`、`excluded_middleware`、`extra_middleware`、GP 子代理配置；同样是 frozen；合并时单值覆盖、映射逐 key、集合取并、中间件按类型替换 | 让模型差异表现为声明式配置 | Beta；合并语义多；`excluded_middleware` 必须命中否则报错；`extra_middleware` 可注入任意中间件，使 PF 能改变运行时行为 | Claude/Codex/Nemotron 的开箱行为、工具面与额外中间件都由此驱动 |
| `HarnessProfileConfig` | 提供可序列化的 Profile 子集 | 只含字符串/布尔/列表/嵌套 dict；可从 YAML/JSON 构造；运行时字段（如 `extra_middleware`）不在其中 | 让运维用配置文件调 harness | 类路径形式的 `excluded_middleware` 尚未支持，只能按名字 | 不写代码也能调提示词、工具面和排除项 |
| 注册表与惰性加载 | 管理 provider/harness 两个键控注册表 | `_builtin_profiles.py` 首次访问时注册内置 profile，再通过 `importlib.metadata` 加载第三方 entry points；内置先注册，第三方按同一 key 叠加；线程条件变量保证只引导一次 | 导入便宜、默认确定、可插件化 | 全局注册表状态；插件失败只告警；测试需处理引导标志 | 第三方包可发布 profile；内置 profile 不依赖 dist-info 元数据 |
| `_keys.py` / `provider/` / `harness/` | 键校验与内置实现目录 | 只把第一个冒号当分隔符，模型 ID 内部可再含冒号；provider 不能为空；内置 provider 三个、内置 harness 五个模块 | 统一键语义，避免两个注册表各写一套 | 键写错只能到注册/查找时才暴露 | `ollama:glm-5.2:cloud` 这类模型 ID 可用；Bedrock ARN 不被误切 |

**内置 Profile 一览**

| 键 | 阶段 | 配置内容 |
|---|---|---|
| `openai` | Provider | 默认 `use_responses_api=True` |
| `openrouter` | Provider | 检查 `langchain-openrouter>=0.2.0`；注入 app attribution；默认忽略 Azure 上游（可用 `DEEPAGENTS_OPENROUTER_ALLOW_AZURE` 恢复） |
| `nvidia` | Provider | 注入 `X-BILLING-INVOKE-ORIGIN: DeepAgents` |
| `anthropic:claude-sonnet-4-6` | Harness | 通用 Claude 后缀：并行工具、先调查后回答、工具结果反思 |
| `anthropic:claude-haiku-4-5` | Harness | 同上；模块作为审计锚点，无模型专属内容 |
| `anthropic:claude-opus-4-7` | Harness | 通用后缀 + 鼓励使用工具与子代理的模型专属段落 |
| `openai:gpt-5.1-codex` / `5.2` / `5.3` | Harness | Codex 行为后缀 + `TodoListMiddleware`（`write_todos`） |
| `NVIDIA:nvidia/nemotron-3-ultra-550b-a55b` 等 7 个 spec（NVIDIA/Fireworks/OpenRouter/Nebius/Together） | Harness | 12 个补偿中间件（工具调用修复、重试、消息兼容、文本工具调用解析等）+ `read_file` 描述覆盖 |

**PF 的目标/代价/价值**：目标是把「模型差异」变成可注册、可合并、可序列化的数据，而不是散落在 `graph.py` 里的 `if provider == ...`；代价是两个注册表、两套键、复杂的合并规则，以及 Profile 能注入任意中间件、反过来模糊 PF/MW 边界；价值是新增 provider 或模型调优不必改核心装配代码，第三方也能以插件方式参与。

### 2.2.7 AUX：装配辅助模块

`_` 前缀的模块是**私有、无状态、装配期**的辅助，不参与运行时循环，也不面向用户。旧版文档曾把它们统称为「AUX」，即 auxiliary（辅助）；它不是代码里的正式术语。

| 模块 | 核心职责 | 设计与实现 | 目标 | 代价/边界 | 价值与结果 |
|---|---|---|---|---|---|
| `_models.py` | 模型字符串 ↔ 实例的解析与检视 | `resolve_model` 调 `init_chat_model` 并叠加 `apply_provider_profile`；`get_model_identifier`/`get_model_provider` 兼容不同字段名与 `_get_ls_params`；provider 别名归一化；Bedrock 识别；`model_matches_spec` 判断模型实例是否已匹配给定 spec（供运行时换模型等场景） | 让 Profile 匹配与模型检视跨 provider 一致 | 自定义集成的 `_get_ls_params` 可能缺失；别名表需维护；标识符本身有歧义 | Provider/Harness Profile 能在不同 provider 上正确命中；Bedrock 特例集中处理 |
| `_tools.py` | 工具描述覆盖的安全改写 | `_apply_tool_description_overrides` 对 dict 与 `BaseTool` 做 copy-on-write；普通 callable 原样返回 | 应用 Profile 覆盖但不改调用者对象 | 不能改普通 callable 的描述；复制后对象身份变化 | 工具描述可定制且无副作用 |
| `_excluded_middleware.py` | Profile 排除中间件的校验/应用/审计 | `_validate_excluded_middleware_config` 拒绝排除必需脚手架；`_apply_excluded_middleware` 类精确匹配/名字精确匹配，支持懒加载代理的 `excluded_as`；同名多类冲突报错；`_verify_excluded_middleware_coverage` 跨主栈与 GP 栈确认每个条目至少命中一次 | 让排除配置失败时大声报错，而不是静默降级 | 名字匹配有歧义；跨栈聚合增加理解成本；必需/私有名字被拒绝 | 拼写错误、过期 Profile、误排核心中间件都会在装配期暴露 |
| `_api/deprecation.py` | `langchain_core` 私有弃用 API 的适配层 | 重导出 `deprecated`/`warn_deprecated` 等；`warn_deprecated` 调整 stacklevel；`reset_deprecation_dedupe` 供测试重置闭包标志 | 上游改名/移动时只改一个文件 | 依赖上游私有 API；去重标志是进程级 | 弃用告警的归属与去重行为稳定；测试可重复 |

**为什么私有**：这些模块没有运行时生命周期，也没有公共稳定性承诺；外部代码若依赖它们，重命名或重构就会变成破坏性变更。把它们留在 `_` 前缀下，等于明确「这是装配实现细节」。

### 2.2.8 为什么是这五个部分，而不是别的设计

先说明：代码库没有一篇「五部分」边界设计文档；下面的判据是从依赖方向、模块生命周期和扩展契约反推的分析，不是作者原话。

**切分判据**

| 判据 | G | MW | BE | PF | AUX |
|---|---|---|---|---|---|
| 生命周期 | 构造期一次 | 每次请求/工具调用 | 每次文件/命令操作 | 构造期 + 注册表首次访问 | 构造期 |
| 依赖方向 | 依赖所有部分 | 依赖 BE | 不依赖上层 | 被 G 读取 | 被 G 调用 |
| 变更轴 | 装配顺序与默认值 | 能力行为 | 存储与执行 | provider/模型差异 | 管道细节 |
| 扩展契约 | 公共入口 | 公共中间件 | 公共后端 | Beta 公共 API | 私有 |

**为什么不是其他切法**

| 替代设计 | 看似好处 | 实际代价 | 为什么没采用 |
|---|---|---|---|
| 全部塞进 `graph.py` | 少一层 | `AgentMiddleware` 协议要求独立类；子代理要复用同一套能力；用户要能按名替换；无法独立测试 | 装配与运行时行为的生命周期不同，混在一起会让 `graph.py` 不可维护 |
| MW 与 BE 合并 | 少一个目录 | backend 被 filesystem/skills/memory/summarization 共同消费；backend 是被动能力，middleware 是主动 hook；backend 可在没有模型的情况下测试 | 两者复用面与依赖方向不同；合并会让每个中间件自带存储实现 |
| PF 并入 G | 少一个概念 | 注册表、惰性加载、YAML 子集、第三方 entry point 都会挤进 `graph.py`；provider 构造与 harness 运行两个阶段被混在一起 | PF 的变更轴是「模型差异」，不是「装配顺序」 |
| AUX 公共化或内联 | 少几个私有模块 | 公共化会产生稳定性承诺与外部耦合；内联会让 `graph.py` 更大、职责更杂 | 它们只在装配期使用，没有运行时生命周期 |
| 按功能域切（文件/子代理/技能/记忆） | 直观 | 每个功能域都依赖 backend、state、Profile；无法表达「谁依赖谁」；Profile 与 backend 无处安放 | 功能域是 MW 内部的二级切分，不是顶层依赖边界 |
| 按 runtime/engine 切 | 符合常见分层直觉 | Deep Agents 不拥有运行时；真正的差异在「装配层」，不在执行引擎 | 会重复 LangGraph 的概念，并误导读者以为这里有一个新 runtime |

**这套划分的代价**

- **多一层间接**：同一个 agent 的概念要跨五个部分理解；新人先要知道「改行为去 MW、改存储去 BE、改模型差异去 PF」。
- **`graph.py` 仍然很大**：单一装配点是刻意选择，不是偶然；它把复杂度集中到一处，换取可审计性。
- **边界会渗透**：权限在 `filesystem.py` 里，工具排除由 PF 驱动却由 MW 执行，prompt caching 在 MW 里知道 provider；Profile 还能注入任意 `extra_middleware`，反过来模糊 PF/MW。
- **私有与 Beta 面**：AUX 没有稳定性承诺，PF 是 Beta；`BackendProtocol` 接口面宽，后端实现要跟随演进。
- **「五部分」不是代码强制**：`middleware/` 里公共与私有模块混住，`graph.py` 里既有入口也有 `_apply_*` 辅助；它是文档的职责切分，不是包边界检查。

**这套划分换来的结果**

- **一个装配点**：默认值、栈序、提示词、权限与 Profile 的应用顺序可在一处审计。
- **能力可替换**：换 backend 不改中间件；换中间件可按名替换；换模型差异可注册 Profile。
- **失败可隔离**：必需脚手架不能排除；排除项不命中会报错；不支持的内容会被替换；没有 `execute` 的后端会自动隐藏执行工具。
- **可扩展**：第三方可以发布 Provider/Harness Profile 插件，也可以实现自己的 backend 或 middleware，而不必 fork 核心装配代码。

## 2.3 构造：create_deep_agent 装配管线

### 2.3.1 六步装配

```mermaid
flowchart TD
    S(["create_deep_agent"]) --> R["1 · 解析模型与 Harness Profile<br/>resolve_model → _harness_profile_for_model"]
    R --> B["2 · 解析 backend<br/>默认 StateBackend"]
    B --> P["3 · 组装系统提示词<br/>USER → BASE → SUFFIX"]
    P --> SA["4 · 构建子代理<br/>默认 general-purpose + 调用方声明"]
    SA --> ST["5 · 组装主栈<br/>core → caller → tail → 排除"]
    ST --> CA["6 · create_agent(...) → .with_config(recursion_limit=9999)"]
    CA --> E(["CompiledStateGraph"])
```

图 2-2　`create_deep_agent` 的装配六步

1. **模型 + Profile**：`model=None` 走已废弃的默认路径（`_build_default_model()`，`claude-sonnet-4-6`，自 `0.5.3` 起弃用、`1.0.0` 移除）；否则 `resolve_model(model)`。随后用 `_harness_profile_for_model` 命中 Profile，并校验 Profile 不变量。
2. **后端**：未传入时默认 `StateBackend()`。内置中间件在**构造时**直接收到 `backend=`；`_bind_backend` 只对调用方自定义、实现 `BackendConsumer.bind_backend` 的中间件做注入。
3. **系统提示词**：装配规则为 `USER → BASE → SUFFIX`（`_apply_profile_prompt`）：`USER` 是调用方的 `system_prompt`，`BASE` 仅当 Profile 定义 `base_system_prompt` 时非空，`SUFFIX` 是 Profile 的 `system_prompt_suffix`。传 `SystemMessage` 时会保留其 `cache_control` 标记。
4. **子代理**：先处理调用方 `subagents`，再按需自动注入 `general-purpose`（`SubAgentMiddleware` 的默认逻辑），除非 Profile 显式关闭或调用方已提供同名子代理。
5. **主中间件栈**：按 core → caller → tail 组装，并在拼接用户中间件前后各做一次 Profile 排除（详见 §2.4.3、§2.6.2）。
6. **委托 LangChain**：`create_agent(...)`；`state_schema` 缺省为 `DeepAgentState`；`.with_config` 设置 `recursion_limit=9_999` 与 `ls_integration: "deepagents"` 等元数据。

**为什么是这个顺序**：后续步骤依赖前面步骤的产物——Profile 依赖已解析的模型；backend 决定文件/执行能力；提示词依赖 Profile；子代理需要 backend；中间件栈需要模型、backend、子代理与 Profile 都就绪。顺序不是约定，而是数据依赖的直接反映。〔依据：`create_deep_agent()` 内的调用顺序与变量依赖〕

### 2.3.2 公共参数与默认值

| 参数 | 默认 | 作用 |
|---|---|---|
| `model` | `None`（已弃用的默认路径） | `BaseChatModel` 或 `provider:model` 字符串 |
| `tools` | `None` | 追加工具；只能增，不能减内置工具 |
| `system_prompt` | `None` | 调用方指令（`USER`） |
| `middleware` | `()` | 按名替换/插入的调用方中间件 |
| `subagents` | `None` | 声明式 / 预编译 / 异步子代理 |
| `skills` | `None` | 技能源路径 |
| `memory` | `None` | `AGENTS.md` 记忆文件路径 |
| `permissions` | `None` | 文件系统权限规则 |
| `backend` | `None`（→ `StateBackend`） | 文件/执行后端 |
| `interrupt_on` | `None` | 工具级人工中断配置 |
| `response_format` | `None` | 结构化输出 |
| `state_schema` | `None`（→ `DeepAgentState`） | 图级自定义状态 |
| `context_schema` | `None` | 运行期不可变上下文 |
| `checkpointer` / `store` / `cache` | `None` | 透传给 LangGraph/LangChain |
| `debug` / `name` | `False` / `None` | 透传 |

### 2.3.3 构造期的设计选择

- **`tools` 只增不减**：调用方工具与中间件注入的工具合并；要收窄模型可见面，应使用 `excluded_tools` 或后端能力过滤，而不是从 `tools` 里「减」。〔证据：`create_deep_agent()` 的 `tools` 文档串；`_ToolExclusionMiddleware` 的职责〕
- **`state_schema` 会与中间件 schema 合并**：图级 schema 与各中间件声明的 `state_schema` 合并后再交给 `create_agent`；私有键会被收集并从子代理状态交换中排除。设计规则是「状态只对某个中间件有意义时，用该中间件自有 schema；需要跨工具/中间件共享时才用图级 schema」。〔证据：`graph.py` 的 `state_schemas` 合并与 `private_state_field_names`；§2.5.3〕
- **两个默认值没有解释性注释**：默认 `StateBackend` 与 `recursion_limit=9_999` 在代码中只有行为、没有理由注释；本文不补写动机，将其作为事实列入 §5.2。〔事实：代码无解释性注释〕

## 2.4 执行：agent loop 与中间件介入

### 2.4.1 一次 turn 的时序

```mermaid
sequenceDiagram
    autonumber
    participant U as 调用方
    participant G as LangGraph
    participant MW as Middleware 链
    participant M as 模型
    participant T as 工具 / 后端

    U->>G: invoke(state)
    G->>MW: before_agent（加载 skills / memory）
    loop 每个 turn
        G->>MW: before_model
        MW->>MW: wrap_model_call（外 → 内嵌套）
        MW->>M: 过滤后的请求（提示词 + 工具可见性）
        M-->>MW: 响应 / tool_calls
        alt 存在 tool_calls
            MW->>MW: wrap_tool_call（权限判定 / 中断 / 结果驱逐）
            MW->>T: 执行内置工具
            T-->>MW: 结果
        end
        G->>MW: after_model
    end
    G->>MW: after_agent
    G-->>U: 最终状态
```

图 2-3　agent loop 与中间件介入点

要点：`wrap_model_call` 是请求级拦截（过滤工具、注入提示词、裁剪/摘要消息），普通 `tools=` 回调无法做这些；`wrap_tool_call` 负责执行期策略（权限、驱逐、中断）。详细论证见 §2.4.2。

### 2.4.2 为什么是中间件而不是普通工具

这是整个 harness 最重要的设计决策，完整论证放在这里，其他章节只引用结论。

**问题**：普通工具函数只能在模型「决定调用」之后运行。但很多 harness 行为需要发生在请求发出**之前**：过滤模型不该看到的工具、把技能/记忆说明注入系统提示、在上下文将满时压缩历史、维护跨轮状态。这些都无法用工具回调表达。

**设计**：中间件继承 LangChain 的 `AgentMiddleware`，覆写生命周期 hook（尤其是 `wrap_model_call()`），从而在每次模型请求前后介入。

**为什么这样设计**：middleware 能在请求期做四类普通工具做不到的事——动态过滤工具（如 backend 不支持时移除 `execute`）、注入系统提示（记忆/技能说明）、变换消息（压缩/截断）、维护跨轮状态（如压缩事件）。〔证据：`middleware/__init__.py` 的 "Why middleware instead of plain tools?" 段落——"A plain tool function ... is only invoked by the LLM, not before the LLM call."〕两条路径的分工：SDK 中间件面向所有消费者、需要请求期介入的行为；普通 `tools=[]` 适合无状态、单消费者的小功能。两者最终合并到同一个工具面。

**取舍与边界**：中间件带来看似无限的扩展性，但**顺序敏感**——列表次序决定嵌套次序与最终请求形态（§2.4.3）。自定义中间件必须理解自己落在 core 之后、tail 之前的哪一段。

### 2.4.3 默认栈与顺序语义

主 agent 的组装顺序如下。**顺序本身就是语义**，不能随意重排。

```mermaid
flowchart TD
    subgraph Core["Core scaffolding"]
        F["FilesystemMiddleware（必需）"]
        S["SubAgentMiddleware（有同步子代理时）"]
        PN["_ParentNotifierMiddleware"]
        SUM["SummarizationMiddleware"]
        PTC["PatchToolCallsMiddleware"]
        AS["AsyncSubAgentMiddleware（有异步子代理时）"]
    end
    U["调用方 middleware<br/>按名替换 / 插入 core 之后、tail 之前"]
    subgraph Tail["Tail（依赖最终提示词与工具面）"]
        PE["profile extra_middleware"]
        SK["SkillsMiddleware（skills 时）"]
        PC["Prompt Caching（Anthropic/Bedrock/Fireworks）"]
        MEM["MemoryMiddleware（memory 时）"]
        HITL["HumanInTheLoopMiddleware（interrupt 时）"]
        UC["UnsupportedContentMiddleware"]
        MR["ModelRefusalMiddleware"]
        TE["_ToolExclusionMiddleware（excluded_tools 时）"]
    end
    F --> S --> PN --> SUM --> PTC --> AS --> U --> PE --> SK --> PC --> MEM --> HITL --> UC --> MR --> TE
```

图 2-4　主中间件栈的默认顺序

三段式心智模型：**Core scaffolding** 建立长任务智能体的基本能力（文件、委派、压缩、请求修补）；**Caller middleware** 是应用层增量定制，落在 core 之后、tail 之前，同名项原位替换；**Tail** 是依赖最终提示词与工具面的收尾行为（技能披露、缓存、记忆、审批、内容兼容、拒答、工具排除）。

约束与理由（完整论证在各功能节，这里只给结论与指针）：

| 位置约束 | 原因 | 详见 |
|---|---|---|
| `SkillsMiddleware` 在 user/profile 之后 | 技能工具披露要看到压缩后的对话与实际调用的模型 | §3.3 |
| `MemoryMiddleware` 在 prompt caching 之后 | 记忆更新会改系统提示；放后面避免破坏缓存前缀 | §3.4 |
| `ModelRefusalMiddleware` 在尾部 | 让调用方 `ModelFallbackMiddleware` 先接住拒答 | §3.5.3 |
| `_ToolExclusionMiddleware` 最后 | 最后剥离工具名，自定义 `wrap_model_call` 无法恢复被排除的工具 | §3.6.3 |
| `HumanInTheLoopMiddleware` 由 `interrupt` 装配 | 权限规则中的 `interrupt` 与 `interrupt_on` 合并，用户条目优先 | §3.6.2、§4.6 |

为什么顺序能决定语义：`wrap_model_call` 的列表次序是外→内嵌套，靠前的中间件先看到请求、最后看到响应；`wrap_tool_call` 同理。最后执行的中间件对请求形态有最终决定权——这正是工具排除必须放在最后的原因。〔证据：`graph.py` 的栈构建注释；openwiki `architecture/middleware-stack.md` 的 "effective stack rather than merely constructor order"〕

### 2.4.4 Hook 契约与嵌套模型

所有中间件继承 LangChain `AgentMiddleware`。扩展点是 hook 方法 + 声明式的 `state_schema` / `tools` / `system_prompt` 属性 + `PrivateStateAttr` 私有字段。

```mermaid
flowchart TD
    BA["before_agent"] --> BM["before_model"]
    BM --> W1["wrap_model_call #1（最外层）"]
    W1 --> W2["wrap_model_call #2"]
    W2 --> WN["… #N（最内层）"]
    WN --> LLM["模型调用"]
    LLM --> AM["after_model"]
    AM --> TC{"有 tool_calls?"}
    TC -->|是| WT["wrap_tool_call 链 → 执行工具"]
    WT --> LOOP["进入下一 turn"]
    LOOP --> BM
    TC -->|否| END["结束"]
```

图 2-5　hook 的执行与嵌套

Hook 一览：`before_agent`（图开始，加载 skills/memory、注册 async）、`before_model`（每次模型调用前，状态准备、pin 技能）、`wrap_model_call`（包裹调用，可嵌套，改写提示词/工具可见性/消息）、`after_model`（调用后，响应处理、异步跳转）、`wrap_tool_call`（包裹工具执行，权限/驱逐/中断）、`after_agent`（图结束，清理、向父级上报）。

> 注意：`wrap_model_call` 的**列表序 = 外到内**。列表靠前的中间件在最外层，最先/最后各执行一次。

## 2.5 状态通道与持久化

### 2.5.1 状态 schema 与 DeltaChannel

状态住在 LangGraph 里；Deep Agents 只做扩展，不另起炉灶。

```mermaid
flowchart LR
    subgraph State["LangGraph State（随 graph 传递）"]
        M["messages<br/>DeltaChannel · O(N)"]
        F["files<br/>DeltaChannel"]
        EV["_summarization_event<br/>PrivateStateAttr"]
    end
    subgraph Persist["持久化"]
        CP["checkpointer<br/>thread 级会话"]
        SB["StateBackend<br/>随 checkpoint 持久化"]
        FS["FilesystemBackend / StoreBackend<br/>跨 thread / 落盘"]
        SAND["SandboxBackend<br/>execute + 文件"]
    end
    M --> CP
    EV --> CP
    F --> SB
    SB -. "CompositeBackend 按路径前缀路由" .-> FS
    SB -. 路由 .-> SAND
```

图 2-6　状态通道与两类持久化

- **对话与文件状态**：`DeepAgentState.messages` 换成 `DeltaChannel(_messages_delta_reducer, snapshot_frequency=50)`，把长会话检查点增长从 O(N²) 降到 O(N)；`FilesystemState.files` 同样用 `DeltaChannel`（`snapshot_frequency=50`）限制快照深度。
- **私有状态**：如 `_summarization_event` 标记为 `PrivateStateAttr`，不参与对子代理的状态交换。

各中间件的状态 schema：`FilesystemState.files`（`middleware/filesystem.py`，同为 `DeltaChannel`）、`SummarizationState` 的 `_summarization_event`/`_summarization_session_id`（私有字段）、`SkillsState.skills_metadata`、`MemoryState.memory_contents`、`AsyncSubAgentState.async_tasks`、`RubricState`。

### 2.5.2 两类持久化

**设计**：持久化有两个独立部分——**图状态与检查点**来自 LangGraph，保留会话状态、消息历史、中断与可恢复性；**文件与记忆持久化**来自 backend：默认 `StateBackend` 是 thread 级临时存储，`FilesystemBackend` 落盘，`StoreBackend` 跨 thread，`CompositeBackend` 按路径前缀路由。

**为什么分开**：checkpoint 的职责是「运行可恢复」，backend 的职责是「数据存在哪」。把两者混在一起，会导致「换存储介质」被迫改图配置，或「换检查点策略」意外改变文件生命周期。分开后，两者可以独立演进。〔依据：`libs/ARCHITECTURE.md` 的 "Persistence has two related but separate pieces"；`StateBackend` 与 `FilesystemState` 的职责划分〕

**取舍**：默认 `StateBackend` 不跨会话；跨 thread 或落盘需要显式换后端。反过来，换后端不会自动迁移已有文件。

### 2.5.3 状态合并、私有状态与成本

- **合并与规则**：图级 `state_schema` 与各中间件贡献的 schema 合并，`private_state_field_names` 收集私有键，避免其意外泄漏给子代理；状态若只对某个中间件有意义，用该中间件自有 schema，只有工具或多个中间件需要共享时才用图级 schema。〔证据：`libs/ARCHITECTURE.md` 与 `graph.py` 的状态合并逻辑〕
- **并行写**：并行 `task` 写同一自定义字段时必须带 reducer，否则 LangGraph 报 `InvalidUpdateError`。
- **成本**：换行内联所有 state channel 会放大 checkpoint；`DeltaChannel` 只解决 `messages`/`files` 的增长。大块或可派生数据应放 per-thread 的 side storage，而不是 state channel。〔证据：openwiki `concepts/state-persistence.md`；`libs/code/AGENTS.md` 的 checkpoint 大小实测建议〕

## 2.6 扩展体系：三条路径与后端协议

### 2.6.1 middleware / backend / plain tool 的分工

理解扩展点时，先分清三者：

| 层 | 回答的问题 | 判定关键词 |
|---|---|---|
| **middleware** | 每次请求边界上「能看到什么、被告知什么、放不放行」 | 改写提示/工具/消息、拦截、压缩、委派、审批 |
| **backend** | 「东西落在什么介质上、用什么执行」 | 读/写/删/搜、`execute`、磁盘/状态/Store/沙箱 |
| **plain tool** | 一个自足、无状态的小功能 | 无需请求期介入、无需跨轮状态 |

两个常见澄清：「用户功能 = middleware」不准确——用户功能还来自普通 `tools=[]` 与经中间件暴露的 backend 能力（如 `execute`）；「OS 交互 = backend」大致对但要放宽——backend 是存储/执行 substrate，也涵盖非 OS 的（`StateBackend`/`StoreBackend`/云沙箱），而访问放行与否属于 middleware。

**谁在消费 backend**：只有需要存储/执行的中间件持有 backend（构造参数传入）——`FilesystemMiddleware`（读写/检索/执行）、`SubAgentMiddleware`（传给子代理）、`SummarizationMiddleware`（卸载历史）、`SkillsMiddleware`（读 `SKILL.md`）、`MemoryMiddleware`（读 `AGENTS.md`）。其余（`PatchToolCalls`、`UnsupportedContent`、`PromptCaching`、`ToolExclusion`、`ParentNotifier`、`HumanInTheLoop`、`ModelRefusal`、`Rubric`、`AsyncSubAgent`）不消费。**backend 是被动的**——它单独不给模型任何能力，是中间件把能力包装成工具/提示暴露出去。

### 2.6.2 扩展与保护

- **按名替换**：`create_deep_agent(middleware=[...])` 中，`.name` 与栈内同名的项**原位替换**，顺序不变；新项插在 core 之后、tail 之前。这把「定制」与「重建 harness」区分开，也避免重复中间件触发 LangChain 的唯一名称约束。〔证据：`graph.py` 的 `_apply_custom_middleware`；PR #4251〕
- **必需脚手架不可移除**：`_REQUIRED_MIDDLEWARE` 锁定 `FilesystemMiddleware` 与 `SubAgentMiddleware`。移除会静默破坏核心功能（文件工具与权限安全保证、`task` 工具），因此 Profile 排除会抛 `ValueError`。〔证据：`graph.py` 的 `_REQUIRED_MIDDLEWARE` 注释——"Removing any of these silently breaks core features"〕
- **排除做两次、且必须命中**：拼接用户中间件前后各应用一次 `_apply_excluded_middleware`；每个条目至少要匹配一次，否则抛 `ValueError`——未命中「几乎总是拼写错误或过期 Profile」。匹配按精确类型（不是 `isinstance`），避免误伤调用方引入的子类。〔证据：`_excluded_middleware.py` 的校验注释〕
- **权限冲突**：替换 `FilesystemMiddleware` 时若携带与 agent 冲突的非空权限规则，直接抛 `ValueError`。

**为什么用报错而不是警告**：静默降级会产出「看起来正常、实际缺能力」的 agent，问题在运行时才暴露；装配期直接失败，把配置错误提前到构造阶段。

### 2.6.3 后端协议与实现谱系

```mermaid
classDiagram
    class BackendProtocol {
        <<abstract>>
        +ls(path)
        +read(file_path, offset, limit)
        +write(file_path, content)
        +edit(file_path, old, new, replace_all)
        +delete(file_path)
        +glob(pattern, path)
        +grep(pattern, path, glob, max_count)
        +upload_files(files)
        +download_files(paths)
    }
    class SandboxBackendProtocol {
        +execute(command)
    }
    class BackendConsumer {
        <<protocol>>
        +bind_backend(backend)
    }
    class StateBackend
    class FilesystemBackend
    class CompositeBackend {
        +default
        +routes
    }
    class StoreBackend
    class LocalShellBackend
    class LangSmithSandbox
    BackendProtocol <|-- SandboxBackendProtocol
    BackendProtocol <|-- StateBackend
    BackendProtocol <|-- FilesystemBackend
    BackendProtocol <|-- StoreBackend
    BackendProtocol <|-- CompositeBackend
    SandboxBackendProtocol <|-- LocalShellBackend
    SandboxBackendProtocol <|-- LangSmithSandbox
```

图 2-7　后端协议与主要实现

| 后端 | 存储位置 | 执行 | 典型用途 |
|---|---|---|---|
| `StateBackend` | LangGraph `files` 状态 | 否 | 默认、thread 级草稿 |
| `FilesystemBackend` | 本地磁盘（`root_dir`） | 否 | 直接映射磁盘 |
| `StoreBackend` | LangGraph Store | 否 | 跨 thread 持久 |
| `CompositeBackend` | 按路径前缀路由到子后端 | 视路由 | 混合存储 |
| `LocalShellBackend` | 本地 | 是 | 本地执行 |
| `LangSmithSandbox` | 远程沙箱 | 是 | 隔离执行 |

**为什么这样建模**：并非所有后端都有 shell——`StateBackend` 等纯存储后端用纯 Python 实现 `grep`/`glob`，完全没有 `execute`；这些工具也不是 `execute` 的便利包装（提供字面匹配、结构化结果、截断与权限判定），因此文件能力必须独立于执行能力建模（"not every backend has a shell"）。同时 backend 本身不接触模型，是中间件把能力包装成工具与提示，这保证「能力可见性」由中间件统一控制，backend 只负责执行/存储语义。〔证据：`backends/protocol.py` 注释〕

参数与部署注意事项见附录 B。

---

# 第三部分 功能设计：能力、边界与取舍

## 3.1 文件系统与上下文工程

### 3.1.1 文件系统即状态：草稿纸模型

**解决什么问题**：长任务智能体需要「草稿纸」——写计划、存中间产物、稍后再读回上下文。若每次都依赖外部存储，应用要额外搭建基础设施。

**设计**：默认 `StateBackend` 把文件直接写进 LangGraph 的 `files` 状态通道，随 checkpointer 自动持久化，无需外部存储。`FilesystemState.files` 使用 `DeltaChannel` 控制检查点增长。

**为什么这样设计**：文件是长任务最自然的中间表达，把它当状态可省去额外基础设施，且天然随会话恢复；所有后端共享同一套文件工具面，换后端只换存储介质，不换模型看到的接口。〔证据：`StateBackend` 的 thread 内持久说明；`BackendProtocol` 的统一接口〕

**取舍与边界**：默认是 **thread 级临时存储**，不跨会话。需要跨线程或落盘时，换 `FilesystemBackend` / `StoreBackend`，或用 `CompositeBackend` 按路径前缀路由。

### 3.1.2 压缩与卸载：offload, not drop

**解决什么问题**：长任务会撑爆上下文窗口。直接丢弃历史会失去可追溯性；只保留摘要又会让模型无法回查细节。

**设计**：当上下文将满，`SummarizationMiddleware` 把被驱逐的历史**卸载成 Markdown 文件**（`/conversation_history/{session_id}.md`），在状态里只保留摘要与最近消息（默认保留 20 条）。压缩事件记录在私有状态 `_summarization_event` 中。

```mermaid
stateDiagram-v2
    state "正常对话" as Normal
    state "计数 tokens" as Counting
    state "触发压缩" as Summarizing
    state "卸载历史到文件" as Offloading
    state "记录 _summarization_event" as Recording
    [*] --> Normal
    Normal --> Counting: 每次模型调用
    Counting --> Normal: 低于阈值
    Counting --> Summarizing: 超过 trigger
    Summarizing --> Offloading: 生成摘要
    Offloading --> Recording
    Recording --> Normal: 保留近期消息 + 摘要
```

图 3-1　上下文压缩的状态流转

**为什么 deepagents 要自己包装一层 LangChain 中间件**（而非直接用现成的）：

1. LangChain 的压缩会直接丢弃被逐出历史，没有恢复路径；这里卸载到文件，保留可回查的完整记录。
2. 摘要前需要先截断旧的工具参数，否则摘要会被超大参数撑爆。
3. 需要捕获 `ContextOverflowError` 并回退到更小的请求，而不是让整个 run 失败。
4. 消息状态保持非破坏性，支持回放、评测，以及与手动压缩工具共享原始日志。

〔证据：`middleware/summarization.py` 工厂函数的 "Why this exists in deepagents" 段落〕

**取舍与边界**：压缩会引入一次模型调用与摘要质量风险；阈值与保留策略需要按模型窗口调参。无 Profile 信息的模型使用更保守的默认值，避免过冲。手动压缩有约 50% 的触发门槛，防止过早压缩。〔证据：`summarization.py` 的保守默认与 `_is_eligible_for_compaction` 注释〕

### 3.1.3 结果驱逐与二进制卸载

**设计**：`FilesystemMiddleware` 对大工具结果做驱逐（默认 `tool_token_limit_before_evict=20_000`，人类消息 `human_message_token_limit_before_evict=50_000`），二进制内容可卸载到文件（`offload_binary_content`）。

**为什么**：一个 `grep` 或 `read_file` 的原始输出可能瞬间占满窗口；驱逐把「大结果」换成「文件引用 + 摘要」，模型仍可按需读回。

**取舍**：驱逐阈值过小会让模型频繁回读，过大则失去保护；阈值是启发式，需要按任务类型调整。

## 3.2 子代理：隔离、摘要与 fork

### 3.2.1 默认隔离与干净摘要

**解决什么问题**：主 agent 的上下文窗口有限；若子任务的全部探索过程都回灌主对话，窗口会迅速耗尽。

**设计**：主 agent 通过 `task` 工具把子任务委派给子代理。子代理在**隔离上下文**中运行，只收到委派的任务描述，只把**干净摘要**回传，不回灌内部消息。

```mermaid
sequenceDiagram
    autonumber
    participant M as 主 agent
    participant T as task 工具
    participant S as 子代理（create_agent）
    participant B as backend
    M->>T: task(name, description)
    T->>S: 传入干净任务（隔离状态）
    S->>B: ls / read / write / execute …
    B-->>S: 结果
    S-->>T: 最终摘要
    T-->>M: 只返回摘要（内部消息不回流）
```

图 3-2　子代理委派

**为什么这样设计**：子任务往往需要大量探索，隔离 + 摘要让主 agent 保持聚焦——这正是子代理的核心价值（"handle multi-step tasks, and then return a clean, concise response to the main agent"）。默认自动注入 `general-purpose`，保证开箱即用就有 `task` 工具；调用方同名声明或 Profile 关闭可覆盖。

〔证据：`middleware/subagents.py` 的模块文档与实际隔离说明〕

**取舍与边界**：摘要会丢细节；若子任务需要父级上下文，用 `mode="fork"`（§3.2.2）。声明式子代理默认继承父级 `interrupt_on`、`permissions`、`tools`；`CompiledSubAgent`/`AsyncSubAgent` 不继承这些配置。

### 3.2.2 fork：复用上下文与缓存的代价

**解决什么问题**：有些子任务（如「继续刚才的方案」「基于当前对话写测试」）需要父级上下文，纯隔离会把关键信息切断。

**设计**：`mode="fork"` 的子代理复用父对话历史与**逐字节一致的 system prompt**；它自己的指令放在 `task` 消息中传输。fork 会丢弃父级的私有状态、结构化响应、技能/rubric 等，避免污染结果；`task` 工具仍保留，但运行时拒绝递归委派。

**为什么这样设计**：缓存复用是主要动机——改 system prompt 会让整段历史重新缓存，把 fork 指令放进 task 消息可复用父级 prompt-cache 前缀，这是明确的性能与成本取舍（"Changing the system message would ... stop the fork from reusing the parent's cached prompt prefix"）。同时丢弃父级结构化响应，避免被误认为 fork 结果；保留 `task` 但拒绝递归，既符合「fork 是一个完整 agent」的语义，又防止无限委派。〔证据：`subagents.py` 注释；PR #7628〕

**取舍与边界**：fork 增加耦合与成本；若 fork 自带工具，工具面变化会造成缓存未命中（"the tradeoff is cache misses"）。跨轮行为也更难推理，因此默认仍是隔离。已知限制见 §5.2。

### 3.2.3 异步子代理

**解决什么问题**：有些委派任务耗时很长，同步阻塞会让主 agent 空等，无法继续对话或向用户汇报进度。

**设计**：`AsyncSubAgent` 面向已部署的远程 agent（当前主要是 LangSmith 部署）。调用后立即返回 task id，主 agent 可以继续工作、查询状态、发送更新。task id 持久化在 `async_tasks` 状态中，能挺过上下文压缩/卸载。`update_strategy` 取 `interrupt` 或 `enqueue`；`mode` 取 `isolated` 或 `fork`。

**为什么**：非阻塞是异步委派的核心价值；把 task id 放进 state，而不是只放在中间件内存里，才能在长会话中恢复与程序化访问。〔证据：`middleware/async_subagents.py` 的模块文档与 `async_tasks` 说明〕

**取舍**：Beta 能力，依赖远程部署契约；远程图拥有自己的 schema/权限/backend，本地 middleware/Profile 不作用于它（见 §3.5.2）。

## 3.3 技能：渐进披露与分层覆盖

**解决什么问题**：技能可能很多、每个都含长说明；一次性全塞进提示词会浪费上下文、增加噪声。

**设计**：`SkillsMiddleware` 从 `sources` 扫描技能，先以「名称 + 描述」索引注入系统提示；模型按需再加载完整 `SKILL.md`。`skills_metadata` 记录索引状态；置 `None` 可强制重载。多个来源同名技能后者覆盖前者，支持 base → user → project → team 的分层。

```mermaid
stateDiagram-v2
    state "扫描 sources" as Discovered
    state "注入技能索引（name + description）" as Indexed
    state "模型选择技能" as Selected
    state "按需加载完整技能" as Loaded
    [*] --> Discovered
    Discovered --> Indexed: before_agent
    Indexed --> Selected
    Selected --> Loaded
    Loaded --> Indexed: 下一 turn 回落为索引
```

图 3-3　技能的渐进披露

**为什么这样设计**：渐进披露是上下文经济学——索引很小、全文按需加载，技能越多收益越大；后覆盖前实现分层，基础/用户/项目/团队技能可逐层覆盖同名项而无需合并逻辑（"later sources overriding earlier ones ... This enables layering"）；工具按「最近一次模型调用」披露，确保模型只被允许调用它刚被告知 schema 的工具。〔证据：`skills.py` 的相应注释〕

**取舍与边界**：多一次「选择—加载」往返；技能描述质量直接影响模型是否选对。`SkillsMiddleware` 必须排在 user/profile 之后、prompt caching 之前，才能看到压缩后的对话并避免破坏缓存（§2.4.3）。

## 3.4 记忆：常驻上下文与第二个缓存断点

**解决什么问题**：有些上下文需要跨会话始终可见（项目约定、用户偏好、长期事实），不能像技能那样按需加载。

**设计**：`MemoryMiddleware` 读取 `AGENTS.md` 到 `memory_contents`，并把内容注入系统提示。与技能相反，记忆**始终加载**。为 Anthropic 模型添加第二个 `cache_control` 断点；自定义 `system_prompt` 时需包含 `{agent_memory}` 占位符。

**为什么这样设计**：与技能分工——技能是「按需工作流」，记忆是「持久上下文」，前者省上下文，后者保证始终可见（"Unlike skills (which are on-demand workflows), memory is always loaded"）。第二个缓存断点则让记忆块边界在轮次间保持缓存，避免每次更新都让整个前缀缓存失效。〔证据：`memory.py` 的相应注释〕

**取舍与边界**：常驻意味着每轮都付提示词成本；记忆内容过长会挤占任务上下文。记忆的更新策略与质量由调用方负责。

## 3.5 模型适配：双 Profile 与请求收尾

### 3.5.1 ProviderProfile 与 HarnessProfile

**解决什么问题**：同一 harness 要适配不同 provider/模型。模型构造参数（API、认证、温度、特殊 kwargs）与运行时行为（提示词后缀、工具排除、额外中间件）是两类完全不同的关注点。

**设计**：Profile 拆成两个正交阶段：

| Profile | 管什么 | 生效阶段 | 典型字段 |
|---|---|---|---|
| `ProviderProfile` | **模型怎么造** | `resolve_model` 内、实例化之前 | `init_chat_model` kwargs、`pre_init`、env 派生 |
| `HarnessProfile` | **agent 怎么跑** | 实例化之后、装配 agent 时 | `base_system_prompt`、`system_prompt_suffix`、`excluded_tools`、`excluded_middleware`、`extra_middleware` |

**为什么拆成两个**：阶段不同（前者在模型对象出现之前生效，后者在之后）、数据结构不同（前者含不可序列化的 callable，后者有可序列化子集 `HarnessProfileConfig`）、合并语义不同（前者 kwargs 逐键覆盖、`pre_init`/工厂链式执行，后者单值覆盖、集合取并集）。

一句话：**`ProviderProfile` 管「模型怎么造」，`HarnessProfile` 管「agent 怎么跑」**，同一键下各管一段。〔证据：`profiles/__init__.py` 的 "two orthogonal phases"；`provider_profiles.py` 的职责边界说明；PR #2484、#2892〕

**取舍**：Profile 能力越强，调试越需要先确认「当前命中哪个 Profile」——排查时先打印 `_harness_profile_for_model` 的结果。

### 3.5.2 键、注册与合并语义

- **键**：provider 级（`"openai"`）或精确模型（`"openai:gpt-5.4"`）。模型名可含冒号（如 `"ollama:glm-5.2:cloud"`），只有第一个冒号是分隔符。
- **注册即合并**：同一 key 下重新注册会**叠加**而非替换，支持「provider 默认值 + 精确模型覆盖」；ProviderProfile 的 kwargs 逐键覆盖、`pre_init`/工厂链式执行，HarnessProfile 的单值字段覆盖或保留、集合字段取并集。
- **显式 import、可序列化子集**：内置 Profile 不走 entry points，避免损坏/缺失的 dist-info 静默禁用 SDK 默认值；`HarnessProfileConfig` 只承载 YAML/JSON 友好字段，`extra_middleware` 实例与工厂无法表达，因此不承诺往返转换。
- **防御性冻结**：`frozen=True` 的 dataclass 无法阻止修改内部字典，因此 `tool_description_overrides` 会被防御性拷贝并包进 `MappingProxyType`。

〔证据：`profiles/__init__.py`、`harness_profiles.py`、`_builtin_profiles.py` 的相应注释〕

**取舍**：叠加合并让「覆盖一个字段」很自然，但也让「最终生效值」需要按查找顺序推理；调试时以命中后的 Profile 对象为准。`extra_middleware` 不作用于 `CompiledSubAgent`/`AsyncSubAgent`——前者已预编译，后者在进程外运行，注入会静默失败或违背调用方配置。〔证据：`harness_profiles.py` 的 extra_middleware 限制说明〕

### 3.5.3 请求收尾：缓存、内容兼容、拒答、悬空调用

尾部中间件处理「请求发出前的最后一公里」：

- **Prompt caching**：`_LazyAnthropicPromptCachingMiddleware` 懒加载 Anthropic 缓存中间件（仅对 Anthropic 模型生效，`name` 伪装为 `AnthropicPromptCachingMiddleware`）；Bedrock/Fireworks 在安装对应包时追加，对非本家模型 no-op。懒加载是为了避免 import `anthropic` SDK 的启动开销。〔证据：`_prompt_caching.py` 的模块注释〕
- **UnsupportedContentMiddleware**：按 `model.profile` 把模型不支持的多模态块替换为文本提示；线程保留原内容，只改本次请求。
- **ModelRefusalMiddleware**：处理模型拒答，放在 tail 是为了让调用方的 `ModelFallbackMiddleware` 先接住拒答。〔证据：`graph.py` 的 "In the tail, so a caller's ModelFallbackMiddleware catches refusals first"〕
- **PatchToolCallsMiddleware**：在 `before_agent` 修补悬空的 `tool_call`（补合成 `ToolMessage`），避免历史里的未完成调用导致下一轮失败。

**为什么集中在尾部**：这些行为都依赖「最终提示词与工具面已确定」；放太前会被后续中间件的改写覆盖或破坏缓存前缀。**取舍**：尾部行为越多，顺序约束越强；新增尾部中间件必须重新审视 §2.4.3 的约束。

## 3.6 工具面、权限与人工审批

### 3.6.1 可见工具如何叠加

模型可见工具是**多层叠加**的结果，排查「工具缺失/被拒」时要按层定位。

```mermaid
flowchart LR
    A["中间件注入内置工具<br/>filesystem / task / async"] --> MERGE["合并工具集"]
    B["调用方 tools=[]"] --> MERGE
    MERGE --> CAP["backend 能力过滤<br/>非 Sandbox 移除 execute"]
    CAP --> EXCL["profile.excluded_tools"]
    EXCL --> VIS["模型可见工具"]
    VIS -. "调用时判定" .-> PERM["执行期 FilesystemPermission<br/>allow / deny / interrupt"]
```

图 3-4　工具面的分层叠加

排查对应：工具**不存在**查中间件注入与 `excluded_tools`；存在但**报错/被拒**查 backend 能力与权限规则；被**暂停**查 `interrupt_on` / `permissions.mode="interrupt"` 与 `HumanInTheLoopMiddleware`。

**为什么分层**：能力（backend 支持什么）、可见性（模型看到什么）、策略（执行时放不放行）是三个不同问题。混在一起会导致「为了安全而隐藏工具」和「为了易用而暴露工具」互相拉扯；分层后各司其职。

### 3.6.2 可见性 ≠ 可执行性

**设计**：**工具可见性**（模型能否看到）与**可执行性**（调用是否被允许/中断）是两套机制。

- `FilesystemPermission` 按 `operations` / `paths` / `mode`（`allow`/`deny`/`interrupt`）在**工具级**判定；
- 规则按声明顺序求值，**首个匹配生效**；无匹配则放行；
- 符号链接目标也参与匹配：请求路径或其解析目标任一命中 `deny` 都会阻断；
- 权限通配使用 DOTGLOB，`*`/`**` 覆盖点开头文件——故意比 `glob` 工具的发现语义更宽，防止隐藏路径绕过规则；
- 存在 `interrupt` 规则时自动装配 `HumanInTheLoopMiddleware`，并与 `interrupt_on` 合并（用户条目优先）。

**为什么这样设计**：

- **安全边界在工具层，不在模型自律**：README 的安全模型明确「trust the LLM；边界放在 tool/sandbox 层」。可见性让模型了解能力全貌，执行期策略负责真正放行。〔证据：`README.md` 的安全模型；openwiki `concepts/permissions-hitl.md`〕
- **故意分离 denial / review / backend authority**：等待审批不覆盖后续的 deny 判定；权限也不是通用 ACL。〔证据：openwiki `concepts/permissions-hitl.md`〕
- **DOTGLOB 更宽是刻意选择**：`glob` 工具的发现语义可以跳过隐藏文件，但权限规则不能，否则 `/.env` 会溜过 `/**` 规则。〔证据：`middleware/filesystem.py` 的 DOTGLOB 注释；PR #8066〕

**取舍与边界**：可见但被拒会让模型「试错」；可用 `excluded_tools` 收紧可见面。`execute` 不在文件权限模型内——权限只作用于内置文件工具的**工具层**，不作用于 backend 直接调用。

### 3.6.3 排除、审批与安全边界

- **`excluded_tools` 不是安全边界**：它是「面向模型校准」的可见性手段，按模型解析；隐藏工具名不等于禁止执行。〔证据：`harness_profiles.py` 的 "not a security surface"；`_tool_exclusion.py` 的同类说明〕
- **`_ToolExclusionMiddleware` 放在最后**：在所有注入工具的中间件之后剥离工具名，自定义 `wrap_model_call` 无法恢复被排除的工具；执行期再拒绝一次，保证「宣传面」与「可执行面」一致——但这是**一致性机制**，不是安全机制。〔证据：`graph.py` 与 `_tool_exclusion.py` 的注释〕
- **HITL 的定位**：按 `interrupt_on` / `permissions.mode="interrupt"` 在执行前暂停审批；审批是流程控制，不是权限系统的替代品。
- **沙箱与本地 shell 的边界**：`LocalShellBackend` 明确**没有沙箱/隔离**，所有操作直接在宿主机执行；`FilesystemBackend.virtual_mode` 是路径护栏而非进程隔离；`BaseSandbox` 只抽象 `execute`，不扩大或分割 `execute()` 的信任边界。高风险的本地执行应强配 HITL，且只在可信本地/CI 使用。

**为什么集中强调**：这些机制容易被误当作安全边界。真正的安全边界是「执行介质 + 权限规则 + HITL + 进程/沙箱隔离」的组合，单靠工具排除或可见性不够。

---

# 第四部分 行为契约：不可破坏的约束

## 4.1 如何使用本部分

本部分抽取实现中**稳定的行为约束**，供评审与回归测试使用。每条按「断言 → 为什么重要 → 验证」呈现；完整论证见对应设计章节，这里不复述。

全局不变量（各域契约的共同底座）：

- `messages` 使用 `DeltaChannel`，检查点增长为 O(N)；
- 默认后端为 `StateBackend`，文件随会话检查点持久化；
- 图配置 `recursion_limit=9_999`，并打上 `ls_integration=deepagents`；
- 必需脚手架中间件不可通过 Profile 排除，防止静默降级。

## 4.2 状态契约

- `state_schema` 必须是 `DeepAgentState` 的 `TypedDict` 子类（保留 `messages` 的 `DeltaChannel` reducer），并与中间件贡献的 schema 合并。验证：类型检查 + 装配后 schema 含双方字段。
- 私有字段（`PrivateStateAttr`）不得泄漏给子代理；子代理状态交换会排除私有键。验证：子代理输入状态不含私有键。
- 并行 `task` 写同一自定义字段时必须带 reducer，否则报 `InvalidUpdateError`。验证：并发委派测试。
- 大块/可派生数据不应放进 state channel，而应放 side storage。验证：checkpoint 大小基准。

## 4.3 中间件栈契约

1. 栈内每个中间件 `.name` **唯一**（LangChain 约束）。验证：构造含同名中间件的 agent 会失败。
2. `FilesystemMiddleware`、`SubAgentMiddleware` **不可被排除**；Profile 排除会抛 `ValueError`。验证：Profile 配置测试。
3. 用户中间件默认落在 core 之后、tail 之前；同名则原位替换。验证：栈顺序断言。
4. `_ToolExclusionMiddleware` 必须在最后，确保排除工具无法被恢复。验证：栈尾断言。
5. `excluded_middleware` 的每个条目必须至少匹配一次，否则抛 `ValueError`。验证：未命中条目测试。

## 4.4 后端契约

- 所有后端实现 `BackendProtocol` 的 `ls/read/write/edit/delete/glob/grep`（同步）及 `upload_files/download_files`；支持 Shell 的后端额外实现 `SandboxBackendProtocol.execute`，非沙箱后端向 `execute` 返回错误信息。
- 通过 `BackendConsumer.bind_backend` 在组装期注入后端。
- `glob` 对非法 pattern 返回 `GlobResult(error=...)` 而非抛出。
- `CompositeBackend` 按最长路径前缀路由；`execute` 只委托 default，路由不是访问控制。

验证：后端协议一致性测试；各实现的单元测试。

## 4.5 子代理契约

- 三种形态：`SubAgent`（声明式）、`CompiledSubAgent`（预编译）、`AsyncSubAgent`（远程/异步）。
- 默认自动注入 `general-purpose`，除非 Profile 关闭或调用方提供同名子代理。
- 声明式子代理默认继承父级 `interrupt_on`、`permissions`、`tools`；显式字段覆盖继承。
- `CompiledSubAgent` / `AsyncSubAgent` **不继承**父级 `interrupt_on` 与 `state_schema`。
- fork 子代理复用父 system prompt，但排除私有状态、结构化响应与技能/rubric 上下文。

验证：子代理构造与继承行为测试；fork 状态断言。

## 4.6 权限与 HITL 契约

- `FilesystemPermission` 规则按声明顺序求值，**首个匹配生效**；无匹配则放行。
- `mode` 取 `allow` / `deny` / `interrupt`。
- `interrupt` 规则自动装配 `HumanInTheLoopMiddleware`，并与 `interrupt_on` 合并（用户条目优先）。
- 权限作用于内置文件工具的**工具层**，不作用于 backend 直接调用；`execute` 不在文件权限模型内。
- 权限通配覆盖点开头文件；符号链接的请求路径与解析目标都参与匹配。

验证：权限规则矩阵测试；HITL 装配测试。

---

# 第五部分 总结（总）

## 5.1 设计决策总表

| # | 决策 | 动机 | 代价或边界 | 详见 |
|---|---|---|---|---|
| 1 | harness 而非新 runtime | 复用 LangGraph 的执行/状态/流式/中断 | 受 LangChain/LangGraph 演进约束 | §2.1 |
| 2 | `graph.py` 单一装配点 | 默认值、栈序、Profile 集中可审计 | 文件庞大，修改需理解整条管线 | §2.2 |
| 3 | 中间件而非普通工具 | 请求级拦截（工具过滤、提示注入、压缩、跨轮状态） | 顺序敏感 | §2.4.2 |
| 4 | 固定栈 + 受保护脚手架 | 默认行为可预测，避免静默降级 | 排除只能通过报错路径 | §2.4.3、§2.6.2 |
| 5 | 文件系统即状态 | 零额外基础设施、随会话恢复 | 默认 thread 级，不跨会话 | §3.1.1 |
| 6 | 压缩 + 卸载而非丢弃 | 保住可追溯性与回查能力 | 额外模型调用与摘要质量风险 | §3.1.2 |
| 7 | 子代理默认隔离 | 控制父上下文膨胀，返回干净结果 | 摘要丢细节 | §3.2.1 |
| 8 | fork 需显式开启 | 需要父上下文时复用历史与缓存前缀 | 缓存未命中、耦合与成本增加 | §3.2.2 |
| 9 | 技能渐进披露 | 上下文经济学；技能多时收益显著 | 多一次选择—加载往返 | §3.3 |
| 10 | 双 Profile 正交分层 | 模型构造与运行时行为解耦 | 调试需先确认命中哪个 Profile | §3.5.1 |
| 11 | 可见性 ≠ 可执行性 | 模型了解能力全貌，策略在执行期生效 | 可见但被拒会导致试错 | §3.6.2 |
| 12 | 权限在工具层 | 细粒度路径/操作策略，可配 HITL | 不是通用 ACL；`execute` 不在其中 | §3.6.2、§4.6 |
| 13 | 工具排除最后执行且非安全边界 | 保证宣传面与执行面一致 | 不能依赖它做安全控制 | §3.6.3 |
| 14 | `DeltaChannel` 控检查点增长 | 长会话从 O(N²) 降为 O(N) | delta 消费者需 replay；只覆盖部分通道 | §2.5.1 |
| 15 | backend 是被动 substrate | 存储/执行与模型能力解耦 | 单独不提供任何能力 | §2.6.1、§2.6.3 |

## 5.2 已知限制与未决问题

以下为设计层面的限制；业务采用层面的代价与边界汇总见 §1.4.3。

- **两个无注释默认值**：`recursion_limit=9_999` 与默认 `StateBackend` 在代码中没有解释性注释。本文只把它们作为事实陈述，不推断动机；如需变更，应先补齐设计说明。〔事实：代码无解释性注释；默认后端的公开说明只有 "ephemeral storage in agent state"〕
- **`with_retry()` 包裹的 compiled 子代理**：checkpoint namespace 可能不精确，已知精度限制。〔来源：openwiki `architecture/middleware-stack.md`〕
- **fork 的缓存取舍**：复用父 prompt 前缀是刻意的性能/成本权衡；fork 自带工具或改动工具面会造成缓存未命中；结构化响应与私有状态不传给 fork。〔来源：`subagents.py`；openwiki `concepts/context-management.md`〕
- **`excluded_tools` 与 `_ToolExclusionMiddleware` 都不是安全边界**：它们只校准模型可见面与执行一致性。〔来源：`harness_profiles.py`、`_tool_exclusion.py`〕
- **本地执行无隔离**：`LocalShellBackend` 直接在宿主机运行，`shell=True` 是有意设计；只能在可信环境使用并配合 HITL。〔来源：`backends/local_shell.py`〕
- **`ContextHubBackend` 已导出但未接入图**：属于可选实验能力，不在默认装配路径中。〔来源：`backends/context_hub.py`〕
- **文档引用漂移**：本文已改为符号定位并标注基线 commit；代码演进后，符号名可能重命名，需同步更新文档。

## 5.3 心智模型与修改指南

**改动前先问五个问题**：

1. **属于哪一层？** 装配问题 → `graph.py`；请求期行为 → middleware；存储/执行 → backend；模型构造 → ProviderProfile。
2. **是可见性问题还是执行策略问题？** 收窄可见面用 `excluded_tools`/后端能力；放行/拒绝/审批用权限与 HITL。
3. **状态该归谁？** 只对某个中间件有意义 → 该中间件自有 `state_schema`；跨工具/中间件共享 → 图级 `state_schema`。
4. **会不会动到栈序约束？** 触及 Skills/Memory/ModelRefusal/ToolExclusion 的位置前，先核对 §2.4.3 与 §4.3。
5. **是否需要 Profile 而不是代码？** provider/模型差异优先用 Profile；只有结构性行为才改中间件或装配代码。

**修改检查清单**：

- 不破坏第四部分的契约；新增契约要同步更新本部分。
- 新增中间件：命名唯一、明确 hook、说明落在 core/caller/tail 哪一段、评估缓存影响。
- 新增状态字段：优先中间件自有 schema；私有字段用 `PrivateStateAttr`。
- 新增后端：实现 `BackendProtocol`；有执行能力才实现 `SandboxBackendProtocol`。
- 测试与文档：网络无关测试放 `tests/unit_tests/`、联网放 `tests/integration_tests/`，避免变更检测型测试；不手改 `openwiki/`，更新源文档/代码后重新生成。

## 5.4 关键入口速查

| 想了解 | 看这里（符号） |
|---|---|
| agent 如何装配、中间件顺序、提示词拼装 | `graph.py` 的 `create_deep_agent()`、`_apply_custom_middleware`、`_REQUIRED_MIDDLEWARE` |
| 中间件为何存在、如何选型 | `middleware/__init__.py` 的 "Why middleware instead of plain tools?" |
| 文件工具、权限、结果驱逐 | `middleware/filesystem.py` 的 `FilesystemPermission`、`FilesystemState`、`FilesystemMiddleware` |
| 子代理与 `task` 工具 | `middleware/subagents.py` 的 `SubAgent`、`_build_task_tool`、`SubAgentMiddleware` |
| 上下文压缩与卸载 | `middleware/summarization.py` 的 `SummarizationState`、`create_summarization_middleware` |
| 技能与记忆 | `middleware/skills.py` 的 `SkillsMiddleware`；`middleware/memory.py` 的 `MemoryMiddleware` |
| 异步子代理 | `middleware/async_subagents.py` 的 `AsyncSubAgentMiddleware` |
| 后端协议与实现 | `backends/protocol.py` 的 `BackendProtocol`、`BackendConsumer`、`SandboxBackendProtocol` |
| Profile 调优 | `profiles/harness/harness_profiles.py` 的 `HarnessProfile`；`profiles/provider/` |
| 测试入口 | `libs/deepagents/tests/`（unit / integration） |

---

# 附录

## 附录 A　中间件逐项参考

### A.1 默认栈

| 中间件 | 默认 | 职责 | 主要 hook |
|---|---|---|---|
| `FilesystemMiddleware` | **是（必需）** | 文件工具、权限、大结果驱逐 | `wrap_model_call` / `wrap_tool_call` |
| `SubAgentMiddleware` | 条件（默认注入 general-purpose，通常存在） | 注入 `task` 工具 | `wrap_model_call` |
| `_ParentNotifierMiddleware` | 是 | 异步子代理向父级汇报 | `after_agent` / `wrap_model_call` |
| `SummarizationMiddleware` | 是 | 上下文压缩与历史卸载 | `wrap_model_call` |
| `PatchToolCallsMiddleware` | 是 | 修补悬空 `tool_call` | `before_agent` |
| `AsyncSubAgentMiddleware` | 条件（异步子代理） | 远程/后台任务工具 | `before_agent` / `after_model` / `after_agent` |
| `UnsupportedContentMiddleware` | 是 | 替换模型不支持的多模态块 | `wrap_model_call` |
| `ModelRefusalMiddleware` | 是 | 拒答处理（LangChain 提供） | — |

### A.2 条件启用

- **技能与记忆**：`SkillsMiddleware`（`skills` 时）从 `sources` 读技能，索引注入系统提示、按需展开，支持 `pinned_skills`/`include_tools`，状态 `skills_metadata`（置 `None` 可强制重载）；`MemoryMiddleware`（`memory` 时）读 `AGENTS.md` 到 `memory_contents` 并注入提示，`add_cache_control` 为 Anthropic 加第二个缓存断点，`system_prompt` 须含 `{agent_memory}`。
- `HumanInTheLoopMiddleware`（`interrupt` 时）：按 `interrupt_on` / `permissions.mode="interrupt"` 在执行前暂停审批。
- `_ToolExclusionMiddleware`（`excluded_tools` 时）：最后剥离被排除工具；执行期再拒一次以保持一致；非安全边界。
- `AsyncSubAgentMiddleware`（异步子代理时）：参数 `async_subagents`（`name`/`description`/`graph_id`、可选 `url`）、`update_strategy` ∈ {interrupt, enqueue}、`mode` ∈ {isolated, fork}。
- `_LazyAnthropicPromptCachingMiddleware`：惰性加载 Anthropic 缓存中间件；Bedrock/Fireworks 版本在安装对应包时追加。

### A.3 主要中间件的构造参数

- `FilesystemMiddleware`：`backend`（默认 `StateBackend`）、`tool_token_limit_before_evict=20_000`、`human_message_token_limit_before_evict=50_000`、`max_execute_timeout=3600`、`grep_max_count=1000`、`permissions`、`offload_binary_content`。
- `SummarizationMiddleware`：`model`、`backend`、`trigger`、`keep`（默认保留 20 条）、`token_counter`、`summary_prompt`、`truncate_args_settings`、`summarizer`；卸载路径 `/conversation_history/{session_id}.md`。
- 其余中间件（`SubAgent`、`PatchToolCalls`、`UnsupportedContent`、`ModelRefusal`）没有额外构造参数；行为见正文与附表 A.1。

### A.4 可选

- `RubricMiddleware`：仅在 state 传 `rubric` 时激活，用评分子代理按标准迭代；`max_iterations` 控制上限。

## 附录 B　后端参数与部署注意事项

- `StateBackend`：经 `CONFIG_KEY_READ`/`CONFIG_KEY_SEND` 读写 `files` 通道，同一 superstep 读己之写；thread 级、零外部依赖。
- `FilesystemBackend`：`root_dir`、`virtual_mode=True`（默认阻止 `..`/`~`/越界绝对路径）、`max_file_size_mb=10`；直连主机，注意密钥泄露。`virtual_mode` 是路径护栏，不提供沙箱。
- `StoreBackend`：`namespace` 工厂（禁止通配符，防止 store 查询注入）做按用户/按助手隔离；`store` 缺省用 `get_store()`。
- `CompositeBackend`：按**最长路径前缀**路由到子后端，未命中走 `default`；`artifacts_root` 指定中间件产物根；`execute` 只委托 default，路由不是访问控制。
- `LocalShellBackend`：`FilesystemBackend` + 宿主 shell，无隔离/无资源限制；强配 HITL，仅可信本地/CI。`shell=True` 是有意设计。
- `BaseSandbox`：抽象 `execute()`，其余文件操作在其上实现；`grep_exclude_dirs`（默认跳过 `.git`）、`enable_capture_offload`。子类需实现 `execute`/`upload_files`/`download_files`/`id`。不扩大或分割 `execute()` 的信任边界。
- `LangSmithSandbox`：包装 LangSmith 沙箱；`enable_capture_offload=True`；默认超时 30 分钟，异步客户端缓存复用。
- `ContextHubBackend`：存进 LangSmith Hub agent repo（`owner/name`），持久远程；已导出但未接入默认装配。

## 附录 C　证据来源索引

- **文档基线**：`27bfd7e7`（2026-12-03）。
- **源码证据**：`graph.py`（装配、栈序、状态合并）；`middleware/__init__.py`（中间件理由）；`middleware/{filesystem,subagents,summarization,skills,memory,async_subagents}.py`（功能理由与参数）；`backends/*`（协议与各后端边界）；`profiles/*`（双 Profile 与合并语义）；`_excluded_middleware.py`、`middleware/_tool_exclusion.py`、`middleware/_prompt_caching.py`。
- **openwiki 旁证**：`openwiki/architecture/sdk-construction-execution.md`、`openwiki/architecture/middleware-stack.md`、`openwiki/concepts/{context-management,state-persistence,permissions-hitl,backends,subagents-skills}.md`。
- **关键提交**：PR #2484、#2892（Profile 体系）；#3505（权限 interrupt 模式）；#4251（按名替换中间件）；#5714（fork）；#7628（fork 缓存前缀）；#7819（DeltaChannel reducer）；#7668（backend 注入）；#8066（权限覆盖 dotfiles）。
- **仓库文档**：`README.md`（四原则与安全模型）、`examples/README.md`（示例与 "In the wild" 应用）、`libs/ARCHITECTURE.md`（英文叙述地图）、`libs/code/AGENTS.md`（checkpoint/trace 性能实测）。
- **外部案例（厂商公开材料，检索于 2026-12-05）**：
  - Apollo（2026-07-21）：https://www.langchain.com/blog/how-apollo-rebuilt-its-ai-assistant-on-deep-agents-to-power-the-full-gtm-loop
  - Rippling（2026-06-01）：https://www.langchain.com/blog/how-rippling-went-ai-native-across-every-product-in-6-months-with-deep-agents-and-langsmith
  - Stripe（2026-08-03）：https://www.langchain.com/blog/how-stripe-built-their-knowledge-ai-platform-on-deep-agents
  - LangChain 内部应用与评估：https://www.langchain.com/blog/evaluating-deep-agents-our-learnings
- **延伸阅读（第三方整理，未独立核实）**：Weber Shandwick × Focused 的 brand agent factory（Taskade wiki 对 LangChain Interrupt 演讲的整理：https://www.taskade.com/wiki/ai-agent-examples/weber-shandwick-focused-agent-factory）。
- **维护提示**：修改中间件顺序前先核对 §2.4.3 与 §4.3；引用以符号为准；`openwiki/` 只读。
