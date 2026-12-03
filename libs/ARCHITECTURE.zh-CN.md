# Deep Agents 核心 SDK 架构与设计（中文版）

本文档面向两类读者：想快速建立心智模型的新贡献者，以及需要核对行为契约的维护者。它同时覆盖**高层概念**与**深度技术参考**，并用 Mermaid 图刻画核心流程与中间件体系。

- 英文版姊妹文档：`libs/ARCHITECTURE.md`（更偏叙述、无图）
- 用户向配置文档：[Deep Agents docs](https://docs.langchain.com/oss/python/deepagents/overview)
- API 参考：[`create_deep_agent()`](https://reference.langchain.com/python/deepagents/graph/create_deep_agent)

> **关于引用约定**：文中 `文件:行号` 基于当前仓库版本，随代码演进可能漂移；定位时以**符号名**为准。路径默认相对 SDK 包根 `libs/deepagents/deepagents/`。
>
> **关于 `openwiki/`**：该目录是自动生成的证据索引（已含大量 Mermaid），请勿手工编辑；需要更新时改源码/文档，让工作流重新生成。

---

## 1. 定位与三层结构

Deep Agents 不是新的运行时，而是构建在 LangChain 之上的**有主张的 harness（opinionated harness）**。理解问题时，先判断行为属于哪一层。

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

| 层 | 拥有什么 | 在本仓库中的位置 |
|---|---|---|
| LangGraph | 图执行、状态、检查点、流式、中断 | 依赖（安装的 `langgraph`） |
| LangChain | `create_agent()`、middleware 协议、agent loop | 依赖（安装的 `langchain`） |
| Deep Agents | 默认中间件栈、后端、子代理、技能、记忆、Profile | `graph.py`、`middleware/`、`backends/`、`profiles/` |

关键判断：**Deep Agents 不引入新运行时**。`create_deep_agent()` 最终调用 LangChain 的 `create_agent(...)` 生成图，再 `.with_config(...)` 注入 Deep Agents 元数据（`graph.py:1027-1049`）。

---

## 2. 模块地图

```mermaid
flowchart LR
    G["graph.py<br/>create_deep_agent / DeepAgentState"]
    MW["middleware/<br/>filesystem · subagents · summarization<br/>skills · memory · async_subagents · rubric …"]
    BE["backends/<br/>StateBackend · FilesystemBackend · CompositeBackend<br/>StoreBackend · LocalShellBackend · Sandbox …"]
    PF["profiles/<br/>harness（运行时行为）· provider（模型构造）"]
    AUX["_models.py · _tools.py · _excluded_middleware.py · _api/"]
    G --> MW
    G --> BE
    G --> PF
    G --> AUX
    MW --> BE
```

- `graph.py`：唯一装配点。负责解析模型、选 Profile、组装提示词与中间件栈、构建子代理，最后委托 `create_agent`。
- `middleware/`：所有 harness 行为的载体（文件工具、子代理、压缩、技能、记忆等）。
- `backends/`：文件、状态、Shell 执行的可插拔后端。
- `profiles/`：按 provider/模型调优 harness 的声明式配置。
- `_api/`、`_models.py`、`_tools.py`、`_excluded_middleware.py`：组装期的辅助逻辑（弃用、模型解析、工具描述改写、中间件排除）。

### 2.1 怎么读这张图

- **箭头 = 依赖**：`A --> B` 表示"代码上 A 依赖/使用 B"（import 或装配期调用），**不是**调用时序，也不是数据流。
- **`flowchart LR` 只是排版**：左→右不代表数据流向。执行时序见第 4 节，状态/文件流动见第 5 节。
- **粒度是"目录/模块簇"**：节点里的 `…` 表示未穷举。
- **无出边的叶子（`BE`、`PF`）是底层能力**，不反向依赖上层，避免依赖成环。

### 2.2 逐节点与逐边

| 节点 | 代表符号 | 职责 |
|---|---|---|
| **G** `graph.py` | `create_deep_agent`（`:296`）、`DeepAgentState`（`:77`） | 唯一装配点：解析模型/Profile、选 backend、拼提示词、建子代理、组中间件栈、调 `create_agent` |
| **MW** `middleware/` | 一组 `AgentMiddleware` | harness 行为的载体（文件、子代理、压缩、技能、记忆…） |
| **BE** `backends/` | `BackendProtocol`、各后端实现 | 文件/状态/执行的可插拔能力 |
| **PF** `profiles/` | `HarnessProfile`、`ProviderProfile` | 按 provider/模型调优 |
| **AUX** | `_models`/`_tools`/`_excluded_middleware`/`_api` | 装配期小工具 |

| 边 | 依据 | 含义 |
|---|---|---|
| `G → MW` | `graph.py:44-64` import 中间件 | 装配器依赖零件 |
| `G → BE` | `graph.py:42-43` import `StateBackend`/`BackendConsumer` | 选默认后端、注入后端 |
| `G → PF` | `graph.py:65` import harness profiles | 解析/应用 Profile |
| `G → AUX` | `graph.py:33-40` | 复用装配辅助 |
| `MW → BE` | 11 个 middleware 模块 import backends | 中间件经 backend 读写/执行 |

三个易误读点：

1. **不是调用图/时序图**：它不表达"先调谁后调谁"。
2. **`PF` 是合并简化**：harness 部分**直接 import**；provider 部分经 `_models.resolve_model` **间接**使用。
3. **外部依赖未入图**：`langchain`/`langgraph` 是 `G` 与 `MW` 的外部底座，聚焦仓库内部时省略。

### 2.3 AUX 辅助模块详解

这些是 `_` 前缀的**私有、无状态、装配期**辅助，不参与运行时循环，也不面向用户。

| 模块 | 职责 | 关键符号 |
|---|---|---|
| `_models.py` | 模型字符串 ↔ 实例的解析与检视 | `resolve_model:35`（`init_chat_model` + `apply_provider_profile`）、`get_model_identifier:60`、`get_model_provider:75`、`is_bedrock_model:122`、`model_matches_spec:146` |
| `_tools.py` | 工具输入的安全改写 | `_apply_tool_description_overrides:29`（copy-on-write；普通 callable 原样返回） |
| `_excluded_middleware.py` | Profile 排除中间件的校验/应用/审计 | `_validate_excluded_middleware_config:23`、`_apply_excluded_middleware:101`、`_verify_excluded_middleware_coverage:179` |
| `_api/` | 私有 API 适配层 | `_api/deprecation.py`：`deprecated`、`warn_deprecated`、`reset_deprecation_dedupe` |

- `_models` 是 `ProviderProfile` 的**消费方**（`_models.py:57`）。
- `_excluded_middleware` 的"必需脚手架"策略由 `graph.py` 持有并作为参数传入，模块本身只做通用过滤。
- `_api/` 集中 import 面，上游私有 API 改名/迁移时只改一处。

---

## 3. 构造阶段：`create_deep_agent` 装配六步

签名见 `graph.py:296-316`，返回 `CompiledStateGraph`。装配顺序如下：

```mermaid
flowchart TD
    S(["create_deep_agent"]) --> R["1 · 解析模型与 Harness Profile<br/>resolve_model → _harness_profile_for_model"]
    R --> B["2 · 解析 backend<br/>默认 StateBackend"]
    B --> P["3 · 组装系统提示词<br/>USER → BASE → SUFFIX"]
    P --> SA["4 · 构建子代理<br/>默认 general-purpose + 调用方声明"]
    SA --> ST["5 · 组装主栈<br/>base → core → user → tail → 排除"]
    ST --> CA["6 · create_agent(...) → .with_config(recursion_limit=9999)"]
    CA --> E(["CompiledStateGraph"])
```

对应代码：

1. **模型 + Profile**：`graph.py:644-671`。`model=None` 走废弃默认（`claude-sonnet-4-6`），否则 `resolve_model`。
2. **后端**：`graph.py:687`。未传入时默认 `StateBackend()`。内置中间件在**构造时**直接收到 `backend=`；`_bind_backend`（`graph.py:216-220`、`:688`）只对**调用方自定义**、实现 `BackendConsumer.bind_backend` 的中间件做注入。
3. **系统提示词**：`graph.py:690-699`。装配规则为 `USER → BASE → SUFFIX`（`graph.py:373-377`）：`USER` 是调用方的 `system_prompt`，`BASE` 仅当 Profile 定义 `base_system_prompt` 时非空，`SUFFIX` 是 Profile 的 `system_prompt_suffix`。传 `SystemMessage` 时会保留其 `cache_control` 标记。
4. **子代理**：`graph.py:716-921`。先处理调用方 `subagents`，再按需自动注入 `general-purpose`（`subagents.py:571`，注入逻辑 `graph.py:851-921`），除非 Profile 显式关闭或调用方已自供同名子代理。
5. **主中间件栈**：`graph.py:923-1007`（详见第 7 节）。
6. **委托 LangChain**：`graph.py:1027-1049`。`state_schema` 缺省为 `DeepAgentState`；`.with_config` 设置 `recursion_limit=9999` 与 `ls_integration: "deepagents"` 等元数据。

### 公共参数速查（`graph.py:296-316`）

| 参数 | 默认 | 作用 |
|---|---|---|
| `model` | `None`（废弃默认） | `BaseChatModel` 或 `provider:model` 字符串 |
| `tools` | `None` | 追加工具；**只增不减**内置工具 |
| `system_prompt` | `None` | 调用方指令（`USER`） |
| `middleware` | `()` | 按名替换/插入的调用方中间件 |
| `subagents` | `None` | 声明式 / 预编译 / 异步子代理 |
| `skills` | `None` | 技能源路径 |
| `memory` | `None` | `AGENTS.md` 记忆文件路径 |
| `permissions` | `None` | 文件系统权限规则 |
| `backend` | `None`（→`StateBackend`） | 文件/执行后端 |
| `interrupt_on` | `None` | 工具级人工中断配置 |
| `response_format` | `None` | 结构化输出 |
| `state_schema` | `None`（→`DeepAgentState`） | 图级自定义状态 |
| `context_schema` | `None` | 运行期不可变上下文 |
| `checkpointer` / `store` / `cache` | `None` | 透传给 LangGraph/LangChain |
| `debug` / `name` | `False` / `None` | 透传 |

---

## 4. 执行阶段：agent loop 与中间件介入点

LangGraph 驱动循环；中间件在多个位置介入，这是 Deep Agents 与"纯工具"最本质的区别。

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

要点：

- **`wrap_model_call` 是请求级拦截**：它能在模型看到请求之前过滤工具、注入提示词、裁剪/摘要消息（`middleware/__init__.py:15-33`）。
- **普通 `tools=` 回调做不到这些**：它们只在模型**选择调用**之后执行，无法改写工具列表或提示词。
- **`wrap_tool_call` 负责执行期策略**：文件权限、大结果驱逐、人工中断都在这里发生。

---

## 5. 状态与持久化

状态住在 LangGraph 里；Deep Agents 只做**扩展**，不另起炉灶。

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

- **对话状态**：`DeepAgentState` 把 `messages` 换成 `DeltaChannel(_messages_delta_reducer, snapshot_frequency=50)`，把长会话检查点增长从 O(N²) 降到 O(N)（`graph.py:77-80`）。
- **文件状态**：`FilesystemState.files` 同样用 `DeltaChannel(_file_data_delta_reducer, snapshot_frequency=50)`（`filesystem.py:1388-1392`）。
- **两类持久化要分清**：图状态/检查点来自 LangGraph（会话、中断、可恢复）；文件与记忆持久化来自 backend（默认 `StateBackend` 是 thread 级临时存储）。
- **状态合并**：`graph.py:1008-1010` 收集 `state_schema` 与各中间件贡献的 schema；`private_state_field_names` 收集私有键，避免其意外泄漏给子代理（`graph.py:1010-1014`）。

状态 schema 一览：

| schema | 字段 | 位置 | 说明 |
|---|---|---|---|
| `DeepAgentState` | `messages` | `graph.py:77-80` | `DeltaChannel` 线性增长 |
| `FilesystemState` | `files` | `filesystem.py:1388-1392` | `DeltaChannel` 存储文件 |
| `SummarizationState` | `_summarization_event`、`_summarization_session_id` | `summarization.py:230-243` | 私有字段，压缩事件与会话 id |
| `SkillsState` | `skills_metadata` | `skills.py:350` | 技能索引元数据 |
| `MemoryState` | `memory_contents` | `memory.py:88` | 载入的记忆内容 |
| `AsyncSubAgentState` | `async_tasks` | `async_subagents.py:259` | 异步任务句柄 |
| `RubricState` | 评分状态 | `rubric.py` | 评分中间件使用 |

> 经验法则：状态若只对某个中间件有意义，用该中间件自有的 `state_schema`；只有当工具或多个中间件需要共享时，才用图级 `state_schema`。

---

## 6. 工具面分层：模型"看到"的工具如何决定

模型可见工具是**多层叠加**的结果，排查"工具缺失/被拒"时要按层定位。

```mermaid
flowchart LR
    A["中间件注入内置工具<br/>filesystem / task / async"] --> MERGE["合并工具集"]
    B["调用方 tools=[]"] --> MERGE
    MERGE --> CAP["backend 能力过滤<br/>非 Sandbox 移除 execute"]
    CAP --> EXCL["profile.excluded_tools"]
    EXCL --> VIS["模型可见工具"]
    VIS -. "调用时判定" .-> PERM["执行期 FilesystemPermission<br/>allow / deny / interrupt"]
```

| 现象 | 先查哪层 |
|---|---|
| 工具**不存在** | 中间件是否注入、Profile 是否 `excluded_tools` 排除 |
| 工具存在但**报错/被拒** | backend 能力、文件系统权限规则 |
| 工具被**暂停** | `interrupt_on` / `permissions.mode="interrupt"` → `HumanInTheLoopMiddleware` |

重要区分：**权限不是可见性机制**。一个工具可能对模型可见，但其调用在执行期被 `deny` 或 `interrupt`（`filesystem.py:383-434`）。

---

## 7. 中间件体系（重点）

### 7.1 为什么用中间件而不是普通工具

`middleware/__init__.py:15-33` 给出了官方理由：中间件继承 LangChain 的 `AgentMiddleware`，覆写 `wrap_model_call()`，从而能在**每次模型请求发出前**拦截，实现：

- **动态过滤工具**：例如 backend 不支持执行时，`FilesystemMiddleware` 在调用期移除 `execute`。
- **注入系统提示**：`MemoryMiddleware`、`SkillsMiddleware` 每次调用都补上模型需要的使用说明。
- **变换消息**：`SummarizationMiddleware` 统计 token、截断旧参数、用摘要替换历史。
- **维护跨轮状态**：中间件可读写带类型的 state（如压缩事件）。

普通工具函数无法做到以上任何一点——它只**被模型调用**，不能在模型调用**之前**介入。

### 7.2 默认中间件栈顺序

主 agent 的组装顺序如下（`graph.py:924-1007`）。**顺序本身就是语义**，不能随意重排。

```mermaid
flowchart TD
    subgraph Base["Base scaffolding（core）"]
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

顺序的关键理由：

| 位置约束 | 原因 | 代码 |
|---|---|---|
| `SkillsMiddleware` 在 user/profile 之后 | 技能工具披露要看到**压缩后**的对话与实际调用的模型 | `graph.py:965-970` |
| `MemoryMiddleware` 在 prompt caching 之后 | 记忆更新会改系统提示；放后面避免破坏缓存前缀 | `graph.py:961-981` |
| `_ToolExclusionMiddleware` 最后 | 最后剥离工具名，自定义 `wrap_model_call` 无法恢复被排除的工具 | `graph.py:1004-1007` |
| `ModelRefusalMiddleware` 在尾部 | 让调用方 `ModelFallbackMiddleware` 先接住拒答 | `graph.py:989-990` |

### 7.3 Hook 契约与嵌套模型

所有中间件继承 LangChain `AgentMiddleware`（`graph.py:14-20`）。扩展点是 hook 方法 + 声明式的 `state_schema` / `tools` / `system_prompt` 属性 + `PrivateStateAttr` 私有字段。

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

| Hook | 时机 | 典型用途 |
|---|---|---|
| `before_agent` | 图开始 | 加载资源（skills / memory / async 注册） |
| `before_model` | 每次模型调用前 | 状态准备、pin 技能 |
| `wrap_model_call` | 包裹模型调用（可嵌套，外→内） | 改写请求：提示词、工具可见性、消息 |
| `after_model` | 每次模型调用后 | 响应处理、异步跳转 |
| `wrap_tool_call` | 包裹工具执行 | 权限、驱逐、中断 |
| `after_agent` | 图结束 | 清理、向父级上报 |

> 注意：`wrap_model_call` 的**列表序 = 外到内**。列表靠前的中间件在最外层，最先/最后各执行一次。

### 7.4 各中间件职责一览

| 中间件 | 默认 | 职责 | 主要 hook | 位置 |
|---|---|---|---|---|
| `FilesystemMiddleware` | **是（必需）** | 文件工具、权限、大结果驱逐 | `wrap_model_call` / `wrap_tool_call` | `filesystem.py:1910` |
| `SubAgentMiddleware` | 条件（默认注入 general-purpose，通常存在） | 注入 `task` 工具 | `wrap_model_call` | `subagents.py:1036` |
| `_ParentNotifierMiddleware` | 是 | 异步子代理向父级汇报 | `after_agent` / `wrap_model_call` | `_parent_notifier.py:30` |
| `SummarizationMiddleware` | 是 | 上下文压缩与历史卸载 | `wrap_model_call` | `summarization.py:621`（工厂 `:1922`） |
| `PatchToolCallsMiddleware` | 是 | 修补悬空 `tool_call` | `before_agent` | `patch_tool_calls.py:11` |
| `AsyncSubAgentMiddleware` | 条件（异步子代理） | 远程/后台任务工具 | `before_agent`/`after_model`/`after_agent` | `async_subagents.py:1560` |
| `SkillsMiddleware` | 条件（`skills`） | 技能索引与渐进披露 | `before_agent` / `wrap_model_call` | `skills.py:911` |
| `MemoryMiddleware` | 条件（`memory`） | 注入 `AGENTS.md` | `before_agent` / `wrap_model_call` | `memory.py:198` |
| `HumanInTheLoopMiddleware` | 条件（`interrupt`） | 人工审批中断 | LangChain 提供 | 依赖 `langchain` |
| `UnsupportedContentMiddleware` | 是 | 替换模型不支持的多模态块 | `wrap_model_call` | `unsupported_content.py:117` |
| `ModelRefusalMiddleware` | 是 | 拒答处理 | LangChain 提供 | 依赖 `langchain` |
| `_ToolExclusionMiddleware` | 条件（`excluded_tools`） | 最终剥离被排除工具 | `wrap_model_call` / `wrap_tool_call` | `_tool_exclusion.py:34` |

### 7.5 自定义与保护

- **按名替换**：`create_deep_agent(middleware=[...])` 中，`.name` 与栈内同名的项**原位替换**，顺序不变；新项插在 core 之后、tail 之前（`graph.py:223-263`）。
- **必需脚手架不可移除**：`_REQUIRED_MIDDLEWARE` 锁定 `FilesystemMiddleware` 与 `SubAgentMiddleware`（`graph.py:266-281`）。`HarnessProfile.excluded_middleware` 若试图排除它们会抛 `ValueError`，避免"静默降级"的 agent。
- **两次排除**：在拼接用户中间件前后各做一次 `_apply_excluded_middleware`，保证排除在最终栈上稳定生效（`graph.py:991-1003`）。
- **Filesystem 权限冲突**：替换 `FilesystemMiddleware` 时若携带与 agent 冲突的非空权限规则，直接抛 `ValueError`（`graph.py:251-255`）。

### 7.6 三个角色的分工：middleware / backend / plain tool

理解扩展点时，先分清三者：

| 层 | 回答的问题 | 判定关键词 |
|---|---|---|
| **middleware** | 每次请求边界上"能看到什么、被告知什么、放不放行" | 改写提示/工具/消息、拦截、压缩、委派、审批 |
| **backend** | "东西落在什么介质上、用什么执行" | 读/写/删/搜、`execute`、磁盘/状态/Store/沙箱 |
| **plain tool** | 一个自足、无状态的小功能 | 无需请求期介入、无需跨轮状态 |

两个常见澄清：

- **"用户功能 = middleware" 不准确**：用户功能还来自普通 `tools=[]`，以及**经中间件暴露的 backend 能力**（如 `execute`）。
- **"OS 交互 = backend" 大致对，但要放宽**：backend 是"存储/执行 substrate"，也涵盖非 OS 的（`StateBackend`/`StoreBackend`/云沙箱）；而对 OS 访问"放不放行"属于 middleware。

**谁在消费 backend**：只有需要存储/执行的中间件持有 backend（构造参数传入）：

| 消费 backend 的中间件 | 用途 |
|---|---|
| `FilesystemMiddleware`（`filesystem.py:2069`） | 读写/检索文件、执行 |
| `SubAgentMiddleware`（`subagents.py:1112`） | 把 backend 传给子代理 |
| `SummarizationMiddleware`（`summarization.py:780`） | 卸载历史 |
| `SkillsMiddleware`（`skills.py:1071`） | 读 `SKILL.md` |
| `MemoryMiddleware`（`memory.py:258`） | 读 `AGENTS.md` |

不消费 backend 的：`PatchToolCalls`、`UnsupportedContent`、`PromptCaching`、`ToolExclusion`、`ParentNotifier`、`HumanInTheLoop`、`ModelRefusal`、`Rubric`、`AsyncSubAgent`。**backend 是被动的**——它单独不给模型任何能力，是中间件把能力包装成工具/提示暴露出去。

### 7.7 各中间件逐项参考

**默认栈**

- `FilesystemMiddleware`（`filesystem.py:1910`）：注入文件工具（`ls/read_file/write_file/edit_file/delete/glob/grep`），沙箱时加 `execute`；大结果驱逐。参数：`backend`（默认 `StateBackend`）、`tool_token_limit_before_evict=20000`、`human_message_token_limit_before_evict=50000`、`max_execute_timeout=3600`、`grep_max_count=1000`、`permissions`、`offload_binary_content`。Hook：`wrap_model_call`、`wrap_tool_call`。
- `SubAgentMiddleware`（`subagents.py:1036`）：注入 `task` 工具；隔离子代理、返回干净摘要；默认自动注入 `general-purpose`。Hook：`wrap_model_call`。
- `SummarizationMiddleware`（实现 `summarization.py:621`）：超阈值压缩，并把历史卸载到 `/conversation_history/{session_id}.md`。参数：`model`、`backend`、`trigger`、`keep`（默认保留 20 条）、`token_counter`、`summary_prompt`、`truncate_args_settings`、`summarizer`。状态：`_summarization_event`。
- `PatchToolCallsMiddleware`（`patch_tool_calls.py:11`）：`before_agent` 修补悬空的 `tool_call`（补合成 `ToolMessage`）。
- `UnsupportedContentMiddleware`（`unsupported_content.py:117`）：`wrap_model_call` 按 `model.profile` 把不支持的多模态块替换为文本提示；线程保留原内容；须放最末。
- `_LazyAnthropicPromptCachingMiddleware`（`_prompt_caching.py:25`）：惰性加载 Anthropic 缓存中间件，仅对 Anthropic 模型生效；`name` 伪装为 `AnthropicPromptCachingMiddleware`。

**条件启用**

- `AsyncSubAgentMiddleware`（`async_subagents.py:1560`）：远程/后台异步子代理（Beta），立即返回 task id；task 存于 `async_tasks`。参数：`async_subagents`（`name/description/graph_id`、可选 `url`）、`update_strategy`∈{interrupt,enqueue}、`mode`∈{isolated,fork}。
- `SkillsMiddleware`（`skills.py:911`）：从 `sources` 读技能，索引注入系统提示、按需展开；支持 `pinned_skills`、`include_tools`。状态：`skills_metadata`（置 `None` 可强制重载）。
- `MemoryMiddleware`（`memory.py:198`）：读 `AGENTS.md` 到 `memory_contents` 并注入提示；`add_cache_control` 为 Anthropic 加第二个缓存断点；`system_prompt` 须含 `{agent_memory}`。
- `_ParentNotifierMiddleware`（`_parent_notifier.py:30`）：异步子代理结束后唤醒父 run；无父引用空转。
- `_ToolExclusionMiddleware`（`_tool_exclusion.py:34`）：最后一个剥离被排除工具；执行期再拒一次以保持一致；非安全边界。

**LangChain 内建**

- `HumanInTheLoopMiddleware`：按 `interrupt_on` / `permissions.mode="interrupt"` 在执行前暂停审批。
- `ModelRefusalMiddleware`：处理模型拒答；放尾部以便调用方 `ModelFallbackMiddleware` 先接住。

**可选**

- `RubricMiddleware`（`rubric.py:491`）：仅在 state 传 `rubric` 时激活，用评分子代理按标准迭代；`max_iterations` 控制上限。

---

## 8. 设计理念与范式（重点）

> 每个理念按固定结构展开：**是什么 → 为什么 → 代码在哪 → 取舍**。

### 8.1 中间件即插件（Middleware as first-class extension）

- **是什么**：行为不是写死在图里，而是以 `AgentMiddleware` 形式组合；调用方可按名替换或插入。
- **为什么**：把"能力"与"装配"解耦。默认栈提供长任务智能体所需的一切，应用层只在其上增量定制，无需重建 harness。
- **代码**：`wrap_model_call` 拦截（`middleware/__init__.py:15-33`）；按名替换（`graph.py:223-263`）；必需脚手架保护（`graph.py:266-281`）。
- **取舍**：插件化带来强扩展性，但**顺序敏感**——栈序即语义（见 7.2），自定义中间件要理解自己落在哪一段。

### 8.2 文件系统即状态（Filesystem-as-state）

- **是什么**：默认 `StateBackend` 把文件直接写进 LangGraph 的 `files` 状态通道，随 checkpointer 自动持久化，无需外部存储。
- **为什么**：长任务智能体天然需要"草稿纸"——写计划、存中间产物、读回上下文。把文件当状态，省去额外基础设施，且天然随会话恢复。
- **代码**：`StateBackend`（`state.py:38-48`）通过 `CONFIG_KEY_READ`/`CONFIG_KEY_SEND` 读写 `files` 通道，dict-merge reducer 只写变更（`state.py:57-119`）；`FilesystemState.files` 用 `DeltaChannel`（`filesystem.py:1388-1392`）。
- **取舍**：默认是 **thread 级临时存储**，不跨会话。需要跨线程或落盘时，换 `FilesystemBackend` / `StoreBackend`，或用 `CompositeBackend` 按路径前缀路由。

### 8.3 上下文工程与卸载（Context engineering & offloading）

- **是什么**：当上下文将满，`SummarizationMiddleware` 把被驱逐的历史**卸载成 Markdown 文件**（`/conversation_history/{session_id}.md`），在状态里只保留摘要与最近消息。
- **为什么**：长任务会撑爆窗口；直接丢弃信息会丢可追溯性。卸载到"文件系统"既压缩了提示词，又保留了可回查的完整记录。
- **代码**：卸载路径（`summarization.py:44-49`、`:784`）；事件记录 `_summarization_event`（`summarization.py:230-243`）；工厂 `create_summarization_middleware`（`summarization.py:1922`）。另有二进制/blob 卸载与工具结果驱逐（`filesystem.py:3954` 的 `wrap_tool_call`）。
- **取舍**：压缩会引入一次模型调用与摘要质量风险；阈值与保留策略需要按模型窗口调参。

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

### 8.4 双 Profile 分层（Provider vs Harness）

- **是什么**：`ProviderProfile` 决定**如何构造模型**，`HarnessProfile` 决定**运行时行为**（提示词后缀、`extra_middleware`、`excluded_tools`、`excluded_middleware`）。
- **为什么**：同一 harness 要适配不同 provider/模型。把"模型构造"与"行为调优"拆开，避免相互污染，也便于按精确模型覆盖。
- **代码**：`HarnessProfile`（`harness_profiles.py:483`）字段 `base_system_prompt:544`、`system_prompt_suffix:561`、`excluded_tools:613`、`excluded_middleware:629`、`extra_middleware:690`；`register_harness_profile`（`:980`）；合并逻辑（`:1284-1292`）。
- **取舍**：Profile 能力越强，调试越需要先确认"当前命中哪个 Profile"——排查时先打印 `_harness_profile_for_model` 的结果。

Profile 的注册与合并要点：

- **键**：provider 级（`"openai"`）或精确模型（`"openai:gpt-5.4"`；模型名可含冒号如 `"ollama:glm-5.2:cloud"`，只有第一个冒号是分隔符）。
- **为什么分两支**：
  1. **阶段不同**：`ProviderProfile` 在 `resolve_model` 里、模型实例化**之前**；`HarnessProfile` 在实例化**之后**、装配 agent 时。
  2. **关注点与数据结构不同**：前者是 `init_chat_model` kwargs + `pre_init` 副作用 + env 派生（含不可序列化 callable）；后者是提示词、工具排除、中间件、子代理配置（有可序列化子集 `HarnessProfileConfig`）。
  3. **合并语义不同**：前者 kwargs 逐键覆盖、`pre_init`/工厂**链式执行**（`_merge_provider_profiles`）；后者单值字段覆盖或保留、集合字段取并集。
- 一句话：**`ProviderProfile` 管"模型怎么造"，`HarnessProfile` 管"agent 怎么跑"**，同一键下各管一段。

### 8.5 隔离式子代理委派（Subagent delegation）

- **是什么**：主 agent 通过 `task` 工具把子任务委派给子代理；子代理在**隔离上下文**中运行，只把**干净摘要**回传，不回灌内部消息。
- **为什么**：子任务往往需要大量探索，若把全部中间过程塞回主上下文会迅速耗尽窗口。隔离 + 摘要让主 agent 保持聚焦。
- **代码**：`SubAgent` 规格（`subagents.py:121`，`name`/`description` 必填）；`CompiledSubAgent`（`:274`）；`task` 工具（`_build_task_tool` `:741`）；`SubAgentMiddleware`（`:1036`）；状态交换排除 `_EXCLUDED_STATE_KEYS`（`:452`）。
- **取舍**：摘要会丢细节；若子任务需要父级上下文，用实验性的 `mode="fork"`（`subagents.py:121-130`）——它复用父对话与缓存前缀，但会增加耦合与成本。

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

### 8.6 工具面与权限分离（Visibility ≠ Executability）

- **是什么**：**工具可见性**（模型能否看到）与**可执行性**（调用是否被允许/中断）是两套机制。
- **为什么**：把"看得到"与"做得到"解耦，既能让模型了解能力全貌，又能在执行期实施细粒度安全策略。
- **代码**：`FilesystemPermission`（`filesystem.py:383-434`）按 `operations`/`paths`/`mode`（`allow`/`deny`/`interrupt`）在**工具级**判定；`interrupt` 自动装配 `HumanInTheLoopMiddleware`（`graph.py:982-987`）。
- **取舍**：可见但被拒会让模型"试错"；可用 `excluded_tools` 收紧可见面，或与权限规则配合使用。

### 8.7 技能渐进披露（Progressive disclosure）

- **是什么**：技能先以"名称 + 描述"的索引注入系统提示，模型按需再加载完整说明/工具。
- **为什么**：避免一次性把大量技能全文塞进提示词，节省上下文并降低噪声。
- **代码**：`SkillsMiddleware`（`skills.py:911`）、`SkillsState.skills_metadata`（`skills.py:350`）；排在 user/profile 之后以看到压缩后的对话（`graph.py:965-970`）。
- **取舍**：多一次"选择—加载"往返；技能描述质量直接影响模型是否正确选用。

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

---

## 9. 后端体系

文件、状态与 Shell 执行都经由后端抽象；backend 决定了"东西存在哪里、能不能执行"。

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

| 后端 | 存储位置 | 执行 | 典型用途 |
|---|---|---|---|
| `StateBackend` | LangGraph `files` 状态 | 否 | 默认、thread 级草稿 |
| `FilesystemBackend` | 本地磁盘（`root_dir`） | 否 | 直接映射磁盘 |
| `StoreBackend` | LangGraph Store | 否 | 跨 thread 持久 |
| `CompositeBackend` | 按路径前缀路由到子后端 | 视路由 | 混合存储 |
| `LocalShellBackend` | 本地 | 是 | 本地执行 |
| `LangSmithSandbox` | 远程沙箱 | 是 | 隔离执行 |

协议定义见 `backends/protocol.py`：`BackendProtocol:404`（`ls:436`、`read:454`、`grep:499`、`glob:598`、`write:659`、`edit:685`、`delete:722`、`upload_files:754`、`download_files:786`）、`BackendConsumer:810`（`bind_backend:817`）、`SandboxBackendProtocol:904`（`execute:921`）。

### 9.1 各后端参数与注意事项

- `StateBackend`（`state.py:38`）：经 `CONFIG_KEY_READ/SEND` 读写 `files` 通道，同一 superstep 读己之写；thread 级、零外部依赖。
- `FilesystemBackend`（`filesystem.py:92`）：`root_dir`、`virtual_mode=True`（默认阻止 `..`/`~`/越界绝对路径）、`max_file_size_mb=10`；直连主机，注意密钥泄露。
- `StoreBackend`（`store.py:111`）：`namespace` 工厂（禁止通配符）做按用户/按助手隔离；`store` 缺省用 `get_store()`。
- `CompositeBackend`（`composite.py:228`）：按**最长路径前缀**路由到子后端，未命中走 `default`；`artifacts_root` 指定中间件产物根。
- `LocalShellBackend`（`local_shell.py:256`）：`FilesystemBackend` + 宿主 shell，无隔离/无资源限制；强配 HITL，仅可信本地/CI。
- `BaseSandbox`（`sandbox.py:1587`）：抽象 `execute()`，其余文件操作在其上实现；`grep_exclude_dirs`（默认跳过 `.git`）、`enable_capture_offload`。子类需实现 `execute/upload_files/download_files/id`。
- `LangSmithSandbox`（`langsmith.py:56`）：包装 LangSmith 沙箱；`enable_capture_offload=True`；默认超时 30 分钟，异步客户端缓存复用。
- `ContextHubBackend`（`context_hub.py:101`）：存进 LangSmith Hub agent repo（`owner/name`），持久远程；已导出但未入图。

---

## 10. 规格说明（行为契约）

本节把实现中**稳定的行为约束**抽成可核对的规格，便于评审与回归测试。

### 10.1 状态 schema 规格

- `state_schema` 必须是 `DeepAgentState` 的 `TypedDict` 子类，以保留 `messages` 的 `DeltaChannel` reducer（`graph.py:564-567`）。
- 图级 schema 会与中间件贡献的 schema 合并（`graph.py:1008-1010`）。
- 私有字段（`PrivateStateAttr`）不得泄漏给子代理；子代理状态交换会排除私有键（`graph.py:1010-1014`、`subagents.py:852`）。
- 并行 `task` 写同一自定义字段时必须带 reducer，否则报 `InvalidUpdateError`（`graph.py:580-582`）。

### 10.2 中间件栈不变量

1. 栈内每个中间件 `.name` **唯一**（LangChain 约束）。
2. `FilesystemMiddleware`、`SubAgentMiddleware` **不可被排除**（`graph.py:266-281`）。
3. 用户中间件默认落在 core 之后、tail 之前；同名则原位替换（`graph.py:223-263`）。
4. `_ToolExclusionMiddleware` 必须在最后，确保排除工具无法被恢复（`graph.py:1004-1007`）。
5. `excluded_middleware` 的每个条目必须至少匹配一次，否则抛 `ValueError`（`graph.py:1015-1025`）。

### 10.3 后端协议规格

- 所有后端实现 `BackendProtocol` 的 `ls/read/write/edit/delete/glob/grep`（同步）及 `upload_files/download_files`。
- 支持 Shell 的后端额外实现 `SandboxBackendProtocol.execute`；非沙箱后端向 `execute` 返回错误信息（`graph.py:319-327` 文档）。
- 通过 `BackendConsumer.bind_backend` 注入后端，组装期完成（`graph.py:216-220`）。
- `glob` 对非法 pattern 返回 `GlobResult(error=...)` 而非抛出（`state.py:292-324`）。

### 10.4 子代理规格

- 三种形态：`SubAgent`（声明式）、`CompiledSubAgent`（预编译）、`AsyncSubAgent`（远程/异步）（`graph.py:455-494`）。
- 声明式子代理被 `task` 工具调用；默认自动注入 `general-purpose`，除非关闭或调用方自供。
- 声明式子代理默认继承父级 `interrupt_on`、`permissions`、`tools`；显式字段覆盖继承（`graph.py:739-745`、`:816-845`）。
- `CompiledSubAgent` / `AsyncSubAgent` **不继承**父级 `interrupt_on` 与 `state_schema`（`graph.py:554-590`）。

### 10.5 权限与人工中断规格

- `FilesystemPermission` 规则按声明顺序求值，**首个匹配生效**；无匹配则放行（`graph.py:513-514`）。
- `mode` 取 `allow` / `deny` / `interrupt`（`filesystem.py:391-407`）。
- 存在 `interrupt` 规则时自动装配 `HumanInTheLoopMiddleware`，并与 `interrupt_on` 合并（用户条目优先）（`graph.py:510-534`、`:982-987`）。
- 权限作用于内置文件工具的**工具层**，不作用于 backend 直接调用（`graph.py:531-534`）。

### 10.6 不变量清单（Invariants）

- `messages` 使用 `DeltaChannel`，检查点增长为 O(N)（`graph.py:77-80`）。
- 默认后端为 `StateBackend`，文件随会话检查点持久化（`graph.py:687`）。
- 图配置 `recursion_limit=9999`，并打上 `ls_integration=deepagents`（`graph.py:1040-1049`）。
- 必需的脚手架中间件不可通过 Profile 排除，防止静默降级。

---

## 11. 关键入口速查

| 想了解 | 看这里 |
|---|---|
| agent 如何装配、中间件顺序、提示词拼装 | `graph.py`（`create_deep_agent` `:296`，栈 `:924-1007`） |
| 中间件为何存在、如何选型 | `middleware/__init__.py:15-33` |
| 文件工具、权限、结果驱逐 | `middleware/filesystem.py`（`FilesystemPermission:383`、`FilesystemState:1388`、`FilesystemMiddleware:1910`） |
| 子代理与 `task` 工具 | `middleware/subagents.py`（`SubAgent:121`、`_build_task_tool:741`、`SubAgentMiddleware:1036`） |
| 上下文压缩与卸载 | `middleware/summarization.py`（`SummarizationState:230`、工厂 `:1922`） |
| 技能与记忆 | `middleware/skills.py:911`、`middleware/memory.py:198` |
| 异步子代理 | `middleware/async_subagents.py:1560` |
| 后端协议与实现 | `backends/protocol.py`（`:404`/`:810`/`:904`）、`backends/__init__.py` |
| Profile 调优 | `profiles/harness/harness_profiles.py`（`HarnessProfile:483`）、`profiles/provider/` |

---

## 12. 维护提示

- 修改中间件顺序前，先确认是否触碰 7.2 的顺序约束；顺序即语义。
- 新增状态字段时，优先放在中间件自有 `state_schema`，避免污染图级状态与子代理。
- 引用本文档的行号会随重构漂移；以符号名与文件为准，必要时同步更新。
- 需要面向用户的可配置项说明，去 `docs.langchain.com` 与 API 参考，不要在本文件里重复配方。
