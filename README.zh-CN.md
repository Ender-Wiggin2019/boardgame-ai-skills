<p align="center">
  <img src="assets/banner.svg" alt="Board Game AI Skills — 桌游、强化学习与 Agent Skill 族" width="100%" />
</p>

# Board Game AI Skills（通用桌游 AI 训练 Skill 族）

[English](README.md) | 简体中文

一套可扩展、跨平台的**通用桌游 AI 训练 Agent Skill 族**，覆盖从经典棋类（国际象棋、围棋、黑白棋）、轻中度现代德式（Azul、Splendor、Cascadia、车票之旅、卡坦岛）、非完全信息牌类（德州扑克、麻将、出牌组合纸牌、花火），到重度多人德式、千卡级集换式卡牌（TCG）、Roguelike 牌库构筑与多人自走棋的完整复杂度谱系。

整套 Skill 将多类复杂桌游 AI 工程经验抽象沉淀为**通用方法论、强制工程门禁与零依赖 Python 工具脚本**，不含任何具体项目的私密耦合，开箱即用且易于持续扩展。

---

## 包含的 Skill

| Skill 名称 | 角色定位 | 核心能力 |
|---|---|---|
| **`boardgame-ai-architect`** | 强观点架构师 & 技术选型决策器 | 自动探测本机算力档位（`probe_hardware.py`）；审计引擎集成与回放质量；强制校验策略信息边界与 CTDE；遵循**强倾向五路线原则（`Q1 -> Q5`）**，主动否决常见误区（如对轻量双人桌游乱用围棋大锤、对 CPU 重度游戏幻想深层 RL）并锁定**唯一首选路线与 Day-1 `P0` 技术栈**（`recommend_stack.py`），直连配套**实战案例手册**（`references/case-studies.md`）。 |
| **`boardgame-ai-trainer`** | 训练执行、排障与诊断教练 | 读取 `ai-blueprint.json` 并直达唯一指定的 `selected_recipe_section` 与**配套 M0–M4 训练排障案例**（`references/case-studies.md`），严控 Day-1 仅落地 `P0` 闭环，内置配对评测样本量、Wilson 95% CI、SPRT、样本复用率、无偏去噪价值面板与训练日志审计（`eval_power.py`）及吞吐/磁盘预算（`throughput_budget.py`）。 |

---

## 强倾向五路线选型方法论（`Q1 -> Q5` 顺序决策，命中即锁定）

不再把 20 种算法平等摊开让人迷茫，整套 Skill 将所有桌游 AI 收敛为**五条高确定性核心路线**，按顺序回答 5 个是非题，**第一个“YES”直接锁定路线**：

```text
Q1. 缺少忠实的无头规则引擎（仅 UI 插件 / 未经校验的近似重写）？
    └─ YES ──► BLOCKED：先完成 M0 编译型无头引擎 + 100% 规则一致性门禁，禁止开训。

Q2. 唬牌/混合策略均衡 或 纯合作默契推理 是核心机制？
    └─ YES ──► 路线 4 — 均衡与信念学习（MCCFR/DeepCFR/ReBeL 或 OBL/Other-Play）        [Case 6]

Q3. 时间预算仅数小时，或目标仅为休闲/俱乐部级，或重度/千卡桌游仅限纯 CPU / 零服务器浏览器？
    └─ YES ──► 路线 5 — 务实零 GPU 快轨（有界前瞻 + CMA-ES / 离线 GBDT + 微型 MLP）       [Case 7]

Q4. 双人对战 + 回合内确定 + 分支因子 <= 80（非大型空间围地棋盘）？
    └─ YES ──► 路线 1 — 搜索 + L1/L2 缓存微型 NNUE（Alpha-Beta LMR/RFP/FP + <30KB int16） [Case 1]

Q5. 树搜索失效或卡死 RL 吞吐（卡池 >100、局步 >200、实时 <100ms 倒计时、多人高随机骰牌、组合出牌，或多实体 3–4 人重度德式）？
    ├─ YES ──► 路线 3 — 高吞吐直接策略 RL（原子实体表 / 解耦批量 PPO + CTDE/CRN 或 DMC）  [Case 4, 5]
    └─ NO  ──► 路线 2 — 神经引导 MCTS / KataGo 范式（KataGo / 紧凑型 AlphaZero / IS-MCTS） [Case 2, 3]
```

### 7 个端到端典型案例手册（可供直接学习与对照）
- **选型推演与避坑反驳案例集**：[skills/boardgame-ai-architect/references/case-studies.md](skills/boardgame-ai-architect/references/case-studies.md) — 逐案演示 `Q1 -> Q5` 决策链、如何明确拒绝诱人但错误的方案、可复现 CLI 命令与 Day-1 `P0` 最小闭环。
- **M0–M4 训练执行与排障突破案例集**：[skills/boardgame-ai-trainer/references/case-studies.md](skills/boardgame-ai-trainer/references/case-studies.md) — 还原真实工程坑位（行棋方视角锯齿 Bug、L3 置换表内存墙、18× 样本复用记忆化、260 万样本 `log-audit` 假平台期、4 人局 200 局噪声陷阱、异步长局早段样本静默丢弃、落子前 `argmax` 监督蒸馏掉分、强推流派与 CVaR 避险陷阱）与实测突破手段。

### 四支柱架构与参数规模总谱（什么时候**不要**默认上 Transformer）

经过真实超人级桌游 AI 验证的最佳实践表明，制胜关键从来不是盲目堆参数量，而是让**引擎 × 规模 × 参数架构 × 训练方法**精准对齐，把算力转化成最高纯度的搜索深度或自博弈吞吐：

| 游戏规模区间 | 合理参数量 | 实证最优架构（是否该用 Transformer） | 硬件与周期 | 规避的经典大坑 |
|---|---|---|---|---|
| **轻量双人战术 / 拿取德式**（分支 `<=80`） | **`1万–5万`**（`<30–100 KB int16`） | **L1/L2 缓存微型 `int16` NNUE** + Alpha-Beta（`LMR/RFP/FP` + `~4 MB` L3 置换表 + $k!$ 规范化排序）。**严禁乱上 Transformer / 围棋 ResNet。** | 笔记本**纯 CPU**（千万节点/秒），**3–7 天** | 围棋大锤陷阱、盲目加宽叶节点网（速度掉 22–44% 导致等时 Elo 倒退） |
| **紧凑型 2–4 人公开德式 / 浏览器 WASM**（输入 `<=300`） | **`30万–70万`** | **无归一化残差 MLP**（`4×256`）+ 紧凑型 AlphaZero + 精确评估 Memo。除非饱和诊断触发，**不上 Transformer**。 | **纯 CPU** 或单卡 GPU，**2–7 天** | BatchNorm 漂移、Python 逐节点调用、滚动冠军池虚高 Elo |
| **大型双人空间围地棋盘**（围棋、Hex） | **`100万–4000万`** | **空间 ResNet + Global Pooling**（KataGo 范式）。**不优先用纯 Transformer。** | **1–4 卡 GPU**，**数天–数周** | 仅胜负二值标签的朴素 AZ（慢 5–20 倍） |
| **重度多实体 3–4 人现代德式**（50–300 实体、延迟计分） | **单角色 `150万–400万`**（正交四网，绝非 800万+ 单体巨兽） | **轻量 `1–2` 层原子实体表 Transformer** + 原始 `asinh` 线性跳连（主策略与仅限根节点的相对裁判）+ 推演端改用 **NNUE 式增量累计和单网多风格 MLP-Mixer**（推演内禁用注意力！）。 | **单张消费级 GPU 或 32–64 GB MPS**，**4–7 天** | 单体全能网、搜索锁死 ExIt、TD 自评、强推高分流派、CVaR 避险、`argmax` 监督蒸馏 |
| **超大规模卡池 TCG / 牌库构筑 / 8 人自走棋**（250–10,000+ 卡） | **`500万–4000万`** | **深层 `6–8` 层实体集合 Transformer + 动态候选打分** + 异步分段 PPO + CTDE / 现实校准对手库。 | **T3 工作站卡 / T4 多卡集群**，**1–3 周** | 逐卡硬编码 if/else、整局提交早段样本静默丢失、8 人闭门自博弈 |

### 明确砍掉的过时/冗余套路（默认**不要**再做）

为避免把算力和研发周期浪费在听起来高级、实则没必要甚至倒扣分的历史套路上，本 Skill 经第一性原理重推后明确**裁剪或严控边界**：
- **小样本人类棋谱 SL + KL 锚定（`<5,000` 局）**：几百到一两千局带噪人类数据留作零成本的**外部 OOD 测试集**即可，直接纯零自博弈更强更干净（仅在零 GPU 或已有 `>=5,000–10,000+` 高质量专家对局时才做 SL 冷启，且 RL 超过 SL 后立刻撤掉 KL 锚）。
- **两级 BC 动作提议器 + 35/65 CRN-GRPO 混血**：已被**因子化词文法一次输出**与**千桌无搜索批量 PPO**（5 万–25 万局/小时）彻底替代，不再截断动作空间或拖慢主自博弈。
- **默认给所有隐藏信息桌游硬上 CTDE `PrivCritic` 与多头辅助汤**：在 40–150 步数值计分德式里，规则结算分 + 4 家连续终局分已自带稠密信号，无需双编码器维护和 6 个辅助头互相扯皮（仅在 400–1,000 步 `T4B`/麻将极端方差，或纯胜负二值围棋里按需启用）。
- **零初始化“网络外科手术”与全员集成蒸馏**：当现代纯 CPU NNUE 或单卡无搜索 PPO 只要 **3–7 天**就能从头练透，干净重训远胜缝缝补补（仅保留给多周补丁迭代的 `T4B` 在线服务游戏）。
- **“先写 800 维手工特征跑 MLP，M3 再推倒重写实体表”**：紧凑小棋盘（`<=300` 输入）永远留在 NNUE/MLP；重度多实体德式从 Day 1 直接上无损原子实体表。
- **已实证负收益的经典误区**：强推高分流派先验（因果倒置）、CVaR/最差四分之一悲观选招、推演 `argmax` 监督抄答案、延迟计分德式做 TD 自评、删除旧世代数据（纯精英数据陷阱）、`arctan` 饱和限幅、盲追全局绝对 MAE、以及多轮反事实/裁判训练不落盘重复在线推演。

---

## 覆盖的全复杂度选型谱系

- **T0 — 小型完全信息抽象棋**（井字棋、四子棋、黑白棋、西洋跳棋）：位棋盘 + Alpha-Beta + L3 适配置换表，或轻量 AlphaZero。
- **T1 — 中大型完全信息经典棋类**：
  - 战术密集型（国际象棋、象棋、将棋）：Alpha-Beta（LMR/RFP/FP + L3 适配置换表）+ **NNUE**（等墙钟时间定律、50/50 混合标签、多样性历史样本池）。
  - 空间/大分支型（围棋、Hex 等）：**KataGo 范式**（Global Pooling、Playout Cap Randomization、归属/分差辅助头、策略目标剪枝）与 **Gumbel AlphaZero**。
- **T2A / T2B — 轻中度现代德式**（Azul、Splendor、Cascadia、车票之旅、卡坦岛）：双人战术型首选 **微型 L1/L2 缓存量化 NNUE（`<30 KB int16`，纯 CPU 千万节点/秒）+ Alpha-Beta（LMR/RFP/FP + L3 适配 ~4 MB 置换表）**；数小时速成选 Expectimax/MCTS + **CMA-ES**；3–4 人或零启发式选**纯 CPU / 单卡紧凑型 AlphaZero**（编译型前向推理 + 无归一化残差 MLP + 发牌前边界截断 + 精确评估 Memo + 保守型精确残局证明与跨边界两阶段精炼）；高随机/隐藏目标选矢量环境 **Maskable PPO**。
- **T3A / T3B — 非完全信息均衡与组合牌类**：强唬牌/均衡类采用 **MCCFR / DeepCFR / ReBeL**（规避天真确定化 MCTS 的策略融合缺陷）；纯合作推理类采用 **OBL / Other-Play + SPARTA**；海量组合出牌采用 **DMC（深度蒙特卡洛）** 或 **大规模 SL + 特权/先知辅助 + PPO**。
- **T4A — 重度多人现代德式**：零 GPU 强前瞻搜索 + **GBDT / 微型 MLP**；**无损原子实体表 + 原始线性直连**（零手工策略特征、1–2 层自注意力）+ **完整因子化命令一次输出（整条指令单次 PPO Clip）**；**正交四角色解耦**（MCTS/SL 冷启 → 脱离树搜索的千桌级大批量 On-Policy PPO、纯终局残余分与非饱和/微凸收益 + 50/50 多性格冻结对手池 → 离线缓存的**同发牌反事实策略梯度精修** → **仅限根节点的同决策去均值 Afterstate 裁判 + 合法后续菜单交叉注意力修正** → **NNUE 式增量累计和单网多风格推演网**驱动的双速渐进多世界淘汰推演，1→32 世界期望均值选招、回合内双动联合配对）。
- **T4B — 超大规模卡池 TCG、Roguelike 构筑与自走棋**：无头剥离官方本体或**声明式正交卡牌 IR + 编译型内核**；**实体集合 Transformer + 动态候选打分**；**异步分段 PPO + 双优势链 GAE + CTDE**；**现实校准对手库**；同架构集成蒸馏与关键节点决策期搜索。
- **跨层级通用专项 — 卡牌驱动类游戏方法论**（`card-driven-architecture.md` / `card-driven-training.md`）：覆盖从几十张到数千张异质卡牌的四段式卡牌表征契约（`CardID + 静态属性 + 动态上下文/公开后果预计算 [+ 规则文本嵌入]`）、实体集合动态候选打分、抽牌运气三板斧降方差（信息边界单测 + CTDE + 同种子 CRN）、以及构筑与打牌双时间尺度信用分配。

---

## 安装方式

本仓库采用多平台通用的 Multi-Skill Plugin 发布结构，每个子 Skill 目录均 **100% 自包含**（单独安装任意一个 Skill 均无断链）：

### 1. 通用 CLI（`skills.sh` / Vercel Skills）

```bash
# 安装整套 Skill 族
npx skills add Ender-Wiggin2019/boardgame-ai-skills

# 或仅安装单个 Skill
npx skills add Ender-Wiggin2019/boardgame-ai-skills --skill boardgame-ai-architect
npx skills add Ender-Wiggin2019/boardgame-ai-skills --skill boardgame-ai-trainer
```

### 2. Antigravity（原生 Plugin）

克隆至全局或工作区插件目录（自动识别根目录 `plugin.json` 与 `skills/*/SKILL.md`）：

```bash
git clone https://github.com/Ender-Wiggin2019/boardgame-ai-skills.git \
  "$HOME/.gemini/config/plugins/boardgame-ai-skills"
```

### 3. Claude Code（Plugin Marketplace）

```text
/plugin marketplace add Ender-Wiggin2019/boardgame-ai-skills
/plugin install boardgame-ai-skills
```

### 4. OpenAI Codex / Cursor / OpenCode / Gemini CLI

将 `skills/` 下的子目录复制或软链到对应宿主工具的 skills 目录即可：

```bash
git clone https://github.com/Ender-Wiggin2019/boardgame-ai-skills.git /tmp/boardgame-ai-skills
cp -R /tmp/boardgame-ai-skills/skills/* "${CODEX_HOME:-$HOME/.codex}/skills/"
```

---

## 内置工具脚本（零外部依赖，仅需 Python 3.9+）

```bash
# 1. 自动探测本机硬件与算力档位（支持 macOS MPS / NVIDIA CUDA / AMD ROCm / 纯 CPU）
python3 skills/boardgame-ai-architect/scripts/probe_hardware.py

# 2. 基于游戏画像与硬件生成技术选型蓝图（支持 --format json --out ai-blueprint.json）
python3 skills/boardgame-ai-architect/scripts/recommend_stack.py \
  --name "4P Economic Eurogame" --players 4 --info heavy_hidden --stochasticity moderate \
  --branching large --horizon long --content medium --topology graph \
  --compute-tier T2_CONSUMER_GPU_OR_MPS --replays none --engine headless_script

# 3. 计算多人配对评测样本量、Wilson 95% CI、SPRT、样本复用率、去噪价值面板与训练日志审计
python3 skills/boardgame-ai-trainer/scripts/eval_power.py sample-size --players 4 --delta 0.03 --paired
python3 skills/boardgame-ai-trainer/scripts/eval_power.py analyze --players 2 --wins 10 --losses 0
python3 skills/boardgame-ai-trainer/scripts/eval_power.py sprt --wins 185 --losses 130 --draws 25 --elo0 0 --elo1 25
python3 skills/boardgame-ai-trainer/scripts/eval_power.py reuse-ratio --games-per-gen 3000 --decisions-per-game 56 --steps-per-gen 1000 --batch-size 512
python3 skills/boardgame-ai-trainer/scripts/eval_power.py log-audit --dataset-size 2600000 --model-params 15000 --max-epochs 24 --best-epoch 23 --final-val-slope -0.002 --weight-decay 1e-4

# 4. 估算自博弈/RL 训练墙钟耗时、Playout Cap 加速比与磁盘滚动窗口占用
python3 skills/boardgame-ai-trainer/scripts/throughput_budget.py \
  --games-per-min 500 --decisions-per-game 110 --target-decisions 150000000 --gpu-util-pct 35
```

---

## 可扩展方式

- **扩展新桌游范式**：在 `skills/boardgame-ai-trainer/references/archetypes/` 下新增一篇方法论卡片，并在 `SKILL.md` 路由表及 `recommend_stack.py` 中补充映射即可。
- **扩展 Skill 族新成员**（例如未来增加 `boardgame-ai-evaluator` 或 `boardgame-ai-deployer`）：直接在 `skills/<name>/` 下新增自包含目录。
- **运行自动化校验测试**：
  ```bash
  python3 -m unittest discover -s tests -v
  ```

## 开源协议

[MIT](LICENSE)
