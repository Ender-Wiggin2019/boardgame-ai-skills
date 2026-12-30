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
| **`boardgame-ai-architect`** | 基建诊断 & 技术选型架构师 | 自动探测本机算力档位（`probe_hardware.py`）；审计引擎集成模式与回放数据质量；强制校验策略信息边界与 CTDE；通过**四层决策优先级漏斗**（硬否决 → 目标强度×时间预算 → 数据杠杆 → 奥卡姆剃刀）锁定**唯一首选方案**（`recommend_stack.py`），输出带 `P0 / P1 / P2` 分阶段清单、备选切换条件与明确避坑项的 `ai-blueprint.json`。 |
| **`boardgame-ai-trainer`** | 训练方法论、Roadmap 与排障教练 | 读取 `ai-blueprint.json` 并直达唯一指定的 `selected_recipe_section`（Alpha-Beta/NNUE、**KataGo**、L1/L2 缓存微型 NNUE + LMR/RFP/FP、紧凑型 AlphaZero/Gumbel、CMA-ES、GBDT+搜索、CFR/DeepCFR/ReBeL、DMC、PPO/CRN-GRPO/CTDE），严控 Day-1 仅落地 `P0` 闭环，内置配对评测样本量、Wilson 95% CI、SPRT、样本复用率、无偏去噪价值面板与训练日志审计（`eval_power.py`）及吞吐/磁盘预算（`throughput_budget.py`）。 |

---

## 覆盖的全复杂度选型谱系

- **T0 — 小型完全信息抽象棋**（井字棋、四子棋、黑白棋、西洋跳棋）：位棋盘 + Alpha-Beta + L3 适配置换表，或轻量 AlphaZero。
- **T1 — 中大型完全信息经典棋类**：
  - 战术密集型（国际象棋、象棋、将棋）：Alpha-Beta（LMR/RFP/FP + L3 适配置换表）+ **NNUE**（等墙钟时间定律、50/50 混合标签、多样性历史样本池）。
  - 空间/大分支型（围棋、Hex 等）：**KataGo 范式**（Global Pooling、Playout Cap Randomization、归属/分差辅助头、策略目标剪枝）与 **Gumbel AlphaZero**。
- **T2A / T2B — 轻中度现代德式**（Azul、Splendor、Cascadia、车票之旅、卡坦岛）：双人战术型首选 **微型 L1/L2 缓存量化 NNUE（`<30 KB int16`，纯 CPU 千万节点/秒）+ Alpha-Beta（LMR/RFP/FP + L3 适配 ~4 MB 置换表）**；数小时速成选 Expectimax/MCTS + **CMA-ES**；3–4 人或零启发式选**纯 CPU / 单卡紧凑型 AlphaZero**（编译型前向推理 + 无归一化残差 MLP + 发牌前边界截断 + 精确评估 Memo + 保守型精确残局证明与跨边界两阶段精炼）；高随机/隐藏目标选矢量环境 **Maskable PPO**。
- **T3A / T3B — 非完全信息均衡与组合牌类**：强唬牌/均衡类采用 **MCCFR / DeepCFR / ReBeL**（规避天真确定化 MCTS 的策略融合缺陷）；纯合作推理类采用 **OBL / Other-Play + SPARTA**；海量组合出牌采用 **DMC（深度蒙特卡洛）** 或 **大规模 SL + 特权/先知辅助 + PPO**。
- **T4A — 重度多人现代德式**：零 GPU 强前瞻搜索 + **GBDT / 微型 MLP**；**层级动作提议器 + 同种子 CRN-GRPO/PPO**；纯 Zero **IS-MCTS + Playout Cap**（先小 MLP 跑通 → 价值余量诊断 → 实体/异构图 Transformer）；联赛混合 RL + 蒸馏微秒级对手网络。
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
