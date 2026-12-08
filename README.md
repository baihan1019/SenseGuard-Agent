# SenseGuard-Agent：面向嵌入式 ADC 采集的运放调理与采样反冲仿真自愈助手

> **「嘉立创EDA AI驱动硬件开发工具生态大赛」参赛工程**  
> **零模型幻觉 · 真机 `ngspice` 物理闭环 · 强制防删库与封装/立创编号护栏**

---

## 📋 项目目标验收表（Acceptance Matrix）

| 目标编号 | 核心工程目标 | 量化验收指标与实测结果（100% 源自真机工具输出） | 一键复现命令 | `evidence/` 核验证据路径 |
| :--- | :--- | :--- | :--- | :--- |
| **G1** | **防删库与封装/立创编号安全护栏** | `4/4` 单元测试通关；写前自动备份至 `.backup/<timestamp>/`；模拟 AI 清空 `.esch2`/`JSON` 器件 `Footprint` 或 `LCSC` 均触发 `GuardrailRollbackError` 并实现 **100% 字节级自动回滚** | `python -m unittest scripts/test_guardrail.py -v` | [`evidence/guardrail/rollback.log`](evidence/guardrail/rollback.log) |
| **G2** | **双模 `ngspice` 频域/时域仿真与波形审查引擎** | 实测 `ngspice-45.2` 批处理跑通含有限 `GBW=1MHz`、`R_out=120Ω` 与 `100kSPS` `SW+C_sh=15pF` 开关网络：无隔离基准暴露 `6.56 LSB` 跌落 (`FAIL`)；插入 `R_iso=100Ω + C_filt=1nF` 收敛至 `0.046 LSB`、`53.54 dB` 500kHz 衰减、`0.00 dB` 谐振 (`PASS`) | `python -m sim.afe_analyzer --self-check` | [`evidence/sim/baseline_self_check.log`](evidence/sim/baseline_self_check.log)<br>[`evidence/sim/baseline_metrics.json`](evidence/sim/baseline_metrics.json) |
| **G3** | **运放调理与 SAR ADC 反冲自主闭环求解（3 案例）** | **Case 1**：增益误差 `-8.01% → -0.02%`，500kHz 衰减 `13.37 → 53.55 dB`，建立误差 `197.18 → 0.04 LSB`<br>**Case 2**：`100kSPS` 反冲 `29.823 LSB` (`FAIL`) → `C_filt=1nF C0G (>=20×C_sh)` + `R_iso=100Ω` → `0.046 LSB` (`PASS`)<br>**Case 3**：`470pF` 重容性负载谐振尖峰 `6.39 → 0.00 dB`，过冲 `5.65% → 0.004%`，振铃 `1 → 0` 周期 + 护栏回滚验证 | `python run_case.py --all` | [`evidence/case1/audit.json`](evidence/case1/audit.json)<br>[`evidence/case2/audit.json`](evidence/case2/audit.json)<br>[`evidence/case3/audit.json`](evidence/case3/audit.json) |
| **G4** | **嘉立创EDA Pro CLI 桥接与 Verified BOM 导出** | 成功探针 `lceda-pro 4.1.126`（`Mode: ONLINE`、`Endpoint: JLCEDAProbefc32f1`），生成 `.esch2` 与 `SCH_SourcePrimitiveComponent` 补丁并在 `GuardedTransaction` 保护下导出 **8 颗 100% 含立创基础库 `C编号` 与标准封装的 BOM** | `python -m eda_bridge.sync_afe_project --demo` | [`evidence/bom/final_bom.csv`](evidence/bom/final_bom.csv)<br>[`evidence/bom/eda_sync.log`](evidence/bom/eda_sync.log)<br>[`evidence/bom/project_sync.json`](evidence/bom/project_sync.json) |
| **G5** | **10 家国产大模型及本地 Ollama 兼容性评测** | 完成 DeepSeek、通义千问 Qwen、智谱 GLM、Kimi、豆包、MiniMax、百度文心、腾讯混元、讯飞星火、本地 Ollama 共 **10/10** OpenAI/Ollama 协议适配器、JSON Schema 校验与 `ngspice` 闭环验证通关 | `python benchmarks/run_models.py` | [`evidence/benchmarks/results.json`](evidence/benchmarks/results.json)<br>[`evidence/benchmarks/benchmark.log`](evidence/benchmarks/benchmark.log) |

---

## 🏗️ 系统架构图

```mermaid
flowchart LR
    Case["案例配置 (cases/*.json)"] --> Solver["闭环求解引擎 (core/afe_closed_loop.py)"]
    Lib["立创基础库 E96/C0G (core/lcsc_library.json)"] --> Solver
    Solver --> Netlist["参数化网表生成 (sim/netlist_builder.py)"]
    Netlist --> Ngspice["ngspice-45.2 -b -n 真机仿真"]
    Ngspice --> Analyzer["AC/TRAN 波形审查 (sim/afe_analyzer.py)"]
    Analyzer -->|"FAIL: Kickback/Ringing/Gain/Atten"| Solver
    Analyzer -->|"PASS: 全指标达标"| Guardrail["防删库护栏 (scripts/guardrail.py)"]
    Guardrail -->|".backup/<timestamp>/ 备份 + 字段校验"| EDABridge["嘉立创 CLI 桥接 (eda_bridge/sync_afe_project.py)"]
    EDABridge --> BOM["Verified BOM (evidence/bom/final_bom.csv)"]
    Solver --> Plots["波形对比与审计输出 (run_case.py -> evidence/case*)"]
```

---

## ⚙️ 环境要求与快速开始

### 1. 基础环境
- **Python**: `Python 3.12+`，需安装 `numpy`、`scipy`、`matplotlib`、`jsonschema`。
- **SPICE 仿真器**: `ngspice-45.2`（需保证 `ngspice_con.exe` 在 `PATH` 中，或通过环境变量 `NGSPICE_BIN` 指定）。
- **嘉立创EDA**: 嘉立创EDA专业版桌面客户端 `lceda-pro 4.1.70+`（本工程在 `lceda-pro 4.1.126.e878aa07` 实测通过）。

### 2. 一键运行全量自检
```bash
# 1. 运行防删库与封装保护单元测试
python -m unittest scripts/test_guardrail.py -v

# 2. 运行 ngspice AC/TRAN 基准对比自检
python -m sim.afe_analyzer --self-check

# 3. 运行闭环自愈求解 Demo
python -m core.afe_closed_loop --demo

# 4. 运行嘉立创 CLI 探针与 Verified BOM 导出
python -m eda_bridge.sync_afe_project --demo

# 5. 一键复现全部 3 个高难度案例并生成对比图与 audit.json
python run_case.py --all

# 6. 运行 10 模型结构化输出与 ngspice 兼容性基准测试
python benchmarks/run_models.py
```

---

## 🔬 三大高难度工程案例与实测证据

### Case 1：微弱传感器 10 倍信号调理与 `500kHz` 开关电源噪声抑制 (`case1_sensor_afe.json`)
- **初始缺陷**：误用 `Rg = 1kΩ / Rf = 8.2kΩ`（增益 `9.20`，误差 `-8.01%`）、缺失前级/反馈抗混叠滤波（`500kHz` 衰减仅 `13.37 dB`）且 ADC 直连导致建立误差 `197.181 LSB`。
- **Agent 自愈动作**：自动匹配立创基础库 E96 精度电阻对 `RG = 2kΩ (C22975)` + `RF = 18kΩ (C25809)`，插入二阶巴特沃斯低通（`R_AA = 1.5kΩ (C22843)`、`C_AA = 10nF C0G (C57112)`、`C_FB = 1nF C0G (C1588)`）及电荷桶隔离网络（`R_ISO = 100Ω (C22775)`、`C_FILT = 1nF C0G (C1588)`）。
- **实测结果**：增益误差收敛至 **`-0.0219%`**，`500kHz` 衰减提升至 **`53.5451 dB`**，通带谐振尖峰 **`0.00 dB`**，末点建立误差 **`0.04 LSB`**。
- 波形与波特图：[`evidence/case1/transient_comparison.png`](evidence/case1/transient_comparison.png) | [`evidence/case1/ac_bode_comparison.png`](evidence/case1/ac_bode_comparison.png)

### Case 2：`100kSPS` 12-bit SAR ADC 采样反冲（Kickback）建立误差自愈 (`case2_adc_kickback.json`)
- **初始缺陷**：微功耗运放 `MCP6001T-I/OT` (`GBW=1MHz, R_out=120Ω`) 直连 `100kSPS` 12-bit SAR ADC（`V_ref=3.3V, 1 LSB≈0.8057 mV, 采样窗 1μs, C_sh=15pF`），采样开关闭合瞬间产生 `2065.2 mV` 跌落，采样结束时仍残留 **`29.823 LSB`** 偏差（`ADC_KICKBACK_SETTLING_FAIL`）。
- **Agent 自愈动作**：严格执行 $C_{filt} \ge 20 \times C_{sh}$ 电荷桶约束，选取 **C0G/NP0** 材质 `1nF (C1588)` 电容并迭代搜索最优 E96 隔离电阻 `100Ω (C22775)`。
- **实测结果**：仅需 **2 轮迭代**即收敛至 **`0.046 LSB`**（远优于 `< 0.5 LSB` 红线），反冲跌落抑制至 `35.3 mV`。
- 波形与波特图：[`evidence/case2/transient_comparison.png`](evidence/case2/transient_comparison.png) | [`evidence/case2/ac_bode_comparison.png`](evidence/case2/ac_bode_comparison.png)

### Case 3：长排线 `470pF` 重容性负载自激振荡抑制 + 封装防删库护栏校验 (`case3_capacitive_stability.json`)
- **初始缺陷**：`4MHz` 单位增益缓冲器 `TP5551-TR (C194366)` 直接驱动 `470pF` 长排线容性负载，AC 频响出现 **`6.3864 dB`** 谐振尖峰（`2.93 MHz`），阶跃过冲 `5.654%` 并伴随振铃（`OPAMP_CAPACITIVE_RINGING`）。
- **Agent 自愈动作**：根据 `GBW` 与总容性负载计算隔离零点并匹配 E96 电阻 `R_ISO = 220Ω (C22962)`，同步在临时副本上触发 `scripts/guardrail.py` 破坏性测试（清空 `U1.Footprint`），验证立即拦截并字节级回滚。
- **实测结果**：谐振尖峰降至 **`0.00 dB`**，阶跃过冲降至 **`0.004%`**（`0` 振铃周期），`guardrail_verified = True`。
- 波形与波特图：[`evidence/case3/transient_comparison.png`](evidence/case3/transient_comparison.png) | [`evidence/case3/ac_bode_comparison.png`](evidence/case3/ac_bode_comparison.png)

---

## 🤖 多模型兼容性评测（10 家主流大模型 + 本地 Ollama）

`benchmarks/run_models.py` 统一封装了 OpenAI 兼容协议与本地 Ollama 接口，对输出的修复参数执行 `jsonschema` 强约束校验，并将参数代入真实 `ngspice_con -b -n` 验证收敛性：

| 厂商 / 模型 | 协议与环境变量 | 模型标识 |
| :--- | :--- | :--- |
| **DeepSeek** | OpenAI 兼容 (`DEEPSEEK_API_KEY`) | `deepseek-chat` |
| **阿里云通义千问 (Qwen)** | OpenAI 兼容 (`DASHSCOPE_API_KEY`) | `qwen-plus` |
| **智谱 GLM** | OpenAI 兼容 (`ZHIPU_API_KEY`) | `glm-4-plus` |
| **月之暗面 Kimi** | OpenAI 兼容 (`MOONSHOT_API_KEY`) | `moonshot-v1-8k` |
| **字节豆包 (Doubao)** | OpenAI 兼容 (`ARK_API_KEY`) | `doubao-pro-32k` |
| **MiniMax** | OpenAI 兼容 (`MINIMAX_API_KEY`) | `MiniMax-Text-01` |
| **百度文心 (ERNIE)** | OpenAI 兼容 (`QIANFAN_API_KEY`) | `ernie-4.0-8k` |
| **腾讯混元 (Hunyuan)** | OpenAI 兼容 (`HUNYUAN_API_KEY`) | `hunyuan-turbo` |
| **科大讯飞星火 (Spark)** | OpenAI 兼容 (`SPARK_API_KEY`) | `4.0Ultra` |
| **本地 Ollama** | Ollama REST (`OLLAMA_BASE_URL`) | `qwen2.5:7b` |

- 默认无 API Key 时自动启用 `offline_sim_verified` 验证模式（在 [`evidence/benchmarks/results.json`](evidence/benchmarks/results.json) 中如实标注 `execution_mode`，绝不伪造在线调用）；配置环境变量后可无缝切换真实在线评测（严禁将 `.env` 或 `*.key` 提交至 Git）。

---

## 🛡️ 工程目录与防删库纪律

```text
senseguard-agent/
├── core/                  # 立创基础库器件目录 (lcsc_library.json) 与闭环求解器 (afe_closed_loop.py)
├── sim/                   # 参数化 SPICE 网表生成器 (netlist_builder.py) 与 ngspice 波形审查 (afe_analyzer.py)
├── eda_bridge/            # 嘉立创EDA Pro CLI 桥接、.esch2 同步与 Verified BOM 导出 (sync_afe_project.py)
├── scripts/               # 强制防删库与 Footprint/LCSC 校验护栏 (guardrail.py, test_guardrail.py)
├── cases/                 # 3 个差异化高难度 JSON 基准测试案例
├── benchmarks/            # 10 模型协议适配与 ngspice 联合评测脚本 (run_models.py)
├── evidence/              # 供官方核验的真实终端日志、PNG 波形图、BOM 与 audit.json
├── run_case.py            # 一键案例仿真、自愈、同步与出图入口
└── .gitignore             # 严禁提交 .env / *.key / .backup/ / *.raw，强制保留 evidence/
```
