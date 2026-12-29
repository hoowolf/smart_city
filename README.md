# 街道积水升级预警检测器

纽约街道刚出现积水时，能否预判水深会在 35 分钟内涨到 4 英寸（10.16 cm），并给值班员留下至少 5 分钟处置时间？本项目用纽约 FloodNet 传感器记录回放积水过程，比较两种预警方法，再模拟通知、排队和人工核查对提前量的影响。

[期末报告](presentation/final_report.md) · [答辩 PPT](presentation/街道积水升级预警检测器.pptx) · [答辩讲稿](presentation/defense_script.md) · [对比与消融实验](experiments/early-decision/comparison/FloodNet_comparison_ablation.md) · [时间预算评价](experiments/time-budget/)

## 期末结果

**在 296 场升级事件中，新版多及时报警 21 场。经过单人值班队列后，仍有至少 5 分钟处置时间的事件净增 10 场。**

主分析覆盖 2026 年 7 月至 10 月的 985 场纽约积水事件，其中 296 场升级、689 场未升级。两版使用各自冻结的门槛。下表逐步扣除处理耗时，每一行都统计仍有至少 5 分钟余量的升级事件。

| 计时节点 | 中期检测器 | 期末候选模型 | 净增 |
| --- | ---: | ---: | ---: |
| 发出预警 | 97（32.8%） | 118（39.9%） | 21 |
| 通知送达（耗时 1 分钟） | 88 | 110 | 22 |
| 核查完成（每条 2 分钟，假设无排队） | 76 | 89 | 13 |
| 核查完成（1 人按到达顺序处理，计入排队） | 73（24.7%） | 83（28.0%） | 10 |

**为什么误报少了，排队却更久？** 新版误报从 121 次减少到 110 次，但对真实升级事件发出的警报更多。总警报从 270 条增至 301 条，每条都要核查，平均等待时间从约 41 秒增至 162 秒。逐场配对后，两版都留足时间的有 63 场，只有新版做到的有 20 场，只有中期版做到的有 10 场。

[冻结门槛结果](experiments/time-budget/results/comparison.csv) · [队列模拟结果](experiments/time-budget/results/queue.csv) · [配对分析](experiments/time-budget/results/paired.csv)

> **与课堂汇报对照**　中期只统计第 5 分钟仍可评分的 859 场，其中 192 场升级。按这个范围，及时预警率从 50.5% 升至 61.5%，误报从 121 次降至 108 次，完全漏报从 43 场增至 52 场。上表另纳入了早期越线或无法评分的事件，因此两组比例不能直接比较。

## 怎样判断和计时

首次测到水深超过 10 mm 记为“首湿”。如果首湿后 35 分钟内测到水深达到 4 英寸，就记为一次升级。每场最多报警一次。

| 方法 | 首次判断 | 尚未报警时的复查 |
| --- | --- | --- |
| [中期检测器](nyc/) | 首湿后第 5 分钟 | 第 8 分钟，有新读数才复查 |
| [期末分组逻辑回归](experiments/early-decision/) | 首湿后第 1 笔新读数（非潮汐站）或第 2 笔（潮汐站） | 第 4 笔（非潮汐站）或第 7 笔（潮汐站），要求首判有效 |

新版结合当前水情与同站历史积水情况。判断时机按读数序号确定，实际经过的分钟数随采样间隔变化。

两次采样之间的越线时刻未知，因此用首次越线前最后一次低于 4 英寸的实测时刻计时。例如，第 8 分钟仍低于阈值，第 9 分钟首次越线，最晚要在第 3 分钟完成核查，才能确认还剩 5 分钟。

**核查后余量 = 越线前最后一次低读数时刻 − 发警时刻 − 通知耗时 − 排队等待 − 核查耗时。**

通知和核查耗时是课程模拟假设。候选模型筛选时已看过这批历史事件，实际部署效果仍需用新事件和真实值班记录验证。中期离线演示与独立验证入口继续使用原冻结规则。

## 复现期末实验

在仓库根目录运行以下命令。示例使用 Windows PowerShell 和 Python 3.14，直接调用虚拟环境中的解释器。

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r experiments/early-decision/requirements.txt

# 早期决策、对比与消融实验
& $py -X utf8 experiments/early-decision/run_all.py
& $py -X utf8 experiments/early-decision/compare.py
& $py -X utf8 experiments/early-decision/check_comparison.py

# 冻结模型回放与队列核查
& $py -X utf8 experiments/time-budget/evaluate.py
& $py -X utf8 experiments/time-budget/check.py
```

运行会重建实验结果。7 个逐事件和站点明细 CSV 在本地生成，已加入 `.gitignore`。时间预算回放依赖第一步生成的逐场决策记录，请按顺序执行。详见[早期决策实验](experiments/early-decision/)和[时间预算协议](experiments/time-budget/protocol.md)。

## 中期演示与基线实验

[正式汇报 · 20 页](presentation/talk.pdf) · [完整汇报 · 含 5 页答疑](presentation/midterm.pdf) · [离线检测器](nyc/FloodNet-街道积水升级检测器.html) · [实验索引](experiments/) · [检测器与历史数据发布](https://github.com/Owen2005-brilliant/smart_city/releases/tag/midterm-report-v1)

### 演示与验证

| 想看什么 | 从这里开始 |
|---|---|
| 课堂演示 | 下载中期发布页的检测器 HTML，用浏览器打开。可以输入读数，也可以同屏回放真实街道事件。[演示步骤与讲解顺序](presentation/demo.md) |
| 规则有多少收益 | [纽约基础算法对照](experiments/baselines/)和[三篇论文的方法对照](experiments/paper-benchmarks/)给出相同误报次数下能及时捕获多少次升级。 |
| 为什么维持当前门槛 | [非潮汐首报优化](experiments/first-alert/)解释哪些事件值得提前发警；[外地逐场回放](external/paired-replay/)检验放宽后是否真能多报中。 |
| 当有新事件时 | [在 GitHub 手动运行验证](https://github.com/hoowolf/smart_city/actions/workflows/independent-validation.yml)，或从仓库根目录运行 `python3 nyc/prospective/validate_new.py`。[冻结规则与入组说明](nyc/prospective/) |

### 中期结论

纽约后期 859 场可评分积水中，有 192 场升级。在各方案均产生 **66 次误报**时，相同评分输入只看一次，能及时捕获 68 场；允许复查后为 **83 场**（35.4% → 43.2%）。使用过去选定的正式门槛时，检测器实际及时捕获 97/192 场、误报 121/667 场。前一项用于对齐代价比较模型，后一项报告冻结规则的实际表现。

在非潮汐站，纽约回看中学习型放宽首报门槛曾多及时捕获 2 场。台湾与麦迪逊 152 场外地配对回放中，学习版和原版发警时刻逐场相同。台湾站点的潮汐属性未知，分别作两种情景分析。正式规则沿用 [midterm-freeze-v1](https://github.com/Owen2005-brilliant/smart_city/tree/midterm-freeze-v1)，研究版本独立归档。

## 数据和复现

[纽约数据来源与复现环境](nyc/README.md) · [外部数据与观测质量](external/) · [全部实验与运行入口](experiments/)

纽约数据来自 FloodNet（NYU、CUNY）与 NYC DEP；台湾日档来自水利署 Civil IoT 资料及其固定修订镜像；麦迪逊数据来自 USGS。逐项来源、单位转换、筛选条件和可评分样本数见对应目录。
