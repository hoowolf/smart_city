# 中期实验索引

> 逐事件和站点明细仅在本地生成。安装早期决策实验依赖后，在仓库根目录依次运行 `python -X utf8 experiments/early-decision/run_all.py`、`python -X utf8 experiments/early-decision/compare.py`、`python -X utf8 experiments/time-budget/evaluate.py`。

各比较均回到事件层面计分。先确定队列，再比较同一成本下的及时命中。非潮汐子组单独匹配误报数；全网行和子组行不相加。

| 汇报页 | 实验问题 | 代码与逐场结果 |
|---|---|---|
| 5–7、24 | 如何阻止未来读数泄漏？样本如何按时间划分？ | [纽约数据、质检与回测](../nyc/README.md) |
| 8、21–22 | 复查、逻辑回归、随机森林及原始外推各有多少收益？ | [五种方法比较](baselines/) |
| 3–4、9 | 连续确认、学习停止时机、先分类再预测水深是否更好？ | [EFAS 发警规则单独验证](warning-rules/) · [三篇论文同预算比较及消融](paper-benchmarks/) |
| 15–16 | 只为“等不起”的非潮汐事件降低门槛有效吗？ | [时间窗与学习规则，逐例得失及跨期检验](first-alert/) |
| 2、17–18 | 外地传感器是否提供足够的新读数？放宽规则是否真正改变发警？ | [数据核验](../external/field-audit/) · [冻结参数的外地配对回放](../external/paired-replay/) |
| 10、14、16 | 等待几分钟？峰值区间对升级事件覆盖如何？正式门槛的误报如何？ | [复查延时实验](../nyc/check_delay.py) · [峰值区间与覆盖率](../nyc/validate.py) · [产品参数与回测计数](../nyc/model.json) |
| 11–13、23 | 提前到第 2 分钟、选择性加急或每来一笔读数就评分是否有效？ | [首判时机实验](../nyc/first_look_README.md) · [选择性加急](../nyc/selective_early/) · [逐读数检测器](../nyc/actionable/) |
| 20 | 下一批独立事件怎样评？ | [冻结验证入口、未来时间界限及回放自检](../nyc/prospective/) |

### 中期之后的研究

[时间预算评价](time-budget/README.md) 冻结旧版与分组双次版，按相同误报负担和各自原门槛分别回放，计算通知、排队和人工核查后仍剩至少 5 分钟的场数。[冻结单](time-budget/protocol.md) · 逐场时间账（本地生成） · [情景表](time-budget/results/queue.csv)

[对比与消融实验](early-decision/comparison/FloodNet_comparison_ablation.md) 在同样的输入和判断时机下比较三种分类器，分别检验复查与站点历史的贡献，记录五个时段的结果。[复现脚本](early-decision/compare.py) · [逐场核验](early-decision/check_comparison.py)

[FloodNet 提前决策实验](early-decision/README.md) 延续至少提前 5 分钟的要求，比较单次判断与一次复查，复现按站点历史分组的模型，并测试共享训练和不依赖历史的版本。[项目任务日志](../log.md) 记录实验经过。以上研究未修改中期冻结版本。

每个目录的 README 给出本实验的输入、运行位置和结果口径。基础方法、纽约优化使用 Python 3.14；三篇论文同预算对照使用单独的 Python 3.11 环境。外地首报配对回放只需 Python 标准库。
