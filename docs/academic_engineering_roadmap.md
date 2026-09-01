# Graph2Data 学术与工程协同开发规划

## 1. 文档目的

本规划用于指导 `research/academic-engineering-roadmap` 分支上的后续工作。项目不再把“完成一个机器学习模型”和“完成一个可用工程系统”视为两条独立路线，而是以同一条可复现、可比较、可接入现有 pipeline 的证据链推进：

```text
研究假设
-> 数据与标签协议
-> 可复现 baseline
-> 模型与解码实验
-> 端到端数据恢复指标
-> 现有 pipeline 集成
-> 真实图验证
-> 论文证据与工程发布
```

## 2. 当前基线与阶段判断

### 2.1 已具备的工程资产

- 图像到 `CurvePath` / `DataSeries` 的结构化 pipeline。
- 坐标轴、OCR、刻度语义、图例、颜色、mask、路径、映射和质量报告模块。
- same-color、same-gray、crossing、line-marker、occlusion 等 synthetic 场景生成能力。
- 传统图形学实例分组与 prototype binding 基线。
- `mode2` 的 synthetic DataModule、双头 U-Net 式模型、Lightning 训练入口、KMeans 解码和独立推理入口。
- CSV 校正、拟合和导出工具，可作为后续统一后处理内核。
- 传统工程回归测试基线：51 tests passed。

### 2.2 尚未形成的关键能力

- `mode2` 尚无有效训练结果；现有 1 epoch smoke checkpoint 推理输出为空。
- 当前 heatmap 标签是完整曲线 mask，不是规划中的中心线/关键点标签。
- 交叉重叠像素被排除出实例监督，尚未正面解决交叉身份保持问题。
- 解码依赖已知曲线数量，真实图推理仍使用 oracle 信息。
- 尚无 ML 单元测试、评估入口、固定实验协议和真实图独立测试集。
- 尚未将 ML backend 接入主 pipeline。
- README、依赖策略和实际代码存在部分不一致，需要在研究基线冻结时统一。

## 3. 项目研究定位

### 3.1 核心研究问题

项目的学术主问题定义为：

> 在低分辨率、同色或近灰度、交叉、遮挡、虚线和 marker 干扰条件下，如何对科学图表中的细曲线进行结构保持的实例重建，并把像素级预测的不确定性可靠地传播到最终恢复的数据序列？

该定义把研究重点放在“曲线身份与拓扑恢复”，而不是泛化为过大的任意图表理解问题。

### 3.2 第一篇论文建议边界

第一篇工作只研究二维笛卡尔坐标系内的多曲线折线图，不承诺覆盖柱状图、饼图、三维图、复合子图或任意信息图。输入以 plot crop 为主要实验边界，同时报告使用真值 crop 和预测 crop 的差异。

建议论文主题：

```text
Structure-Aware Instance Reconstruction for Scientific Chart Curves
```

### 3.3 目标贡献层级

#### 必须形成的贡献

1. 一个覆盖同色、交叉、遮挡、虚线和 marker 的可控 benchmark 与严格数据划分协议。
2. 一种面向细曲线身份保持的结构化实例预测与解码方法。
3. 从像素、实例、路径到最终数值误差的分层评价体系。
4. 与传统图形学、语义分割和 embedding baseline 的公平对照。

#### 优先争取的贡献

1. 交叉处的多身份监督，而不是丢弃交叉像素。
2. heatmap、embedding、tangent 和 crossing 信息联合约束的图结构解码。
3. 图例 prototype 或图形学先验作为条件信息的混合推理。
4. 点级置信度向 `CurvePath`、补全区间和数据值误差传播。

#### 暂不作为第一篇论文前置条件

- 完整 OCR 模型训练。
- 任意图表类型统一模型。
- 复杂桌面 GUI 发布和安装包。
- 大型视觉语言模型端到端解析。
- 独立的长遮挡生成式补全系统。

## 4. 可证伪研究假设

每项创新必须先写成可证伪假设，再进入实现。

### H1：中心线监督优于区域 mask 监督

在相同 backbone 和训练预算下，中心线/关键点监督应提高细曲线 recall、实例 ARI、路径 coverage，并降低 `data_y_rmse`。若只改善像素 F1 而不改善路径或数据误差，则不能支持该假设。

### H2：显式交叉建模可保持曲线身份

与“忽略交叉像素”的 embedding baseline 相比，多身份交叉标签或 crossing head 应降低 crossing neighborhood 内的 identity switch，并改善交叉场景的完整路径匹配率。

### H3：局部方向场可改善结构化解码

在相同 heatmap 与 embedding 输出下，加入 tangent-aware graph decoding 应减少错误跨线连接和断裂，尤其是在虚线、遮挡和近邻曲线场景。

### H4：图形学先验与学习模型互补

加入 axis/legend exclusion、传统 mask、skeleton 或 legend prototype 条件后，真实图性能应优于纯 RGB 模型，同时不能显著损害干净 synthetic 场景。

### H5：不确定性能够预测数据恢复风险

模型输出的点级置信度应与局部像素误差、路径错误和数据空间误差显著相关，从而支持自动质量门和人工复核触发。

## 5. 双轨开发结构

### 5.1 学术轨

- 明确任务定义、研究假设和相关工作边界。
- 冻结数据划分、指标、训练预算和随机种子。
- 建立 baseline、消融、鲁棒性和泛化实验。
- 记录失败实验，不只保存最佳结果。
- 形成可直接用于论文表格和图形的结构化结果。

### 5.2 工程轨

- 维护清晰的数据模型、配置和 CLI 契约。
- 确保 Windows 单卡开发与 Linux 云端训练行为一致。
- 提供数据检查、训练、评估、推理和 pipeline 接入测试。
- 统一 checkpoint、日志、metrics、preview 和 artifact 目录。
- 保持传统 backend 可用，ML backend 必须可切换和回退。

### 5.3 共同验收原则

任何模型阶段只有同时满足以下条件才算完成：

1. 有固定配置和可复现命令。
2. 有自动化测试或最小 smoke gate。
3. 有相对于既定 baseline 的量化比较。
4. 能解码为现有 `CurvePath`。
5. 能计算最终数据空间误差。
6. 失败时可回退到传统 backend，且不会破坏主 pipeline。

## 6. 数据与评估协议

### 6.1 数据层级

```text
Level S0  程序化 synthetic，覆盖单因素控制实验
Level S1  域随机化 synthetic，覆盖字体、DPI、压缩、噪声和样式组合
Level R0  少量人工标注真实 plot crop，用于验证与错误分析
Level R1  按论文来源隔离的真实测试集，仅用于阶段验收和最终报告
```

### 6.2 数据划分原则

- 训练、验证和测试不能只按随机 seed 划分。
- 至少按函数族、绘图样式、渲染配置和来源文档分组隔离。
- 测试集必须包含训练时未出现的样式组合。
- 同一篇论文或同一原始图的变体不得跨集合。
- R1 测试集在模型选择期间保持冻结。

### 6.3 标签协议

每个样本至少包含：

- RGB plot crop 与 plot bbox 来源标记。
- 每条曲线的可见 mask、中心线和有序真值点。
- 每个中心点的 line id 和局部 tangent。
- 交叉点位置及参与交叉的多条 line id。
- 可见区间、遮挡区间和补全真值。
- line style、marker、颜色和可用图例 prototype。
- 真值数据坐标序列。

交叉像素不能简单标记为无效。第一阶段至少保留交叉区域位置、参与实例集合和交叉前后轨迹对应关系。

### 6.4 指标层级

#### 像素与关键点

- Precision / Recall / F1。
- 容差半径内 centerline F1。
- crossing localization error。

#### 实例分组

- ARI、NMI、pairwise assignment F1。
- Hungarian matching 后的 instance precision / recall。
- crossing neighborhood identity-switch count。

#### 路径结构

- Chamfer distance、Hausdorff distance。
- path coverage、断裂数、错误跨线连接数。
- observed/completed point ratio。

#### 数据空间

- `data_y_rmse`、MAE、最大局部误差。
- 曲线级成功率和完整恢复率。
- 置信度与实际误差的校准指标。

#### 工程指标

- 单图推理时间、峰值显存、失败率。
- checkpoint 大小、确定性复现实验偏差。
- Windows/Linux 输出契约一致性。

## 7. Baseline 与实验矩阵

### 7.1 必须保留的 baseline

```text
B0  当前传统图形学与 prototype-binding pipeline
B1  U-Net 区域语义分割 + 连通组件后处理
B2  当前 U-Net heatmap + discriminative embedding + KMeans
B3  B2 + 未知曲线数聚类或曲线数预测
B4  高分辨率 backbone + embedding
P1  B4 + tangent/crossing-aware graph decoding
P2  P1 + 图形学或图例条件先验
```

### 7.2 核心消融

- 区域 mask 与 centerline 标签。
- 忽略交叉、多身份交叉监督、独立 crossing head。
- 无 tangent、仅 tangent loss、tangent-aware decoding。
- 已知曲线数与未知曲线数。
- 纯 RGB、加入传统 mask、加入 legend prototype。
- 仅 synthetic、域随机化、少量真实图微调。
- U-Net 与高分辨率 backbone，保持训练预算一致。

### 7.3 公平比较规则

- 固定数据划分、输入尺寸、训练轮数或总优化步数。
- 至少报告 3 个随机种子的均值与标准差。
- 同时报告最佳 checkpoint 和选择规则。
- 不用测试集调阈值、聚类参数或模型结构。
- 任何 oracle 条件必须在结果表中明确标注。

## 8. 工程架构目标

建议逐步收敛为：

```text
src/graph2data/ml/
  config.py
  data.py
  targets.py
  models/
  losses.py
  decode.py
  metrics.py
  train.py
  evaluate.py
  infer.py

tests/
  test_ml_data.py
  test_ml_model.py
  test_ml_decode.py
  test_ml_integration.py

runs/module2/<experiment_id>/
  config.json
  manifest.json
  checkpoints/
  tb/
  metrics.json
  predictions.json
  previews/
```

目录变化应按阶段按需实施，不在开始时一次性重构全部文件。

主 pipeline 最终增加显式 backend 契约：

```text
graphics  当前稳定图形学路径
mode2     学习型实例分组路径
hybrid    图形学先验 + mode2 + 质量门回退
```

三个 backend 必须输出同一组核心结构：`CurvePath`、`DataSeries`、warnings、point confidence 和 quality report。

## 9. 阶段路线图与质量门

### Phase 0：研究基线冻结

目标：让现状可复现、可解释、可比较。

交付：

- 同步 README、`todo.md`、依赖策略和实际实现。
- 固定传统 suite 结果与 `mode2` smoke 配置。
- 增加实验命名、配置、随机种子和输出 manifest 约定。
- 记录当前空推理结果作为已知失败 baseline。

退出门槛：传统测试通过；ML 环境和单次前向通过；保护分支可由新环境复现。

### Phase 1：最小可信 ML 闭环

目标：证明数据、loss、训练和解码不是形式上可运行，而是能学习。

交付：

- 数据与标签一致性测试。
- 单批次过拟合测试。
- checkpoint 保存/加载和推理 round-trip。
- `evaluate.py` 与结构化 `metrics.json`。
- B1、B2 baseline 的固定训练结果。

退出门槛：小数据集可稳定过拟合；解码至少恢复非空正确实例；指标可重复生成。

### Phase 2：任务定义修正

目标：把区域分割原型升级为曲线结构学习任务。

交付：

- centerline/keypoint、tangent、crossing 和多身份标签。
- 未知曲线数量的评估协议。
- B3 和中心线版 B2。
- 按函数族与样式隔离的数据划分。

退出门槛：中心线方案在困难 synthetic 测试上优于区域 mask baseline，并改善路径或数据误差。

### Phase 3：核心创新验证

目标：验证高分辨率特征和结构化解码是否构成有效贡献。

交付：

- B4 高分辨率 backbone。
- P1 tangent/crossing-aware graph decoder。
- 完整消融、3 seeds 和错误类型统计。

退出门槛：P1 在 crossing、same-gray、line-marker 场景上稳定优于 B0-B4；提升不能只出现在训练分布内。

### Phase 4：真实图与混合系统

目标：验证 synthetic-to-real，并形成工程可用路径。

交付：

- R0/R1 数据集与标注指南。
- 域随机化和少量真实图微调实验。
- P2 hybrid backend。
- ML backend 接入主 pipeline，支持质量门和图形学回退。

退出门槛：真实图上相对传统 baseline 有明确提升；端到端输出包含可追踪置信度和失败原因。

### Phase 5：论文与工程发布

目标：冻结证据链和可复现版本。

交付：

- 最终表格、消融、可视化和错误分析。
- 论文方法、实验、局限性和伦理/数据说明初稿。
- 推理配置、模型说明、复现命令和示例资产。
- 稳定 CLI 和最小用户工作流。

退出门槛：从干净环境可复现实验主表中的核心结果；工程 demo 使用与论文相同的模型和解码代码。

## 10. 前八周建议节奏

### 第 1-2 周：基线与质量门

- 完成 Phase 0。
- 补齐 ML 测试与单批次过拟合。
- 实现 `evaluate.py`。
- 训练并冻结 B1/B2。

### 第 3-4 周：标签与解码

- 生成 centerline、tangent 和 crossing 标签。
- 修正交叉区域监督。
- 实现未知曲线数评估与 B3。
- 完成 H1、H2 的第一轮实验。

### 第 5-6 周：高分辨率模型与图结构

- 实现 B4。
- 实现 tangent/crossing-aware graph decoder。
- 完成 H3 的主要消融。

### 第 7-8 周：真实图试验与路线决策

- 建立 R0 小型真实验证集。
- 运行 synthetic-to-real 错误分析。
- 测试图形学先验或 legend prototype 条件。
- 决定第一篇论文是否以 P1 还是 P2 为最终方法。

时间估计建立在单人主开发、现有 RTX 5060 Ti 可用、第一阶段不扩展任务范围的假设上。若真实图标注或训练资源不足，应降低样本规模，但不能取消独立真实测试。

## 11. 实验和 Git 治理

### 11.1 分支建议

```text
research/academic-engineering-roadmap  学术主线与阶段集成
experiment/<hypothesis>-<variant>      有明确假设的短期实验
engineering/<component>                可独立验收的工程改进
```

实验分支只有达到既定门槛后才合并到学术主线。探索性 checkpoint、训练数据和 TensorBoard 事件不进入 Git。

### 11.2 提交原则

- 数据协议、模型、评估和 pipeline 集成尽量分提交。
- 每个核心实验提交记录配置或 experiment id。
- 不把大型 wheel、checkpoint、生成数据和运行日志提交到 Git。
- 阶段结束创建带说明的 tag 或保护提交。

### 11.3 实验记录最低字段

- commit hash、dirty state、环境与 CUDA 版本。
- 数据集版本、划分、样本数和生成配置。
- 模型、loss、解码参数、seed 和训练预算。
- checkpoint 选择规则。
- 全部核心指标、失败状态和 artifact 路径。

## 12. 最近一次迭代的执行清单

下一次代码迭代建议严格限制在 Phase 0 和 Phase 1：

1. 修正文档与依赖策略冲突。
2. 为 ML 数据标签增加结构与数值一致性测试。
3. 增加模型 forward/loss finite 测试。
4. 增加单批次过拟合脚本或测试。
5. 实现最小 `evaluate.py`，输出 heatmap、分组、路径和数据指标。
6. 重新训练最小 B2，要求推理产生非空实例与路径。
7. 保存固定配置和结果，作为后续创新实验的比较基点。

本阶段不立即实现 HRNet，不立即扩大真实图任务范围，也不引入新的模型依赖。先证明当前任务定义、标签、loss、解码和评价链路可信，再进入核心模型创新。

## 13. 路线决策标准

继续投入某一创新方向，必须满足至少一项：

- 显著改善端到端数据误差或完整恢复率。
- 显著降低关键困难场景的 identity switch 或错误连接。
- 提供传统和现有学习方法无法给出的可靠不确定性信息。
- 在保持精度的同时显著降低工程复杂度或推理成本。

若一个模块只提高训练集像素指标、不能改善路径和数据结果，或必须依赖真实应用中不可获得的 oracle 信息，则不进入最终方法。
