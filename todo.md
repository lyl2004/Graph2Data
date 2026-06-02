# todo

## mode2

### 目标

- 将后续主线明确切换为 `mode2`，即“不同线条分类/归属”的机器学习训练与应用。
- 暂停继续扩展图形学框架；图形学链路保留为基线、对照组和下游接入链路。
- 使用现有 `graph2data` 管线作为 `mode2` 的上游/下游骨架，只替换当前最难的“曲线实例归属”部分。

### 当前共识

- 图形学框架已经具备第一代工程基线价值，但不再作为当前主攻方向。
- 下一阶段主力工作应转向机器学习训练框架与后续部署框架。
- 三个机器学习模块中，优先级最高的是模块 2：
  - 模块 1：图区边界、边缘文字与语义意义区分。
  - 模块 2：不同线条分类/归属。
  - 模块 3：单线条被遮挡区域预测。
- 模块 3 应优先作为模块 2 的辅助任务或后续共享骨干扩展，而不是先独立成为主线。
- 模块 1 重要，但当前不是主瓶颈，不应抢占模块 2 的主线资源。

### 环境策略

- 保持图形学环境与机器学习环境彻底分离。
- `default` / `graphics` 环境只服务当前图形学基线、OCR、benchmark、回归测试。
- `ml` 环境只服务训练、验证、推理、导出。
- 环境设计需同时兼容：
  - 本机 Windows 调试
  - 云端 Linux 训练
- 当前 `ml` 环境已具备第一阶段训练能力：
  - `torch`
  - `lightning`
  - `torchmetrics`
  - `kornia`
  - `albumentations`
  - `einops`
  - `tensorboard`
- 当前不将 `torchvision` 放入主训练依赖路径，原因是其 Windows DLL 稳定性仍不足。

### 目录约束

- 后续机器学习代码统一收敛在：
  - `src/graph2data/ml/`
- 后续训练输出统一收敛在：
  - `runs/module2/`
- 不额外新开零散根目录；优先复用现有：
  - `benchmarks/`
  - `src/graph2data/`
  - `tests/`

### mode2 第一阶段交付目标

- 基于 synthetic 数据建立模块 2 的最小训练闭环。
- 输入为 plot crop，不直接处理整张原图的全语义。
- 输出至少包括：
  - 中心线/关键点热图
  - 线条实例 embedding 或等价的实例归属表征
- 通过解码将模型输出转为现有 `CurvePath` 风格结果。
- 将结果接回现有：
  - `mapping`
  - `quality`
  - `benchmark`
  - `debug artifact`
- 验证模块 2 在下列困难场景上优于当前启发式归属：
  - same-color
  - same-gray
  - crossing
  - line-marker

### mode2 工作拆解

#### 1. 数据与标签

- 复用现有 synthetic 生成能力作为第一阶段主监督源。
- 从现有 benchmark 资产中提取训练样本，不单独再造新的数据根目录。
- 为模块 2 生成最小监督：
  - plot 图像
  - plot bbox
  - curve truth
  - 每条曲线的中心线/采样点标签
  - 每个采样点的 line id

#### 2. 模型

- 第一版不追求大而全，只追求可训练、可验证、可接回主链路。
- 第一版模型优先包含：
  - backbone
  - heatmap head
  - embedding head
- 不在第一版中强制并入模块 1。
- 模块 3 预留扩展接口，但不作为第一版唯一目标。

#### 3. 训练

- 先只训 synthetic。
- 先固定输入尺寸。
- 先支持单卡训练。
- 默认开启 mixed precision。
- 每轮实验都要稳定输出：
  - checkpoint
  - tensorboard 日志
  - metrics.json
  - 少量 preview 图

#### 4. 解码与应用

- 训练输出不直接以“研究指标”结束，必须接回应用链。
- `mode2` 推理流程应为：
  - 现有 axis / plot crop
  - 模块 2 推理
  - 解码为实例级 path
  - 接回现有 `CurvePath / DataSeries / quality`
- 第一阶段允许两种入口共存：
  - 仅 `mode2` 独立推理入口
  - `graph2data` 主 pipeline 中的可切换 ml backend

#### 5. 验收指标

- keypoint / centerline recall
- instance grouping purity / ARI / assignment accuracy
- decode 后 path coverage
- 接回数据映射后的 `data_y_rmse`
- 与当前启发式基线的对照提升

### mode2 近期执行顺序

1. 建立 `src/graph2data/ml/data.py`
2. 建立 `src/graph2data/ml/module2.py`
3. 建立 `src/graph2data/ml/train.py`
4. 建立 `src/graph2data/ml/decode.py`
5. 建立 `src/graph2data/ml/infer.py`
6. 将推理结果接回现有 `graph2data` pipeline

### 暂不推进事项

- 不继续扩展图形学规则复杂度。
- 不优先处理模块 1 的完整独立训练线。
- 不优先做模块 3 的独立系统。
- 不优先处理桌面打包、GUI 发布、非核心部署问题。
- 不在第一阶段扩大到“任意真实图通吃”的目标。

## 共享工作流

### 基本原则

- 先保证 `mode2` 最小训练闭环，再考虑多模块联训。
- 先保证可验证，再追求大规模实验。
- 先保证能接回现有下游链路，再追求模型复杂度。
- 所有新设计优先服务：
  - 本机单卡开发
  - 云端 Linux 可迁移
  - 现有工程骨架复用

### 开发顺序

1. 环境稳定
2. 数据与标签
3. 最小模型
4. 训练入口
5. 解码与推理
6. 接回主 pipeline
7. 真实图小样本验证
8. 再考虑模块 3 扩展

### Git 与分支

- `mode2` 相关工作统一在独立分支中推进。
- 尽量避免将图形学基线修补和 `mode2` 训练开发混在同一轮提交中。
- 在未收口前，不将图形学方向的额外扩展与 `mode2` 主线耦合。
