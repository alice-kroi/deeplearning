# 深度学习算法工程师学习路线

本路线分为四个阶段，每个阶段都有明确的目标和产出物。建议按顺序学习，每个阶段结束后完成对应的能力自测。

---

## 阶段一：基础筑基

**目标**：建立扎实的数学和编程基础，理解机器学习核心思想。

**预估周期**：2-3 个月

### 模块 1.1 数学基础
- **线性代数**：向量、矩阵、特征值分解、SVD、张量运算
- **微积分**：偏导数、梯度、链式法则、雅可比矩阵
- **概率与统计**：概率分布、贝叶斯定理、最大似然估计、假设检验
- **优化理论**：凸优化基础、梯度下降、拉格朗日乘子法

### 模块 1.2 编程基础
- **Python 进阶**：面向对象、装饰器、生成器、类型注解
- **科学计算栈**：NumPy（向量化运算）、Pandas（数据处理）、Matplotlib/Seaborn（可视化）
- **开发工具**：Git 版本控制、Linux 基础命令、conda 环境管理
- **Jupyter Notebook**：交互式开发与可视化

### 模块 1.3 机器学习基础
- **监督学习**：线性回归、逻辑回归、SVM、决策树、随机森林、梯度提升
- **无监督学习**：K-Means、DBSCAN、PCA、t-SNE
- **模型评估**：交叉验证、混淆矩阵、ROC/AUC、过拟合与正则化
- **特征工程**：特征缩放、编码、选择、构造

**阶段产出**：使用 scikit-learn 完成一个完整的 ML 项目（如房价预测或鸢尾花分类）。

---

## 阶段二：核心进阶

**目标**：掌握深度学习核心理论与主流框架，能独立实现常见神经网络。

**预估周期**：3-4 个月

### 模块 2.1 深度学习基础
- **神经网络原理**：感知机、多层感知机（MLP）、前向传播
- **反向传播算法**：链式法则、梯度计算、计算图
- **核心组件**：激活函数（ReLU、GELU、Swish）、损失函数（CE、Focal、Triplet）
- **优化器**：SGD、Momentum、Adam、AdamW、学习率调度
- **正则化技术**：Dropout、BatchNorm、LayerNorm、权重衰减

### 模块 2.2 深度学习框架
- **PyTorch 核心**：Tensor 操作、autograd、nn.Module、DataLoader
- **模型训练流程**：数据加载、训练循环、验证、保存加载
- **TensorFlow/Keras**：基础对比学习
- **分布式训练**：DataParallel、DistributedDataParallel、混合精度训练

### 模块 2.3 卷积神经网络（CNN）
- **经典架构**：LeNet、AlexNet、VGG、ResNet、Inception、EfficientNet
- **核心操作**：卷积、池化、空洞卷积、深度可分离卷积
- **应用任务**：图像分类、目标检测（YOLO、Faster R-CNN）、语义分割（U-Net、DeepLab）
- **可视化与可解释性**：特征图可视化、Grad-CAM、对抗样本

### 模块 2.4 循环神经网络（RNN）
- **基础结构**：RNN、梯度消失/爆炸、BPTT
- **改进结构**：LSTM、GRU、双向 RNN
- **序列建模**：Seq2Seq、注意力机制、Beam Search
- **应用**：文本分类、机器翻译、时间序列预测

**阶段产出**：使用 PyTorch 从零实现 ResNet 完成图像分类，并实现一个 LSTM 文本分类器。

---

## 阶段三：专项深入

**目标**：深入前沿架构与特定领域，具备阅读和复现论文的能力。

**预估周期**：3-4 个月

### 模块 3.1 Transformer 与注意力机制
- **注意力机制**：Self-Attention、Multi-Head Attention
- **Transformer 架构**：位置编码、Encoder-Decoder、Layer Normalization
- **NLP 大模型**：BERT、GPT 系列、T5
- **视觉 Transformer**：ViT、Swin Transformer、DETR

### 模块 3.2 生成模型
- **生成对抗网络（GAN）**：DCGAN、WGAN、StyleGAN、CycleGAN
- **变分自编码器（VAE）**：重参数化技巧、β-VAE
- **扩散模型（Diffusion）**：DDPM、Score-based、Stable Diffusion
- **自回归模型**：PixelCNN、WaveNet

### 模块 3.3 自然语言处理（NLP）
- **文本表示**：Word2Vec、GloVe、FastText、上下文嵌入
- **预训练模型**：预训练-微调范式、Prompt Engineering、LoRA/QLoRA
- **NLP 任务**：命名实体识别、情感分析、问答系统、文本生成
- **大语言模型（LLM）**：RLHF、DPO、RAG、Agent

### 模块 3.4 计算机视觉（CV）
- **图像处理基础**：滤波、边缘检测、形态学操作
- **深度学习应用**：人脸识别、姿态估计、OCR、视频理解
- **3D 视觉**：点云处理、NeRF、3D Gaussian Splatting
- **多模态**：CLIP、BLIP、LLaVA

### 模块 3.5 强化学习（RL）
- **基础理论**：MDP、值函数、策略、贝尔曼方程
- **值函数方法**：Q-Learning、DQN、Double DQN、Rainbow
- **策略梯度**：REINFORCE、Actor-Critic、A2C/A3C、PPO、SAC
- **应用**：游戏 AI、机器人控制、RLHF 中的强化学习

**阶段产出**：复现一篇近期顶会论文，或完成一个端到端的 LLM 微调项目（如使用 LoRA 微调开源模型）。

---

## 阶段四：工程实践

**目标**：掌握模型部署与工程化能力，具备完整的产品交付能力。

**预估周期**：2-3 个月

### 模块 4.1 模型优化
- **模型压缩**：剪枝（结构化/非结构化）、量化（INT8/INT4）
- **知识蒸馏**：软标签、特征蒸馏、TinyBERT、DistilBERT
- **神经架构搜索（NAS）**：基础概念与应用

### 模块 4.2 模型部署
- **模型导出**：ONNX、TorchScript、TF SavedModel
- **推理优化**：TensorRT、OpenVINO、ONNX Runtime
- **服务化**：FastAPI、Triton Inference Server、TorchServe
- **端侧部署**：TensorFlow Lite、NCNN、移动端部署

### 模块 4.3 MLOps
- **实验管理**：MLflow、Weights & Biases、TensorBoard
- **数据版本**：DVC、数据流水线
- **模型注册**：模型版本管理、A/B 测试、灰度发布
- **CI/CD**：自动化训练与部署流水线
- **监控**：模型漂移检测、线上指标监控

### 模块 4.4 项目实战
- **完整项目**：从需求分析到上线部署的全流程
- **常见场景**：
  - 推荐系统
  - 图像搜索引擎
  - 智能对话机器人
  - 文档智能解析
  - 异常检测系统

**阶段产出**：独立完成一个可部署的端到端 AI 项目，包含训练、评估、部署和监控全流程。

---

## 进阶方向（可选专精）

完成四个阶段后，可根据兴趣选择专精方向：

| 方向 | 核心内容 |
|------|---------|
| **大模型方向** | LLM 训练、对齐、推理优化、Agent 开发 |
| **多模态方向** | 视觉-语言模型、视频理解、跨模态生成 |
| **AI 基础设施** | 分布式训练、算子优化、推理引擎开发 |
| **AI 安全** | 对抗样本、隐私保护、可解释 AI |
| **AI for Science** | 药物发现、蛋白质结构、气候建模 |
