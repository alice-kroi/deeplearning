# 深度学习课程内容

本文件夹保存深度学习算法工程师的配套课程内容与练习题，由 `dl-course-generator` skill 生成。

## 目录结构

```
course/
├── README.md                  # 本文件
├── templates/                 # 课程与练习题模板
│   ├── course-template.md     # 单节课内容模板
│   └── exercise-template.md   # 练习题模板
├── 01-fundamentals/           # 阶段一：基础筑基
│   ├── math/                  # 数学基础
│   ├── programming/           # 编程基础
│   └── ml/                    # 机器学习基础
├── 02-core/                   # 阶段二：核心进阶
│   ├── dl-basics/             # 深度学习基础
│   ├── framework/             # 深度学习框架
│   ├── cnn/                   # 卷积神经网络
│   └── rnn/                   # 循环神经网络
├── 03-advanced/               # 阶段三：专项深入
│   ├── transformer/           # Transformer 与注意力机制
│   ├── generative/            # 生成模型
│   ├── nlp/                   # 自然语言处理
│   ├── cv/                    # 计算机视觉
│   └── rl/                    # 强化学习
└── 04-engineering/            # 阶段四：工程实践
    ├── optimization/          # 模型优化
    ├── deployment/            # 模型部署
    └── mlops/                 # MLOps
```

## 文件命名规范

### 课程文件
```
<模块>/<编号>-<主题>.md
```
示例：`02-core/cnn/01-卷积操作原理.md`

### 练习题文件
```
<模块>/exercises/<编号>-<主题>-练习.md
```
示例：`02-core/cnn/exercises/01-卷积操作-练习.md`

### 项目文件
```
projects/<编号>-<项目名>/
```
示例：`projects/01-resnet-cifar10/`

## 使用方式

### 生成新课程
向 AI 助手描述需求，例如：
> "请在 `course/02-core/cnn/` 下生成一节关于卷积操作原理的课程，难度为入门级"

skill 会自动：
1. 调用 `dl-course-generator` skill
2. 按照 `templates/course-template.md` 格式生成内容
3. 保存到对应模块目录

### 生成练习题
> "请为卷积操作生成 5 道练习题，包含概念题和编程题"

skill 会按照 `templates/exercise-template.md` 格式生成。

## 难度等级说明

| 等级 | 标识 | 适用场景 |
|------|------|---------|
| 入门 | 🟢 | 概念理解、简单实现 |
| 进阶 | 🟡 | 多层架构、优化技巧 |
| 高级 | 🔴 | 自定义架构、研究级 |
| 专家 | ⚫ | 论文复现、前沿探索 |

## 进度跟踪

建议在每节课的 frontmatter 中记录学习状态，便于追踪进度。详见模板文件。
