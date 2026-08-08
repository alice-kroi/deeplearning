---
name: "dl-course-generator"
description: "Generates structured deep learning courses and practice problems with varying difficulty. Invoke when user asks to create courses, lessons, exercises, quizzes, or learning materials related to deep learning, machine learning, or AI."
---

# Deep Learning Course & Practice Generator

This skill generates structured learning content for deep learning algorithm engineers, including course materials and practice problems.

## When to Invoke

Invoke this skill when the user:
- Wants to create or generate a deep learning course/lesson
- Asks for practice problems, exercises, or quizzes on deep learning topics
- Requests learning materials for AI/ML/DL topics
- Needs to build a curriculum or learning path
- Asks to generate coding exercises for neural networks, CNN, RNN, Transformers, etc.

## Course Generation Guidelines

### Course Structure
Each generated course should follow this structure:

1. **课程标题 (Course Title)**: Clear and descriptive
2. **学习目标 (Learning Objectives)**: 3-5 specific, measurable outcomes
3. **前置知识 (Prerequisites)**: Required prior knowledge
4. **核心内容 (Core Content)**: Broken into sections with:
   - 概念讲解 (Concept explanation)
   - 数学原理 (Mathematical principles, when applicable)
   - 代码示例 (Code examples using PyTorch/TensorFlow)
   - 可视化说明 (Visual explanations)
5. **实践练习 (Practice Exercises)**: Hands-on coding tasks
6. **小结 (Summary)**: Key takeaways
7. **扩展阅读 (Further Reading)**: Papers, books, resources

### Difficulty Levels
- **入门 (Beginner)**: Basic concepts, simple implementations
- **进阶 (Intermediate)**: Multi-layer architectures, optimization
- **高级 (Advanced)**: Custom architectures, research-level topics
- **专家 (Expert)**: Novel architectures, paper reproduction

## Practice Problem Generation Guidelines

### Problem Types
1. **概念题 (Conceptual)**: Test understanding of theory
2. **数学推导 (Mathematical Derivation)**: Prove or derive formulas
3. **编程实现 (Coding)**: Implement algorithms from scratch or using frameworks
4. **调参实验 (Hyperparameter Tuning)**: Experiment with different configurations
5. **错误诊断 (Debugging)**: Find and fix bugs in provided code
6. **项目实战 (Project)**: End-to-end practical projects

### Problem Template
Each practice problem should include:

```markdown
### 题目 [编号]: [标题]
- **难度**: 入门/进阶/高级/专家
- **知识点**: [Related concepts]
- **题型**: 概念题/数学推导/编程实现/调参实验/错误诊断/项目实战
- **题目描述**: [Detailed problem statement]
- **输入/输出要求** (for coding): [I/O specification]
- **提示**: [Hints, progressive if multiple]
- **参考答案**: [Solution with explanation]
- **评估标准**: [Grading rubric]
```

## Topic Coverage

The skill should cover the complete deep learning curriculum:

1. **数学基础** (Math Foundations): Linear Algebra, Calculus, Probability, Optimization
2. **编程基础** (Programming): Python, NumPy, Pandas, Matplotlib
3. **机器学习基础** (ML Foundations): Supervised/Unsupervised Learning
4. **深度学习基础** (DL Foundations): Neural Networks, Backpropagation
5. **深度学习框架** (Frameworks): PyTorch, TensorFlow
6. **卷积神经网络** (CNN): Image classification, detection, segmentation
7. **循环神经网络** (RNN): LSTM, GRU, Seq2Seq
8. **Transformer 与注意力机制** (Transformers): Self-Attention, BERT, GPT, ViT
9. **生成模型** (Generative Models): GAN, VAE, Diffusion Models
10. **强化学习** (Reinforcement Learning): Q-Learning, Policy Gradient
11. **自然语言处理** (NLP): Text processing, embeddings, language models
12. **计算机视觉** (CV): Image processing, feature extraction
13. **模型优化与部署** (Optimization & Deployment): Quantization, pruning, ONNX, TensorRT
14. **MLOps**: Experiment tracking, model registry, pipelines

## Output Format Rules

- Use Chinese for content by default (matching user's language)
- Use Markdown for all generated content
- Include runnable code examples (prefer PyTorch unless specified)
- Add inline comments in code (in Chinese)
- Reference related files in the `course/` folder structure when applicable
- For mathematical formulas, use LaTeX syntax with `$$` for block and `$` for inline

## Quality Standards

- Content must be technically accurate and up-to-date
- Code examples must be runnable in a standard environment
- Problems should have clear, unambiguous requirements
- Solutions should include explanations, not just code
- Progressive difficulty within each topic area
