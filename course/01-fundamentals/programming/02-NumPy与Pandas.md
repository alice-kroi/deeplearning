---
title: "NumPy 与 Pandas"
module: "programming"
stage: "fundamentals"
difficulty: "进阶"
duration: "3小时"
prerequisites: ["Python 进阶", "线性代数基础"]
learning_objectives:
  - "掌握 NumPy 数组的创建、索引、广播与向量化运算"
  - "理解 axis 概念，能正确进行聚合与 reshape"
  - "熟练使用 Pandas DataFrame 进行数据选择、过滤、合并"
  - "掌握 groupby 分组聚合与缺失值处理"
status: "未开始"
created_at: "2026-08-08"
---

# NumPy 与 Pandas

> 难度：进阶 | 时长：3小时 | 状态：未开始

## 学习目标

完成本课程后，你将能够：
1. 用 NumPy 向量化运算替代 Python 循环，实现数量级加速
2. 正确应用广播规则，写出简洁的多维数组运算
3. 用 Pandas 完成 DataFrame 的选择、过滤、合并、变形
4. 用 `groupby` 进行分组聚合分析，处理缺失值

## 前置知识

- Python 进阶（函数、类、迭代器）
- 线性代数基础（向量、矩阵）
- 基本的命令行与 pip 安装经验

---

## 一、概念讲解

NumPy 是 Python 数值计算的基石，几乎所有 ML/DL 框架底层都基于它。Pandas 建立在 NumPy 之上，提供表格数据的高层操作。掌握这两者，你才能高效处理真实数据。

### 1.1 NumPy ndarray

`ndarray` 是 NumPy 的核心数据结构：**同质、固定类型、多维**的数组。

- **同质**：所有元素同一类型（`dtype`），比 Python 列表省内存、运算快
- **视图 (view) vs 拷贝 (copy)**：切片返回视图（共享内存），花式索引/布尔索引返回拷贝
- **dtype**：`int32`/`int64`/`float32`/`float64`/`bool` 等。深度学习中常用 `float32` 节省显存

### 1.2 向量化 (Vectorization)

**核心思想**：把"对每个元素循环"交给 C 实现的底层，Python 层只写一个表达式。

```python
# 慢：Python 循环
result = [f(x) for x in data]

# 快：NumPy 向量化（f 是 ufunc，对整个数组操作）
result = f(np_data)
```

NumPy 的 `+`、`*`、`np.exp`、`np.log`、`np.dot` 等都是 **ufunc**（通用函数），对数组每个元素独立运算，底层用 C/SIMD 加速。10 倍以上的提速是常态。

### 1.3 广播 (Broadcasting)

广播让形状**不同**的数组也能做运算，规则：
1. 从右往左对齐维度
2. 某维度为 1 或缺失 → 沿该维度"复制"以匹配
3. 否则形状必须相同

**口诀**：维度从右对齐，1 可扩展，缺失当 1。

最常用的场景：
- 矩阵减去行均值（中心化）：`(m, n) - (n,)` → `(n,)` 视为 `(1, n)` → 广播为 `(m, n)`
- 加偏置：`(m, n) + (m,)` → `(m,)` 视为 `(m, 1)` → 广播为 `(m, n)`

### 1.4 Pandas DataFrame

DataFrame 是"带标签的二维数组"，类似 Excel 表或 SQL 表：
- 每列可以是不同类型（数值、字符串、时间）
- 行索引 + 列名，便于按标签访问
- 提供丰富的高层操作（merge、groupby、pivot_table）

### 1.5 groupby：分组聚合

`groupby` 遵循"split-apply-combine"模式：
1. **Split**：按某列的值分组
2. **Apply**：对每组应用聚合函数（mean、sum、count、自定义）
3. **Combine**：合并成新 DataFrame

这是数据分析的核心操作，相当于 SQL 的 `GROUP BY`。

---

## 二、数学原理

### 2.1 广播的形状规则（形式化）

设两个数组形状为 $s_1 = (d_1^a, d_2^a, \dots)$ 与 $s_2 = (d_1^b, d_2^b, \dots)$，从右往左对齐：

$$
d_i^a \text{ 与 } d_i^b \text{ 可广播} \iff d_i^a = d_i^b \text{ 或 } d_i^a = 1 \text{ 或 } d_i^b = 1
$$

结果形状 $d_i = \max(d_i^a, d_i^b)$。

### 2.2 向量化的复杂度对比

对长度 $N$ 的数组做点积：

| 方法 | 时间复杂度 | 实测（N=10^6） |
|------|------------|----------------|
| Python `for` 循环 | $O(N)$ 但常数大 | ~10 秒 |
| NumPy `np.dot` | $O(N)$ + SIMD/BLAS | ~1 毫秒 |

渐近复杂度相同，但**常数差几个数量级**——这就是向量化的重要性。

### 2.3 groupby 的代数本质

对分组键 $k$ 和聚合函数 $f$：

$$
\text{result}[k] = f(\{x_i \mid \text{key}(x_i) = k\})
$$

其中 $f$ 可以是 `sum`（$\sum$）、`mean`（$\frac{1}{n}\sum$）、`count`（$|\cdot|$）等。多列聚合就是把不同 $f$ 应用到不同列上。

---

## 三、代码实现

完整可运行代码见同目录下 [`02-NumPy与Pandas.py`](./02-NumPy与Pandas.py)。关键片段：

**向量化 vs 循环**：

```python
N = 1_000_000
x = rng.standard_normal(N)
y = rng.standard_normal(N)

# Python 循环（极慢）
s_loop = 0.0
for i in range(10000):              # 只算前 1 万，否则太慢
    s_loop += x[i] * y[i]

# NumPy 向量化（全部 N 个）
s_np = np.dot(x, y)                 # 几毫秒搞定
```

**广播：中心化**：

```python
M = np.arange(12).reshape(3, 4).astype(float)
row_mean = M.mean(axis=0)           # 形状 (4,)
M_centered = M - row_mean           # (3,4) - (4,) → 自动广播
```

**axis 口诀**：

```python
data = rng.standard_normal((3, 4))
data.sum(axis=0)   # 沿 axis=0（行方向）压缩 → 每列求和 → 形状 (4,)
data.sum(axis=1)   # 沿 axis=1（列方向）压缩 → 每行求和 → 形状 (3,)
# 记忆：axis=k 表示"沿第 k 轴方向压缩"，结果会去掉这一维
```

**DataFrame 与 groupby**：

```python
students = pd.DataFrame({...})

# 条件过滤
students[students["数学"] >= 80][["姓名", "数学"]]

# 多条件（必须用括号 + & | ~）
mask = (students["数学"] >= 80) & (students["英语"] >= 85)

# 新增列（向量化）
students["总分"] = students["数学"] + students["语文"] + students["英语"]

# groupby 多种聚合
students.groupby("班级").agg(
    数学均值=("数学", "mean"),
    数学最高=("数学", "max"),
    学生数=("姓名", "count"),
)

# 每班第一名：先排序再 groupby head
students.sort_values("总分", ascending=False).groupby("班级").head(1)
```

**loc vs iloc**：

```python
df.loc[0:2, ["姓名", "数学"]]   # 按标签（含端点 2）
df.iloc[0:3, 1:4]               # 按位置（不含端点，类似 Python 切片）
```

**缺失值处理**：

```python
df.isna().sum()                                  # 每列缺失数
df.fillna({"A": df["A"].mean(), "B": 0})         # 按列指定填充值
df.dropna()                                      # 删除含缺失的行
```

**代码讲解**：
- `(3,)` 与 `(3, 1)` 是不同形状：前者是一维数组，后者是列向量。两者相加会广播成 `(3, 3)`，这是初学者最常踩的坑
- `loc` 切片**包含**两端，`iloc` 切片**左闭右开**——区别于 Python 习惯
- `agg` 的命名聚合语法 `(列名, 函数名)` 让结果列名清晰可读
- `pivot_table` 长转宽、`melt` 宽转长，是机器学习特征工程中常用的数据变形

---

## 四、可视化说明

**广播的形状对齐**（以矩阵减行均值为例）：

```
   M (3, 4)               row_mean (4,) → 视为 (1, 4)
   ┌─────────────┐         ┌─────────────┐
   │ a b c d     │         │ ma mb mc md │   沿 axis=0 "复制" 3 份
   │ e f g h     │    -    └─────────────┘   →
   │ i j k l     │                              ┌─────────────┐
   └─────────────┘                              │ ma mb mc md │
                                                │ ma mb mc md │   (3, 4)
                                                │ ma mb mc md │
                                                └─────────────┘
   结果：每列减去该列均值（中心化）
```

**axis 口诀可视化**：

```
   data (3 行 × 4 列)

        col0  col1  col2  col3
   row0 [   ,    ,    ,    ]    ┐
   row1 [   ,    ,    ,    ]    │ axis=0 → 沿"行"方向压缩 → 每列求和 → 形状 (4,)
   row2 [   ,    ,    ,    ]    ┘

   axis=1 → 沿"列"方向压缩 → 每行求和 → 形状 (3,)
   ↑ 想象手指沿该方向"压扁"数组
```

**groupby 的 split-apply-combine**：

```
   原始表              分组(split)           聚合(apply)        合并(combine)
   ┌──────┬─────┐     ┌─ A 组 ─┐            mean by 班级        ┌──────┬──────┐
   │ 班级 │ 数学 │     │ A: 88  │                                 │ 班级 │ 数学 │
   │  A   │ 88  │     │ A: 92  │     ──→    A: mean(88,92,75)    │  A   │ 85.0 │
   │  A   │ 92  │     │ A: 75  │            B: mean(65,78,95)    │  B   │ 79.3 │
   │  B   │ 65  │     └────────┘            C: mean(60,82)       │  C   │ 71.0 │
   │  B   │ 78  │     ┌─ B 组 ─┐                                  └──────┴──────┘
   │  ... │ ... │     │ B: ... │
   └──────┴─────┘     └────────┘
```

---

## 五、常见问题与陷阱

1. **`for` 循环遍历 NumPy 数组**：违反向量化原则，慢几十倍。优先用 ufunc 或矩阵运算。
2. **广播形状错误**：`(3,)` 与 `(3,)` 相加是逐元素加，`(3,)` 与 `(3, 1)` 相加会广播成 `(3, 3)`。养成检查 `.shape` 的习惯。
3. **`copy` vs `view`**：切片 `a[1:3]` 是视图（改它会影响原数组），花式索引 `a[[0,2]]` 是拷贝。要拷贝时显式 `a[1:3].copy()`。
4. **`loc` 与 `iloc` 混淆**：`loc` 按标签（切片含端点），`iloc` 按位置（切片不含端点）。链式索引 `df[a][b]` 易触发 `SettingWithCopyWarning`，应改用 `df.loc[a, b]`。
5. **`SettingWithCopyWarning`**：选子集后修改可能作用于副本而非原表。安全做法：`df_filtered = df[mask].copy()` 明确拷贝。
6. **groupby 后忘了聚合**：`groupby` 返回的是 lazy 对象，必须接 `.mean()`/`.apply()` 等才会真正执行。
7. **整数列变成 float**：含缺失值的整数列会自动变 `float64`（NaN 是浮点）。要保留整数类型用 Pandas 的 `Int64`（可空整数）。

---

## 六、实践练习

完成以下练习巩固所学内容：

1. **图像批量归一化**（🟢入门）：用 NumPy 生成形状 `(100, 32, 32, 3)` 的随机"图像"数据，沿 batch 轴对每张图做 `(x - mean) / std` 归一化（注意广播），输出归一化后每张图的均值≈0、标准差≈1。
2. **Titanic 数据分析**（🟡进阶）：从 [seaborn 内置数据集](https://github.com/mwaskom/seaborn-data) 加载 `titanic`，用 Pandas 完成：①按 `class` 分组统计存活率；②按 `sex` × `class` 做透视表；③填补 `age` 缺失值（用同 class 中位数）。
3. **手写 groupby**（🔴高级）：不使用 Pandas 的 `groupby`，仅用 NumPy 和 Python dict 实现等价的 `group_mean(df, key_col, value_cols)` 函数，并在同一数据上与 Pandas 结果对比验证。

---

## 七、小结

本节核心要点：
- **NumPy ndarray** 是同质多维数组，所有 ML/DL 框架的底层数据结构
- **向量化** 用 ufunc 替代 Python 循环，提速几十倍，是性能第一优化点
- **广播** 让不同形状数组运算，规则"右对齐、1 可扩展、缺失当 1"
- **axis 口诀**：`axis=k` 表示沿第 k 轴"压缩"，结果去掉该维
- **Pandas DataFrame** 提供表格数据高层操作，`loc`/`iloc`、`groupby`、`merge`、`pivot_table` 是核心四件套
- **缺失值** 用 `isna`/`fillna`/`dropna` 处理，注意类型提升陷阱

---

## 八、扩展阅读

- 📖 **书籍**：《Python for Data Analysis》(McKinney，Pandas 作者) 第 4-10 章
- 📖 **书籍**：《NumPy Cookbook》—— 实战向
- 🔗 **文档**：[NumPy 广播规则](https://numpy.org/doc/stable/user/basics.broadcasting.html) - 官方说明
- 🔗 **教程**：[100 个 NumPy 练习](https://github.com/rougier/numpy-100)
- ➡️ **下一节**：[监督学习](../ml/01-监督学习.md)
