# -*- coding: utf-8 -*-
"""
NumPy 与 Pandas —— 配套代码
课程：programming/02-NumPy与Pandas
说明：演示 NumPy 向量化/广播、Pandas DataFrame 与分组聚合。
运行：python 02-NumPy与Pandas.py
"""

import time

import numpy as np
import pandas as pd

np.set_printoptions(precision=4, suppress=True)
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title: str) -> None:
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# ============================================================
# 1. NumPy 数组：创建与基本属性
# ============================================================
section("1. NumPy 数组基础")

a = np.array([1, 2, 3, 4, 5])
b = np.arange(2, 14, 2).reshape(2, 3)   # [2,4,6,8,10,12] 共 6 个元素
c = np.linspace(0, 1, 5)            # 0 到 1 间均匀取 5 个点
d = np.zeros((2, 3))
e = np.eye(3)                       # 单位阵

print(f"  a = {a}, dtype={a.dtype}, ndim={a.ndim}, shape={a.shape}")
print(f"  b =\n{b}\n     shape={b.shape}")
print(f"  c (linspace) = {c}")
print(f"  e (eye) =\n{e}")

# 随机数（推荐用 default_rng）
rng = np.random.default_rng(42)
print(f"  标准正态 2x3 =\n{rng.standard_normal((2, 3))}")
print(f"  randint [0,10) 形状(5,) = {rng.integers(0, 10, size=5)}")

# ============================================================
# 2. 向量化运算：告别 for 循环
# ============================================================
section("2. 向量化运算 vs Python 循环")

# 大数组点积，对比两种写法的速度
N = 1_000_000
x = rng.standard_normal(N)
y = rng.standard_normal(N)

# Python 原生循环（极慢，只取前 10000 演示）
t0 = time.perf_counter()
s_loop = 0.0
for i in range(10000):
    s_loop += x[i] * y[i]
t_loop = (time.perf_counter() - t0) * 1000

# NumPy 向量化
t0 = time.perf_counter()
s_np = np.dot(x, y)
t_np = (time.perf_counter() - t0) * 1000

print(f"  数组长度 N = {N}")
print(f"  Python 循环（仅前 10000 项）: {t_loop:.3f} ms, 部分和={s_loop:.2f}")
print(f"  NumPy 向量化（全部 N 项）   : {t_np:.3f} ms, 完整和={s_np:.2f}")
print(f"  → 向量化在更大数据量上仍快数十倍以上")

# 通用函数 (ufunc)：对每个元素独立运算
arr = np.array([0.0, 1.0, 2.0, 3.0])
print(f"\n  arr = {arr}")
print(f"  np.exp(arr) = {np.exp(arr)}")
print(f"  np.log(np.exp(arr)) = {np.log(np.exp(arr))}")
print(f"  np.sqrt(arr) = {np.sqrt(arr)}")
print(f"  arr > 1.5 (布尔掩码) = {arr > 1.5}")

# ============================================================
# 3. 广播 (Broadcasting)
# ============================================================
section("3. 广播规则")

# 规则：从右往左对齐维度，某维度为 1 或缺失则可广播
# 形状 (3, 4) + (4,) → (4,) 视为 (1, 4) → 广播为 (3, 4)
M = np.arange(12).reshape(3, 4).astype(float)
row_mean = M.mean(axis=0)            # 形状 (4,)
M_centered = M - row_mean            # 减去每列均值（中心化）

print(f"  M (3x4) =\n{M}")
print(f"  row_mean (4,) = {row_mean}")
print(f"  M - row_mean (自动广播) =\n{M_centered}")
print(f"  验证每列均值≈0: {M_centered.mean(axis=0)}")

# 形状 (3, 1) + (1, 4) → 广播为 (3, 4)
col_vec = np.array([[10], [20], [30]])      # (3, 1)
row_vec = np.array([1, 2, 3, 4])             # (4,) → 视为 (1, 4)
print(f"\n  col_vec (3,1) + row_vec (1,4) → 广播为 (3,4):")
print(col_vec + row_vec)

# 常见陷阱：形状 (3,) 和 (3,1) 不同
a1 = np.array([1, 2, 3])           # (3,)
a2 = np.array([[1], [2], [3]])     # (3, 1)
print(f"\n  (3,) + (3,) = {a1 + a1}        ← 逐元素加")
print(f"  (3,) + (3,1) =\n{a1 + a2}  ← 广播成 (3,3)")

# ============================================================
# 4. 索引与切片
# ============================================================
section("4. 索引、切片与布尔掩码")

mat = rng.integers(0, 100, size=(5, 5))
print(f"  mat =\n{mat}")
print(f"  mat[1, 2]     = {mat[1, 2]}         (单个元素)")
print(f"  mat[0, :]     = {mat[0, :]}         (第 0 行)")
print(f"  mat[:, 1]     = {mat[:, 1]}         (第 1 列)")
print(f"  mat[1:4, 1:4] =\n{mat[1:4, 1:4]}    (子块)")

# 布尔索引：筛选满足条件的元素
mask = mat > 50
print(f"  mat > 50 (掩码) =\n{mask}")
print(f"  mat[mat > 50]   = {mat[mat > 50]}  (拉平为满足条件的元素)")
print(f"  np.where(mat > 50, mat, 0) =\n{np.where(mat > 50, mat, 0)}")

# 花式索引（用整数数组索引）
idx = np.array([0, 2, 4])
print(f"  mat[[0, 2, 4]] (花式索引取行) =\n{mat[idx]}")

# ============================================================
# 5. 聚合与轴
# ============================================================
section("5. 聚合运算与 axis 理解")

data = rng.standard_normal((3, 4))
print(f"  data (3x4) =\n{data}")
print(f"  data.sum()        = {data.sum():.4f}   (全部求和)")
print(f"  data.sum(axis=0)  = {data.sum(axis=0)}  (每列求和，沿行方向压缩 → 形状(4,))")
print(f"  data.sum(axis=1)  = {data.sum(axis=1)}  (每行求和，沿列方向压缩 → 形状(3,))")
print(f"  data.mean(axis=0) = {data.mean(axis=0)}")
print(f"  data.max(axis=1)  = {data.max(axis=1)}")
print(f"  data.argmax(axis=1) = {data.argmax(axis=1)}  (每行最大值的列索引)")
print("  口诀：axis=k 表示'沿第 k 轴方向压缩'，结果会去掉这一维")

# keepdims 保持维度，便于广播
print(f"  data.sum(axis=0, keepdims=True) 形状 = {data.sum(axis=0, keepdims=True).shape}")

# ============================================================
# 6. Pandas DataFrame：构建与查看
# ============================================================
section("6. Pandas DataFrame 基础")

# 模拟学生成绩数据
students = pd.DataFrame({
    "学号": [f"S{1000 + i}" for i in range(8)],
    "姓名": ["小明", "小红", "小华", "小丽", "小强", "小芳", "小军", "小娟"],
    "班级": ["A", "A", "A", "B", "B", "B", "C", "C"],
    "数学": [88, 92, 75, 65, 78, 95, 60, 82],
    "语文": [80, 85, 78, 70, 88, 92, 75, 79],
    "英语": [90, 78, 85, 60, 72, 88, 80, 86],
})
print(students)
print(f"\n  shape = {students.shape}")
print(f"  columns = {list(students.columns)}")
print(f"  dtypes:\n{students.dtypes}")
print(f"\n  describe():\n{students.describe()}")
print(f"\n  info():")
students.info()

# ============================================================
# 7. 选择、过滤与赋值
# ============================================================
section("7. 选择、过滤与赋值")

# 选择列
print("  选择单列 (Series):")
print(students["数学"].head(3))
print("\n  选择多列 (DataFrame):")
print(students[["姓名", "数学", "英语"]])

# loc（按标签）vs iloc（按位置）
print("\n  loc: 按标签选行/列")
print(students.loc[0:2, ["姓名", "数学"]])
print("\n  iloc: 按位置选行/列")
print(students.iloc[0:3, 1:4])

# 条件过滤
print("\n  数学 >= 80 的学生:")
print(students[students["数学"] >= 80][["姓名", "数学"]])

# 多条件：& | ~（必须用括号）
mask = (students["数学"] >= 80) & (students["英语"] >= 85)
print("\n  数学>=80 且 英语>=85 的学生:")
print(students.loc[mask, ["姓名", "数学", "英语"]])

# 新增列（向量化赋值）
students["总分"] = students["数学"] + students["语文"] + students["英语"]
students["平均分"] = students["总分"] / 3
print("\n  新增 总分/平均分 后:")
print(students[["姓名", "总分", "平均分"]])

# ============================================================
# 8. 分组聚合 (groupby)
# ============================================================
section("8. 分组聚合 groupby")

# 按班级分组求每科平均
print("  按班级分组求均值:")
class_mean = students.groupby("班级")[["数学", "语文", "英语", "总分"]].mean()
print(class_mean)

# 多种聚合函数
print("\n  按班级分组，多种聚合:")
agg_result = students.groupby("班级").agg(
    数学均值=("数学", "mean"),
    数学最高=("数学", "max"),
    语文均值=("语文", "mean"),
    学生数=("姓名", "count"),
)
print(agg_result)

# 排序
print("\n  按总分降序排序 top 3:")
top3 = students.sort_values("总分", ascending=False).head(3)
print(top3[["姓名", "班级", "总分"]])

# 每班第一名：先排序再 groupby head
print("\n  每班总分第一名:")
top_per_class = (students.sort_values("总分", ascending=False)
                 .groupby("班级").head(1))
print(top_per_class[["班级", "姓名", "总分"]])

# ============================================================
# 9. 缺失值处理
# ============================================================
section("9. 缺失值处理")

df_missing = pd.DataFrame({
    "A": [1, 2, np.nan, 4, 5],
    "B": [10, np.nan, np.nan, 40, 50],
    "C": ["x", "y", "z", np.nan, "w"],
})
print("  含缺失值的 DataFrame:")
print(df_missing)
print(f"\n  isna():\n{df_missing.isna()}")
print(f"\n  每列缺失数:\n{df_missing.isna().sum()}")

# 填充
filled = df_missing.fillna({"A": df_missing["A"].mean(), "B": 0, "C": "未知"})
print(f"\n  按列填充（A 用均值, B 用 0, C 用 '未知'）:")
print(filled)

# 删除含缺失值的行
print(f"\n  dropna() 删除任何含缺失值的行:")
print(df_missing.dropna())

# ============================================================
# 10. 合并与透视
# ============================================================
section("10. 合并 (merge) 与透视 (pivot_table)")

# 班级信息表
classes = pd.DataFrame({
    "班级": ["A", "B", "C"],
    "班主任": ["张老师", "李老师", "王老师"],
    "教室": ["101", "102", "103"],
})

# merge: 类似 SQL JOIN
merged = students.merge(classes, on="班级", how="left")
print("  students merge classes:")
print(merged[["姓名", "班级", "班主任", "教室"]].head(4))

# pivot_table: 长表转宽表
print("\n  pivot_table: 按班级 vs 科目均值")
pivot = students.pivot_table(
    index="班级",
    values=["数学", "语文", "英语"],
    aggfunc="mean",
)
print(pivot)

# melt: 宽表转长表（机器学习中常用）
print("\n  melt: 把成绩列转为长格式")
long_df = students.melt(
    id_vars=["姓名", "班级"],
    value_vars=["数学", "语文", "英语"],
    var_name="科目",
    value_name="分数",
)
print(long_df.head(6))

print("\n运行完毕 ✅")
