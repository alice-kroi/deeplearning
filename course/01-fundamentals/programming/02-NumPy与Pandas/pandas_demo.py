import numpy as np
import pandas as pd


def test_pandas():
    print("=" * 50)
    print("Pandas DataFrame 演示")
    print("=" * 50)

    print(f"\n1. 创建 DataFrame")
    students = pd.DataFrame({
        "姓名": ["张三", "李四", "王五", "赵六", "钱七", "孙八"],
        "班级": ["A", "A", "B", "B", "C", "C"],
        "数学": [88, 92, 75, 65, 82, 60],
        "语文": [78, 85, 90, 72, 88, 68],
        "英语": [95, 88, 76, 80, 90, 70],
    })
    print(f"   学生成绩表:")
    print(students)

    print(f"\n2. 数据选择 - loc vs iloc")
    print(f"   loc 按标签 (含端点):")
    print(f"   students.loc[0:2, ['姓名', '数学']]:")
    print(students.loc[0:2, ["姓名", "数学"]])
    print(f"   iloc 按位置 (不含端点):")
    print(f"   students.iloc[0:3, 0:2]:")
    print(students.iloc[0:3, 0:2])

    print(f"\n3. 条件过滤")
    mask = students["数学"] >= 80
    print(f"   数学 >= 80:")
    print(students[mask][["姓名", "数学"]])

    mask_multi = (students["数学"] >= 80) & (students["英语"] >= 85)
    print(f"   数学 >= 80 且 英语 >= 85:")
    print(students[mask_multi][["姓名", "数学", "英语"]])

    print(f"\n4. 新增列 (向量化运算)")
    students["总分"] = students["数学"] + students["语文"] + students["英语"]
    students["平均分"] = students["总分"] / 3
    print(f"   添加总分和平均分:")
    print(students[["姓名", "总分", "平均分"]])

    print(f"\n5. groupby 分组聚合")
    grouped = students.groupby("班级").agg(
        数学均值=("数学", "mean"),
        数学最高=("数学", "max"),
        学生数=("姓名", "count"),
        总分均值=("总分", "mean"),
    )
    print(f"   按班级分组统计:")
    print(grouped)

    print(f"\n6. 每班第一名")
    top_per_class = students.sort_values("总分", ascending=False).groupby("班级").head(1)
    print(top_per_class[["班级", "姓名", "总分"]])

    print(f"\n7. 缺失值处理")
    df_with_nan = students.copy()
    df_with_nan.loc[2, "数学"] = np.nan
    df_with_nan.loc[4, "英语"] = np.nan
    print(f"   含缺失值的数据:")
    print(df_with_nan)
    print(f"   每列缺失数: {df_with_nan.isna().sum().to_dict()}")
    df_filled = df_with_nan.fillna({
        "数学": df_with_nan["数学"].mean(),
        "英语": 0,
    })
    print(f"   填充后:")
    print(df_filled[["姓名", "数学", "英语"]])

    print(f"\n8. merge 合并")
    classes = pd.DataFrame({
        "班级": ["A", "B", "C"],
        "班主任": ["王老师", "李老师", "张老师"],
    })
    merged = students.merge(classes, on="班级")
    print(f"   合并班主任信息:")
    print(merged[["姓名", "班级", "班主任", "总分"]])

    print(f"\n9. pivot_table 透视表")
    pivot = pd.pivot_table(students, values="总分", index="班级", aggfunc=["mean", "max", "min"])
    print(f"   透视表 (班级 × 总分统计):")
    print(pivot)

    print(f"\n10. 常用方法速查")
    print(f"   describe():")
    print(students.describe())


if __name__ == "__main__":
    test_pandas()