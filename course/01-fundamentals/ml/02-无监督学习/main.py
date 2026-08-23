import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from kmeans import test_kmeans
from pca import test_pca
from clustering_eval import test_clustering_eval
from visualization import show_all


def main():
    print("=" * 60)
    print("无监督学习 - 课程代码演示")
    print("=" * 60)

    test_kmeans()
    print()
    test_pca()
    print()
    test_clustering_eval()
    print()

    try:
        show_all()
    except Exception as e:
        print(f"可视化生成失败: {e}")

    print("\n" + "=" * 60)
    print("课程要点总结:")
    print("=" * 60)
    print("1. 无监督学习从无标签数据发现结构, 核心是聚类与降维")
    print("2. K-Means 用分配-更新迭代最小化簇内平方和, 假设球形簇")
    print("3. 选 K 用肘部法则或轮廓系数 (后者不依赖真实标签)")
    print("4. K-Means 对非球形簇失败 → DBSCAN/谱聚类/GMM")
    print("5. PCA 本质是对中心化数据做 SVD, 主成分 = V 的列")
    print("6. PCA 必须先标准化; 用解释方差比选维度 (常取累计 95%)")


if __name__ == "__main__":
    main()