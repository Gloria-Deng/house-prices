<p align="right">
  <a href="README.md">
    <img src="https://img.shields.io/badge/Language-English-blue?style=for-the-badge" alt="Switch to English">
  </a>
</p>

# 房价高级回归分析与混合集成（House Prices）

**Kaggle House Prices - Advanced Regression Techniques** 独立工程实现。围绕艾姆斯（Ames）住宅 79 个建筑物理、地段与装修特征完成对称对数空间回归建模与鲁棒集成，评测指标为预测价格与真实成交价的 **RMSLE（对数均方根误差）**。

---

## 核心成绩与方法特点

- **公开榜最优得分**：**RMSLE = 0.10612**（提交编号 `58210550`）。

---

## 原创技术方案

1. **建筑学领域组合与质量交叉特征工程（`src/train_regression.py`）**：
   - 构造核心面积聚合变量：`TotalSF`（地下室+一楼+二楼总实用面积）、等效卫浴指数 `TotalBath`、门廊复合面积 `TotalPorchSF`；
   - 提取生命周期衰退变量（建造房龄 `HouseAge`、改造后时间 `RemodAge`）以及综合品质-对数面积非线性交叉项 `Qual_x_TotalSF`。
2. **线性稳健正则化回归 + 非线性树模型异构协同**：
   - 使用对异常豪宅离群点具备强鲁棒性的 `RobustScaler` 结合独热稀疏编码训练 10 折 Ridge 回归；
   - 同步在对数目标域（ $\log(1 + \text{SalePrice})$ ）下训练低复杂度叶子受限的梯度提升树，结合误差正交的线性平滑与高阶分段特征完成加权融合与逆变换恢复。

---

## 仓库结构

```text
house-prices/
├── src/
│   └── train_regression.py  # 特征工程与 10 折 Ridge + LightGBM 集成回归脚本
├── requirements.txt
└── LICENSE
```

---

## 快速开始

```bash
pip install -r requirements.txt
python src/train_regression.py --data-dir data --output outputs/submission.csv
```
