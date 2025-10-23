# SVM二分类器实验项目

本项目实现了基于MNIST数字8和9的二分类实验，包含SVM核函数比较和手动实现的线性分类器。

## 📊 数据集信息

- **数据来源**: MNIST数字8和9的简化版本
- **类别**: 数字8和9
- **图像尺寸**: 28×28 灰度图
- **训练集**: 11,800 张 (8: 5,851张, 9: 5,949张)
- **测试集**: 1,983 张 (8: 974张, 9: 1,009张)

## 📁 项目结构

```
processed_8_9/
├── README.md                    # 项目说明文档
├── data.py                      # 数据加载和预处理
├── svm.py                       # SVM实验（线性核 vs 高斯核）
├── classifier.py                # 手动实现线性分类器（Hinge Loss vs Cross-Entropy）
├── main_experiment.py           # 主实验程序，整合所有实验
├── training.pt                  # 训练集数据
├── test.pt                      # 测试集数据
└── requirements.txt             # 依赖包列表
```

## 🚀 快速开始

### 环境要求

```bash
pip install -r requirements.txt
```

### 运行实验

```bash
# 运行完整实验（推荐）
python main_experiment.py

# 或分别运行各个实验
python svm.py              # SVM核函数比较
python svm_simple.py       # 简化版SVM实验
python classifier.py       # 线性分类器比较
```

## 🔬 实验内容

### 1. SVM核函数比较
- **线性核函数**: 使用sklearn的SVC实现
- **高斯核函数(RBF)**: 使用sklearn的SVC实现
- **超参数优化**: 网格搜索找到最佳C和gamma参数
- **性能评估**: 准确率、精确率、召回率、F1值、混淆矩阵
- **时间统计**: 训练时间和预测时间

### 2. 手动实现线性分类器
- **Hinge Loss**: 手动实现梯度下降优化
- **Cross-Entropy Loss**: 手动实现梯度下降优化
- **详细比较**: 损失曲线、性能指标、特性分析
- **可视化**: 训练过程图表和结果对比

## 📈 输出结果

### 控制台输出
- 详细的训练过程
- 性能指标表格
- 实验结论分析

### 生成图片
- `svm_comparison.png` - SVM模型比较
- `linear_classifier_comparison.png` - 线性分类器比较
- `comprehensive_comparison.png` - 综合比较
- `loss_curves.png` - 损失函数训练曲线

## 💻 数据加载示例

```python
import torch
from data import load_data

# 方法1: 直接使用torch加载
train_data = torch.load('training.pt')
test_data = torch.load('test.pt')
X_train, y_train = train_data
X_test, y_test = test_data

# 方法2: 使用项目提供的加载函数（推荐）
X_train, y_train, X_test, y_test = load_data()
```

## 🔧 数据预处理

项目自动完成以下预处理步骤：
1. **标签映射**: {8,9} → {0,1} (8→0, 9→1)
2. **图像展平**: (N, 28, 28) → (N, 784)
3. **数据标准化**: 使用StandardScaler进行归一化
4. **类型转换**: 转换为numpy数组供sklearn使用

## 📊 实验指标

所有实验都会输出以下性能指标：
- **准确率 (Accuracy)**: 正确分类的样本比例
- **精确率 (Precision)**: 预测为正类中实际为正类的比例
- **召回率 (Recall)**: 实际正类中被正确预测的比例
- **F1值**: 精确率和召回率的调和平均
- **混淆矩阵**: 详细的分类结果统计


### 中文字体显示问题
确保系统安装了SimHei字体，或修改代码中的字体设置。


## 🔍 技术细节

### SVM实现
- 使用sklearn的SVC类
- 支持线性核和高斯核
- 自动超参数优化
- 交叉验证评估

### 线性分类器实现
- 手动实现梯度下降
- 支持Hinge Loss和Cross-Entropy Loss
- L2正则化防止过拟合
- 详细的训练过程可视化

