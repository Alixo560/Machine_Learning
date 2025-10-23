#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVM二分类器实验主程序
包含：
1. 线性核和高斯核SVM实验
2. 手动实现Hinge Loss和Cross-Entropy Loss线性分类器实验
"""

import numpy as np
import matplotlib.pyplot as plt
from data import load_data
from svm import run_svm_experiment
from classifier import run_linear_classifier_experiment

def run_comprehensive_experiment():
    """运行完整的二分类实验"""
    print("=" * 80)
    print("SVM二分类器综合实验")
    print("实验内容：")
    print("1. 线性核 vs 高斯核 SVM")
    print("2. Hinge Loss vs Cross-Entropy Loss 线性分类器")
    print("=" * 80)
    
    # 加载数据
    print("\n正在加载数据...")
    X_train, Y_train, X_test, Y_test = load_data()
    print(f"数据加载完成！")
    print(f"训练集: {X_train.shape[0]} 样本, {X_train.shape[1]} 特征")
    print(f"测试集: {X_test.shape[0]} 样本")
    print(f"标签分布: {np.bincount(Y_train)} (训练集), {np.bincount(Y_test)} (测试集)")
    
    # 实验1: SVM实验
    print("\n" + "="*60)
    print("实验1: SVM核函数比较")
    print("="*60)
    svm_results = run_svm_experiment()
    
    # 实验2: 线性分类器实验
    print("\n" + "="*60)
    print("实验2: 线性分类器损失函数比较")
    print("="*60)
    linear_results, hinge_history, ce_history = run_linear_classifier_experiment()
    
    # 综合比较
    print("\n" + "="*80)
    print("综合实验结果比较")
    print("="*80)
    
    # 提取最佳结果
    svm_linear_best = max(svm_results['Linear (默认)']['accuracy'], svm_results['Linear (最优)']['accuracy'])
    svm_rbf_best = max(svm_results['RBF (默认)']['accuracy'], svm_results['RBF (最优)']['accuracy'])
    linear_hinge_best = linear_results['Hinge Loss']['accuracy']
    linear_ce_best = linear_results['Cross-Entropy Loss']['accuracy']
    
    # 创建综合比较表
    print(f"{'模型类型':<20} {'具体方法':<25} {'准确率':<8} {'F1值':<8}")
    print("-" * 70)
    print(f"{'SVM':<20} {'线性核':<25} {svm_linear_best:<8.4f} {max(svm_results['Linear (默认)']['f1'], svm_results['Linear (最优)']['f1']):<8.4f}")
    print(f"{'SVM':<20} {'高斯核':<25} {svm_rbf_best:<8.4f} {max(svm_results['RBF (默认)']['f1'], svm_results['RBF (最优)']['f1']):<8.4f}")
    print(f"{'线性分类器':<20} {'Hinge Loss':<25} {linear_hinge_best:<8.4f} {linear_results['Hinge Loss']['f1']:<8.4f}")
    print(f"{'线性分类器':<20} {'Cross-Entropy':<25} {linear_ce_best:<8.4f} {linear_results['Cross-Entropy Loss']['f1']:<8.4f}")
    
    # 找出最佳模型
    all_results = {
        'SVM-线性核': svm_linear_best,
        'SVM-高斯核': svm_rbf_best,
        '线性-Hinge': linear_hinge_best,
        '线性-CrossEntropy': linear_ce_best
    }
    
    best_model = max(all_results, key=all_results.get)
    best_accuracy = all_results[best_model]
    
    print(f"\n最佳模型: {best_model}")
    print(f"最佳准确率: {best_accuracy:.4f}")
    
    # 分析结论
    print(f"\n实验结论:")
    print(f"1. SVM方法中，{'高斯核' if svm_rbf_best > svm_linear_best else '线性核'}表现更好")
    print(f"2. 线性分类器中，{'Cross-Entropy Loss' if linear_ce_best > linear_hinge_best else 'Hinge Loss'}表现更好")
    print(f"3. 整体最佳方法是: {best_model}")
    
    # 生成综合比较图
    print(f"\n生成综合比较图...")
    plot_comprehensive_comparison(all_results)
    
    return svm_results, linear_results

def plot_comprehensive_comparison(results):
    """绘制综合比较图"""
    models = list(results.keys())
    accuracies = list(results.values())
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 准确率比较
    colors = ['skyblue', 'lightcoral', 'lightgreen', 'gold']
    bars = ax1.bar(models, accuracies, color=colors)
    ax1.set_title('所有模型准确率比较', fontsize=14, fontweight='bold')
    ax1.set_ylabel('准确率')
    ax1.set_ylim(0, 1)
    ax1.tick_params(axis='x', rotation=45)
    
    # 添加数值标签
    for bar, acc in zip(bars, accuracies):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # 模型类型分组比较
    svm_acc = [acc for model, acc in results.items() if 'SVM' in model]
    linear_acc = [acc for model, acc in results.items() if '线性' in model]
    
    categories = ['SVM方法', '线性分类器']
    category_acc = [max(svm_acc), max(linear_acc)]
    
    bars2 = ax2.bar(categories, category_acc, color=['lightblue', 'lightgreen'])
    ax2.set_title('方法类型比较', fontsize=14, fontweight='bold')
    ax2.set_ylabel('最佳准确率')
    ax2.set_ylim(0, 1)
    
    # 添加数值标签
    for bar, acc in zip(bars2, category_acc):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('comprehensive_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 运行完整实验
    svm_results, linear_results = run_comprehensive_experiment()
    
    print("\n" + "="*80)
    print("实验完成！")
    print("生成的文件:")
    print("- svm_comparison.png: SVM模型比较图")
    print("- linear_classifier_comparison.png: 线性分类器比较图")
    print("- comprehensive_comparison.png: 综合比较图")
    print("="*80)
