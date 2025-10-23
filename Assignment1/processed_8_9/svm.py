import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC 
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from data import load_data,find_best_svm_params
import matplotlib.pyplot as plt
import time

# SVM分类器训练函数
def train_svm(X_train,Y_train,kernel='linear',C=1.0,gamma='scale'):
    """
    训练SVM分类器
    kernel: 核函数类型（'linear'线性核,'rbf'高斯核）
    C: 惩罚系数（用于错误分类的情况）
    gamma: 高斯核函数的参数，控制单个训练样本的影响范围
    """
    print(f"正在训练 {kernel} 核SVM (C={C},gamma={gamma})...")
    start=time.time()
    
    model=SVC(kernel=kernel,C=C,gamma=gamma,random_state=42)        
    model.fit(X_train,Y_train)
    
    duration=time.time()-start
    print(f"训练完成，用时: {duration:.2f}秒")
    
    return model,duration

def test_model(model,X_test,Y_test,title=None,show_confusion_matrix=True):
    """
    评估模型性能
    title:模型标题
    show_confusion_matrix:是否显示混淆矩阵
    """
    if title is not None:
        print(f"\n=== {title} ===")
    
    start=time.time()
    Y_pred=model.predict(X_test)
    pred_time=time.time()-start
    
    # 计算各性能指标
    acc=accuracy_score(Y_test,Y_pred)
    prec=precision_score(Y_test,Y_pred,average='binary')
    rec=recall_score(Y_test,Y_pred,average='binary')
    f1=f1_score(Y_test,Y_pred,average='binary')
    
    # 输出结果
    print(f"准确率: {acc:.4f}")
    print(f"精确率: {prec:.4f}")
    print(f"召回率: {rec:.4f}")
    print(f"F1值: {f1:.4f}")
    print(f"预测用时: {pred_time:.4f}秒")
    
    # 显示混淆矩阵
    if show_confusion_matrix:
        cm=confusion_matrix(Y_test,Y_pred)
        print(f"混淆矩阵:")
        print(f"        预测")
        print(f"实际  {cm[0,0]:4d} {cm[0,1]:4d}")
        print(f"      {cm[1,0]:4d} {cm[1,1]:4d}")
        print()
    
    return acc,prec,rec,f1,pred_time

def plot_svm_comparison(res):
    """绘制SVM模型比较图"""
    models=list(res.keys())
    metrics=['accuracy','precision','recall','f1']
    
    fig,axes=plt.subplots(2,2,figsize=(12,10))
    axes=axes.flatten()
    
    for i,metric in enumerate(metrics):
        values=[res[model][metric] for model in models]
        bars=axes[i].bar(models,values,color=['skyblue','lightcoral'])
        axes[i].set_title(f'{metric.capitalize()} 比较')
        axes[i].set_ylabel(metric.capitalize())
        axes[i].set_ylim(0,1)
        
        # 在柱状图上添加数值标签
        for bar,value in zip(bars,values):
            axes[i].text(bar.get_x() + bar.get_width()/2,bar.get_height() + 0.01,
                        f'{value:.3f}',ha='center',va='bottom')
    
    plt.tight_layout()
    plt.savefig('svm_comparison.png',dpi=300,bbox_inches='tight')
    plt.show()

def run_svm_experiment():
    """运行完整的SVM实验"""
    print("=" * 60)
    print("SVM二分类实验：线性核 vs 高斯核")
    print("=" * 60)
    
    # 加载数据
    X_train,Y_train,X_test,Y_test=load_data()
    
    # 1. 使用默认参数训练SVM
    print("\n1. 使用默认参数训练SVM模型")
    print("-" * 40)
    
    # 线性核SVM
    svm_linear,linear_train_time=train_svm(X_train,Y_train,kernel='linear',C=1.0)
    linear_res=test_model(svm_linear,X_test,Y_test,title='SVM Linear (默认参数)')
    
    # RBF核SVM
    svm_rbf,rbf_train_time=train_svm(X_train,Y_train,kernel='rbf',C=1.0,gamma='scale')
    rbf_res=test_model(svm_rbf,X_test,Y_test,title='SVM RBF (默认参数)')
    
    # 2. 超参数优化
    print("\n2. 超参数优化")
    print("-" * 40)
    try:
        best_models=find_best_svm_params(X_train,Y_train)
    except Exception as e:
        print(f"超参数优化失败: {e}")
        print("使用默认参数继续实验...")
        # 使用默认参数作为"最优"参数
        best_models = {
            'linear': SVC(kernel='linear', C=1.0, random_state=42),
            'rbf': SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
        }
        best_models['linear'].fit(X_train, Y_train)
        best_models['rbf'].fit(X_train, Y_train)
    
    # 使用最优参数重新训练和测试
    print("\n3. 使用最优参数重新训练")
    print("-" * 40)
    
    # 最优线性核SVM
    opt_linear=best_models['linear']
    opt_linear_res=test_model(opt_linear,X_test,Y_test,title='SVM Linear (最优参数)')
    
    # 最优RBF核SVM
    opt_rbf=best_models['rbf']
    opt_rbf_res=test_model(opt_rbf,X_test,Y_test,title='SVM RBF (最优参数)')
    
    # 4. 结果汇总和比较
    print("\n4. 结果汇总")
    print("=" * 60)
    
    res={
        'Linear (默认)': {
            'accuracy': linear_res[0],
            'precision': linear_res[1],
            'recall': linear_res[2],
            'f1': linear_res[3],
            'train_time': linear_train_time,
            'pred_time': linear_res[4]
        },
        'RBF (默认)': {
            'accuracy': rbf_res[0],
            'precision': rbf_res[1],
            'recall': rbf_res[2],
            'f1': rbf_res[3],
            'train_time': rbf_train_time,
            'pred_time': rbf_res[4]
        },
        'Linear (最优)': {
            'accuracy': opt_linear_res[0],
            'precision': opt_linear_res[1],
            'recall': opt_linear_res[2],
            'f1': opt_linear_res[3],
            'train_time': 'N/A',
            'pred_time': opt_linear_res[4]
        },
        'RBF (最优)': {
            'accuracy': opt_rbf_res[0],
            'precision': opt_rbf_res[1],
            'recall': opt_rbf_res[2],
            'f1': opt_rbf_res[3],
            'train_time': 'N/A',
            'pred_time': opt_rbf_res[4]
        }
    }
    
    # 打印结果表格
    print(f"{'模型':<15} {'准确率':<8} {'精确率':<8} {'召回率':<8} {'F1值':<8} {'训练时间':<10} {'预测时间':<10}")
    print("-" * 80)
    for model,metrics in res.items():
        train_time_str=f"{metrics['train_time']:.2f}s" if metrics['train_time'] != 'N/A' else 'N/A'
        print(f"{model:<15} {metrics['accuracy']:<8.4f} {metrics['precision']:<8.4f} "
              f"{metrics['recall']:<8.4f} {metrics['f1']:<8.4f} {train_time_str:<10} {metrics['pred_time']:<10.4f}s")
    
    # 绘制比较图
    print("\n5. 生成比较图表")
    print("-" * 40)
    plot_svm_comparison(res)
    
    # 结论
    print("\n6. 实验结论")
    print("-" * 40)
    best_acc=max(res[model]['accuracy'] for model in res.keys())
    best_model=[model for model in res.keys() if res[model]['accuracy'] == best_acc][0]
    
    print(f"最佳模型: {best_model}")
    print(f"最佳准确率: {best_acc:.4f}")
    
    # 核函数比较
    linear_best=max(res['Linear (默认)']['accuracy'],res['Linear (最优)']['accuracy'])
    rbf_best=max(res['RBF (默认)']['accuracy'],res['RBF (最优)']['accuracy'])
    
    print(f"\n核函数比较:")
    print(f"线性核最佳准确率: {linear_best:.4f}")
    print(f"高斯核最佳准确率: {rbf_best:.4f}")
    
    if rbf_best > linear_best:
        print("高斯核在此数据集上表现更好")
    elif linear_best > rbf_best:
        print("线性核在此数据集上表现更好")
    else:
        print("两种核函数表现相当")
    
    return res

if __name__ == '__main__':
    # 运行完整的SVM实验
    res=run_svm_experiment()