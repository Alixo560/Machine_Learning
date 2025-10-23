#-*- coding: utf-8 -*-
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC 
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
from data import load_data
from svm import test_model
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['SimHei'] #用来正常显示中文标签

# 分类模型
# 各损失函数正则化，避免过拟合
class Classifier:
    def __init__(self,input_dim,learning_rate=0.01,epochs=1000,loss_type="hinge"):
        self.w=np.random.randn(input_dim)   # 初始化权重
        self.b=np.random.randn(1)           # 初始化偏置
        self.lr=learning_rate               # 学习率
        self.epochs=epochs                  # 迭代次数
        self.loss_type=loss_type            # 损失函数：hinge/cross-Entropy
    
    # 预测函数线性输出
    def predict_raw(self,X):
        return np.dot(X,self.w)+self.b
    
    # Hinge Loss
    def hinge_loss(self,X,Y,lambda_reg=0.01):
        Y_raw=self.predict_raw(X)
        # Hinge Loss公式：max(0,1-Y*Y_raw)，Y需为±1
        loss=np.mean(np.maximum(0,1-Y*Y_raw))
        # 加上L2正则化（权重衰减）防止过拟合，控制间隔宽度
        reg_loss=lambda_reg*np.sum(self.w**2)
        return loss+reg_loss
    
    # Cross-Entropy Loss
    def cross_Entropy_loss(self,X,Y,lambda_reg=0.01):
        Y_raw=self.predict_raw(X)
        # Sigmoid激活（将线性输出转为0-1概率）
        Y_prob=1/(1+np.exp(-Y_raw))
        # Cross-Entropy Loss公式（Y需为0/1）
        loss=-np.mean(Y*np.log(Y_prob+1e-10)+(1-Y)*np.log(1-Y_prob+1e-10))
        # 加上L2正则化
        reg_loss=lambda_reg*np.sum(self.w**2)
        return loss+reg_loss
    
    # 梯度计算
    def compute_gradient(self,X,Y,lambda_reg=0.01):
        n_samples=X.shape[0]
        Y_raw=self.predict_raw(X)
        
        if self.loss_type=="hinge":
            # Hinge Loss梯度（仅当1-Y*Y_raw>0时梯度非零）
            mask=(1-Y*Y_raw)>0
            dw=(-1/n_samples)*np.dot(X.T,Y*mask)+2*lambda_reg*self.w
            db=(-1/n_samples)*np.sum(Y*mask)
        else:  # cross-Entropy
            # Cross-Entropy Loss梯度（Sigmoid激活后）
            Y_prob=1/(1+np.exp(-Y_raw))
            dw=(1/n_samples)*np.dot(X.T,(Y_prob-Y))+2*lambda_reg*self.w
            db=(1/n_samples)*np.sum(Y_prob-Y)
        return dw,db
    
    # 模型训练
    def train(self,X,Y):
        loss_history=[]
        for epoch in range(self.epochs):
            # 计算损失
            if self.loss_type=="hinge":
                # Hinge Loss要求标签为±1，需转换（若原始标签为0/1）
                Y_hinge=2*Y-1  # 0→-1，1→1
                loss=self.hinge_loss(X,Y_hinge)
                dw,db=self.compute_gradient(X,Y_hinge)
            else:
                loss=self.cross_Entropy_loss(X,Y)
                dw,db=self.compute_gradient(X,Y)
            
            # 更新参数（梯度下降）
            self.w -= self.lr*dw
            self.b -= self.lr*db
            
            # 记录损失（每100轮打印一次）
            loss_history.append(loss)
            if (epoch+1) % 100==0:
                print(f"Epoch {epoch+1}/{self.epochs},{self.loss_type} loss: {loss:.4f}")
        return loss_history
    
    # 最终预测（二分类：输出0/1）
    def predict(self,X):
        Y_raw=self.predict_raw(X)
        if self.loss_type=="hinge":
            # Hinge Loss预测：Y_raw>0→1，否则→0
            return (Y_raw>0).astype(int)
        else:
            # Cross-Entropy Loss预测：概率>0.5→1，否则→0
            Y_prob=1/(1+np.exp(-Y_raw))
            return (Y_prob>0.5).astype(int)

def run_linear_classifier_experiment():
    """运行线性分类器实验：Hinge Loss vs Cross-Entropy Loss"""
    print("="*60)
    print("线性分类器实验：Hinge Loss vs Cross-Entropy Loss")
    print("="*60)
    
    # 加载数据
    X_train,Y_train,X_test,Y_test=load_data()
    input_dim=X_train.shape[1]
    
    # 检查标签类别数
    unique_labels=np.unique(np.concatenate([Y_train,Y_test]))
    print(f"检测到标签类别: {unique_labels}")
    if unique_labels.size != 2:
        raise ValueError(f"当前 Classifier 实现假设二分类标签，检测到 {unique_labels.size} 类: {unique_labels}.\n请先将数据转换为二分类，或扩展模型/指标以支持多分类。")
    if not set(unique_labels.tolist()).issubset({0,1}):
        print("警告：标签不是标准的0/1格式，可能影响模型性能")
    
    print(f"训练集大小: {X_train.shape[0]},特征维度: {input_dim}")
    print(f"测试集大小: {X_test.shape[0]}")
    
    # 1. 训练Hinge Loss线性模型
    print("\n1. 训练Hinge Loss线性模型")
    print("-"*40)
    hinge_model=Classifier(input_dim=input_dim,learning_rate=0.01,epochs=1000,loss_type="hinge")
    hinge_loss_history=hinge_model.train(X_train,Y_train)
    hinge_metrics=test_model(hinge_model,X_test,Y_test,title="Hinge Loss线性模型")
    
    # 2. 训练Cross-Entropy Loss线性模型
    print("\n2. 训练Cross-Entropy Loss线性模型")
    print("-"*40)
    ce_model=Classifier(input_dim=input_dim,learning_rate=0.01,epochs=1000,loss_type="cross-Entropy")
    ce_loss_history=ce_model.train(X_train,Y_train)
    ce_metrics=test_model(ce_model,X_test,Y_test,title="Cross-Entropy Loss线性模型")
    
    # 3. 结果比较
    print("\n3. 结果比较")
    print("="*60)
    
    results={
        'Hinge Loss': {
            'accuracy': hinge_metrics[0],
            'precision': hinge_metrics[1],
            'recall': hinge_metrics[2],
            'f1': hinge_metrics[3]
        },
        'Cross-Entropy Loss': {
            'accuracy': ce_metrics[0],
            'precision': ce_metrics[1],
            'recall': ce_metrics[2],
            'f1': ce_metrics[3]
        }
    }
    
    # 打印比较表格
    print(f"{'损失函数':<20} {'准确率':<8} {'精确率':<8} {'召回率':<8} {'F1值':<8}")
    print("-"*60)
    for loss_type,metrics in results.items():
        print(f"{loss_type:<20} {metrics['accuracy']:<8.4f} {metrics['precision']:<8.4f} "
              f"{metrics['recall']:<8.4f} {metrics['f1']:<8.4f}")
    
    # 4. 绘制损失曲线和性能比较
    print("\n4. 生成分析图表")
    print("-"*40)
    
    fig,axes=plt.subplots(2,2,figsize=(15,10))
    
    # 损失曲线
    axes[0,0].plot(hinge_loss_history,label="Hinge Loss",color='blue')
    axes[0,0].set_xlabel("Epoch")
    axes[0,0].set_ylabel("Loss")
    axes[0,0].set_title("Hinge Loss 训练曲线")
    axes[0,0].legend()
    axes[0,0].grid(True,alpha=0.3)
    
    axes[0,1].plot(ce_loss_history,label="Cross-Entropy Loss",color='orange')
    axes[0,1].set_xlabel("Epoch")
    axes[0,1].set_ylabel("Loss")
    axes[0,1].set_title("Cross-Entropy Loss 训练曲线")
    axes[0,1].legend()
    axes[0,1].grid(True,alpha=0.3)
    
    # 性能比较
    metrics=['accuracy','precision','recall','f1']
    hinge_values=[results['Hinge Loss'][metric] for metric in metrics]
    ce_values=[results['Cross-Entropy Loss'][metric] for metric in metrics]
    
    x=np.arange(len(metrics))
    width=0.35
    
    axes[1,0].bar(x-width/2,hinge_values,width,label='Hinge Loss',color='skyblue')
    axes[1,0].bar(x+width/2,ce_values,width,label='Cross-Entropy Loss',color='lightcoral')
    axes[1,0].set_xlabel('指标')
    axes[1,0].set_ylabel('分数')
    axes[1,0].set_title('性能指标比较')
    axes[1,0].set_xticks(x)
    axes[1,0].set_xticklabels(metrics)
    axes[1,0].legend()
    axes[1,0].set_ylim(0,1)
    
    # 添加数值标签
    for i,(h_val,ce_val) in enumerate(zip(hinge_values,ce_values)):
        axes[1,0].text(i-width/2,h_val+0.01,f'{h_val:.3f}',ha='center',va='bottom')
        axes[1,0].text(i+width/2,ce_val+0.01,f'{ce_val:.3f}',ha='center',va='bottom')
    
    # 损失函数特性分析
    axes[1,1].text(0.1,0.8,"Hinge Loss 特点:",fontsize=12,fontweight='bold')
    axes[1,1].text(0.1,0.7,"• 适用于SVM类型的分类",fontsize=10)
    axes[1,1].text(0.1,0.6,"• 对异常值鲁棒",fontsize=10)
    axes[1,1].text(0.1,0.5,"• 稀疏解，支持向量少",fontsize=10)
    axes[1,1].text(0.1,0.4,"• 训练相对稳定",fontsize=10)
    
    axes[1,1].text(0.1,0.3,"Cross-Entropy 特点:",fontsize=12,fontweight='bold')
    axes[1,1].text(0.1,0.2,"• 概率输出，解释性强",fontsize=10)
    axes[1,1].text(0.1,0.1,"• 梯度平滑，收敛快",fontsize=10)
    axes[1,1].text(0.1,0.0,"• 适合逻辑回归",fontsize=10)
    
    axes[1,1].set_xlim(0,1)
    axes[1,1].set_ylim(0,1)
    axes[1,1].axis('off')
    
    plt.tight_layout()
    plt.savefig("linear_classifier_comparison.png",dpi=300,bbox_inches='tight')
    plt.show()
    
    # 5. 实验结论
    print("\n5. 实验结论")
    print("-"*40)
    
    best_accuracy=max(results['Hinge Loss']['accuracy'],results['Cross-Entropy Loss']['accuracy'])
    best_loss='Hinge Loss' if results['Hinge Loss']['accuracy']>results['Cross-Entropy Loss']['accuracy'] else 'Cross-Entropy Loss'
    
    print(f"最佳损失函数: {best_loss}")
    print(f"最佳准确率: {best_accuracy:.4f}")
    
    # 详细分析
    print(f"\n详细分析:")
    print(f"Hinge Loss-准确率: {results['Hinge Loss']['accuracy']:.4f},F1: {results['Hinge Loss']['f1']:.4f}")
    print(f"Cross-Entropy Loss-准确率: {results['Cross-Entropy Loss']['accuracy']:.4f},F1: {results['Cross-Entropy Loss']['f1']:.4f}")
    
    if results['Hinge Loss']['accuracy']>results['Cross-Entropy Loss']['accuracy']:
        print("Hinge Loss在此数据集上表现更好，可能因为数据线性可分性较好")
    elif results['Cross-Entropy Loss']['accuracy']>results['Hinge Loss']['accuracy']:
        print("Cross-Entropy Loss在此数据集上表现更好，可能因为概率建模更适合此任务")
    else:
        print("两种损失函数表现相当")
    
    return results,hinge_loss_history,ce_loss_history

# 运行实验
if __name__=='__main__':
    results,hinge_history,ce_history=run_linear_classifier_experiment()