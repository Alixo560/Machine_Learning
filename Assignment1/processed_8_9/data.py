import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC 
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
import matplotlib.pyplot as plt

# 加载数据
def load_data():
    train_data=torch.load('processed_8_9/training.pt')
    test_data=torch.load('processed_8_9/training.pt')

    X_train,y_train=train_data[0],train_data[1]  # 图像和标签
    X_test,y_test=test_data[0],test_data[1]

    print(f"训练集:{X_train.shape},{y_train.shape}")  # (11800,28,28),(11800,)
    print(f"测试集:{X_test.shape},{y_test.shape}")    # (1983,28,28),(1983,)

    # 转换为numpy数组，用于sklearn
    X_train=X_train.numpy()
    y_train=y_train.numpy()
    X_test=X_test.numpy()
    y_test=y_test.numpy()


    # {8,9}映射为{0,1}，便于二分类
    # 8 -> 0,9 -> 1
    new_label=np.unique(np.concatenate([y_train,y_test]))   #改变标签
    if set(new_label.tolist())=={8,9}:
        y_train=(y_train==9).astype(np.int64)
        y_test=(y_test==9).astype(np.int64)
        print(f"标签已从{{8,9}}映射为{{0,1}}：8->0,9->1")
    else:
        print(f"检测到标签类别:{new_label}")

    # 图像数据展平
    if X_train.ndim>2:
        X_train=X_train.reshape(X_train.shape[0],-1)
        X_test=X_test.reshape(X_test.shape[0],-1)

    # 确保为浮点数以供 StandardScaler 使用
    X_train=X_train.astype(np.float32)
    X_test=X_test.astype(np.float32)

    # 数据归一化
    scaler=StandardScaler()
    X_train=scaler.fit_transform(X_train)
    X_test=scaler.transform(X_test)
    
    return X_train,y_train,X_test,y_test

# 超参数优选
def find_best_svm_params(X_train,y_train):
    # 使用网格搜索找到最佳SVM参数
    from sklearn.model_selection import GridSearchCV
    from sklearn.svm import SVC
    
    # 分别优化线性核和RBF核的参数
    param_grids={
        'linear':{'C':[0.1,1,10,100]},
        'rbf':{'C':[0.1,1,10,100],'gamma':['scale','auto',0.001,0.01,0.1,1]}
    }
    
    best_models={}
    
    for kernel,param_grid in param_grids.items():
        print(f"\n正在优化 {kernel} 核参数...")
        svm=SVC(kernel=kernel,random_state=42)
        # 修复Windows兼容性问题：设置n_jobs=1避免并行处理错误
        grid_search=GridSearchCV(svm,param_grid,cv=3,scoring='accuracy',n_jobs=1)
        grid_search.fit(X_train,y_train)
        
        print(f"{kernel} 核最佳参数:{grid_search.best_params_}")
        print(f"{kernel} 核最佳交叉验证分数:{grid_search.best_score_:.4f}")
        
        best_models[kernel]=grid_search.best_estimator_
    
    return best_models