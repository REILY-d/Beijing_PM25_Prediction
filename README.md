# 北京 PM2.5 空气质量预测项目

## 1. 项目简介

本项目基于北京美国大使馆 2010—2014 年逐小时空气质量及气象数据，构建深度学习时间序列预测模型，实现对下一小时 PM2.5 浓度的预测。

项目使用 LSTM 和 Transformer 两种模型进行实验，对比不同模型的训练过程和预测性能，并通过调整超参数分析模型表现的变化。

## 2. 使用技术

- Python
- PyTorch
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- LSTM
- Transformer

## 3. 项目内容

1. 数据读取与预处理
2. 缺失值处理
3. 类别特征编码
4. 数据归一化
5. 时间序列滑动窗口构造
6. LSTM 模型训练与预测
7. Transformer 模型训练与预测
8. 超参数调整与模型性能比较
9. MAE、RMSE 等评价指标计算
10. 训练损失曲线及预测结果可视化

## 4. 项目目录

```text
Beijing_PM25_Prediction/
├── main.py
├── 习题8.1数据集(1).csv
├── requirements.txt
├── README.md
├── .gitignore
└── results/
```

## 5. 环境配置

建议使用 Python 3.10 或更高版本。

安装依赖：

```bash
pip install -r requirements.txt
```

## 6. 运行方法

将数据集放在 `main.py` 所在目录，然后执行：

```bash
python main.py
```

程序将完成数据预处理、模型训练、预测结果计算和可视化。

## 7. 实验结果

项目通过 LSTM 和 Transformer 模型进行 PM2.5 浓度预测，并比较不同超参数设置下的模型表现。

具体实验指标及预测图像可查看 `results/` 文件夹。

## 8. 说明

本项目用于时间序列预测及深度学习课程实验学习。