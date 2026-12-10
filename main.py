
# ============================================================
# 基于LSTM和Transformer的北京PM2.5浓度预测
#
# 数据集：北京美国大使馆2010-2014年逐小时天气数据
# 预测目标：下一小时PM2.5浓度
# 深度学习框架：PyTorch
#
# 实验内容：
# 1. 数据预处理
# 2. LSTM模型构建与训练
# 3. Transformer模型构建与训练
# 4. 预测结果及误差评价
# 5. 超参数调整与对比
# ============================================================


# ============================================================
# 第一部分：导入所需库
# ============================================================

import os
import copy
import random
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")


# ============================================================
# 第二部分：实验参数设置
# ============================================================

# 固定随机种子，保证实验结果具有可重复性
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# 使用CPU运行
DEVICE = torch.device("cpu")

# 数据集路径
# 获取当前main.py所在文件夹
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# CSV数据集完整路径
DATA_PATH = os.path.join(
    BASE_DIR,
    "数据集.csv"
)

# 检查文件是否存在
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"找不到数据集文件：{DATA_PATH}\n"
        "请检查CSV文件是否放在main.py所在文件夹中。"
    )

print("数据集路径：", DATA_PATH)

# 基准实验参数
EPOCHS = 15
BATCH_SIZE = 256
LEARNING_RATE = 0.001

# 使用过去24小时的数据预测下一小时
LOOKBACK = 24

# 创建结果保存文件夹
os.makedirs("results", exist_ok=True)

# 设置中文绘图字体
plt.rcParams["font.sans-serif"] = [
    "SimHei",
    "Microsoft YaHei",
    "Arial Unicode MS"
]

plt.rcParams["axes.unicode_minus"] = False

print("=" * 60)
print("北京PM2.5时间序列预测实验")
print("=" * 60)

print("运行设备：", DEVICE)
print("历史窗口长度：", LOOKBACK)
print("训练轮数：", EPOCHS)
print("批次大小：", BATCH_SIZE)


# ============================================================
# 第三部分：数据加载与预处理
# ============================================================

def load_data():

    print("\n" + "=" * 60)
    print("第一步：数据加载与预处理")
    print("=" * 60)

    # 读取CSV文件
    df = pd.read_csv(DATA_PATH, encoding="utf-8")

    print("原始数据形状：", df.shape)

    print("\n原始数据前5行：")
    print(df.head())

    # --------------------------------------------------------
    # 1. 缺失值统计
    # --------------------------------------------------------

    print("\n各特征缺失值数量：")
    print(df.isnull().sum())

    # --------------------------------------------------------
    # 2. 按照时间顺序排列
    # --------------------------------------------------------

    df = df.sort_values(
        ["year", "month", "day", "hour"]
    ).reset_index(drop=True)

    # 构造完整时间索引
    df["datetime"] = pd.to_datetime(
        df[["year", "month", "day", "hour"]]
    )

    # 检查时间间隔
    time_diff = df["datetime"].diff().dropna()

    print(
        "\n非连续小时记录数量：",
        (time_diff != pd.Timedelta(hours=1)).sum()
    )

    # --------------------------------------------------------
    # 3. 保存PM2.5原始有效值位置
    # --------------------------------------------------------

    # True表示原始PM2.5有真实观测值
    # False表示原始PM2.5缺失
    target_mask = df["pm2.5"].notna().values

    print(
        "\nPM2.5原始缺失数量：",
        (~target_mask).sum()
    )

    # --------------------------------------------------------
    # 4. PM2.5缺失值处理
    # --------------------------------------------------------

    # 前向填充：使用最近一个有效历史值填充
    df["pm2.5"] = df["pm2.5"].ffill()

    # 计算训练集分界点
    train_end = int(len(df) * 0.70)

    # 使用训练集有效PM2.5数据计算均值
    train_mean = df.loc[
        :train_end - 1, "pm2.5"
    ].mean()

    # 处理序列开头无法前向填充的缺失值
    df["pm2.5"] = df["pm2.5"].fillna(train_mean)

    # --------------------------------------------------------
    # 5. 删除无关特征
    # --------------------------------------------------------

    # No只是数据编号，不具有实际预测意义
    df = df.drop(columns=["No"])

    # --------------------------------------------------------
    # 6. 时间特征处理
    # --------------------------------------------------------

    # 小时周期编码
    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # 月份周期编码
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    # 删除原始时间字段
    df = df.drop(
        columns=[
            "datetime",
            "year",
            "month",
            "day",
            "hour"
        ]
    )

    # --------------------------------------------------------
    # 7. 风向类别编码
    # --------------------------------------------------------

    # 将风向类别转换为One-Hot编码
    df = pd.get_dummies(
        df,
        columns=["cbwd"],
        dtype=int
    )

    # --------------------------------------------------------
    # 8. 构造输入特征和预测目标
    # --------------------------------------------------------

    # 注意：这里保留pm2.5作为输入特征！
    # 模型使用过去24小时的PM2.5和天气数据
    # 预测第25小时的PM2.5

    X = df.values.astype(np.float32)

    # 预测目标为PM2.5
    y = df["pm2.5"].values.astype(np.float32)

    print("\n预处理完成！")

    print("输入特征数量：", X.shape[1])
    print("数据总行数：", len(X))
    print("真实PM2.5观测数量：", target_mask.sum())

    print("\n最终输入特征：")
    print(df.columns.tolist())

    return X, y, target_mask


# ============================================================
# 第四部分：数据标准化与滑动窗口
# ============================================================

def prepare_data(X, y, target_mask, lookback):

    print("\n" + "=" * 60)
    print("第二步：数据标准化与滑动窗口构造")
    print("=" * 60)

    n = len(X)

    # 按时间顺序划分数据集
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    # --------------------------------------------------------
    # 1. 特征标准化
    # --------------------------------------------------------

    x_scaler = StandardScaler()

    # 只使用训练集拟合标准化器
    x_scaler.fit(X[:train_end])

    # 对全部数据进行转换
    X_scaled = x_scaler.transform(X).astype(
        np.float32
    )

    # --------------------------------------------------------
    # 2. 预测目标标准化
    # --------------------------------------------------------

    y_scaler = StandardScaler()

    # 只使用训练集中的真实PM2.5观测值拟合
    y_scaler.fit(
        y[:train_end][target_mask[:train_end]].reshape(
            -1, 1
        )
    )

    # 转换预测目标
    y_scaled = y_scaler.transform(
        y.reshape(-1, 1)
    ).flatten().astype(np.float32)

    # --------------------------------------------------------
    # 3. 滑动窗口构造
    # --------------------------------------------------------

    sequences = []
    labels = []
    target_indices = []

    for i in range(lookback, n):

        # 如果当前时刻PM2.5缺失，则不作为真实标签
        if not target_mask[i]:
            continue

        # 取前lookback小时的数据作为输入
        sequences.append(
            X_scaled[i - lookback:i]
        )

        # 当前时刻PM2.5作为预测目标
        labels.append(y_scaled[i])

        target_indices.append(i)

    sequences = np.array(
        sequences,
        dtype=np.float32
    )

    labels = np.array(
        labels,
        dtype=np.float32
    )

    target_indices = np.array(
        target_indices
    )

    # --------------------------------------------------------
    # 4. 按照时间顺序划分训练集、验证集和测试集
    # --------------------------------------------------------

    train_mask = target_indices < train_end

    val_mask = (
        (target_indices >= train_end) &
        (target_indices < val_end)
    )

    test_mask = target_indices >= val_end

    # 转换为PyTorch数据集
    def make_dataset(mask):

        return TensorDataset(
            torch.tensor(
                sequences[mask],
                dtype=torch.float32
            ),
            torch.tensor(
                labels[mask].reshape(-1, 1),
                dtype=torch.float32
            )
        )

    train_dataset = make_dataset(train_mask)
    val_dataset = make_dataset(val_mask)
    test_dataset = make_dataset(test_mask)

    # --------------------------------------------------------
    # 5. 创建DataLoader
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_indices = target_indices[test_mask]

    print("滑动窗口长度：", lookback)

    print("训练集样本数量：", len(train_dataset))
    print("验证集样本数量：", len(val_dataset))
    print("测试集样本数量：", len(test_dataset))

    print("输入数据形状：", sequences.shape)

    return (
        train_loader,
        val_loader,
        test_loader,
        y_scaler,
        test_indices
    )


# ============================================================
# 第五部分：构建LSTM模型
# ============================================================

class LSTMModel(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ):

        super(LSTMModel, self).__init__()

        # LSTM层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        # 全连接输出层
        self.fc = nn.Linear(
            hidden_size,
            1
        )

    def forward(self, x):

        # 提取时间序列特征
        output, (hidden, cell) = self.lstm(x)

        # 取最后一个时间步的输出
        last_output = output[:, -1, :]

        # 输出下一小时PM2.5预测值
        prediction = self.fc(last_output)

        return prediction


# ============================================================
# 第六部分：构建Transformer模型
# ============================================================

class PositionalEncoding(nn.Module):

    def __init__(self, d_model, max_len=512):

        super(PositionalEncoding, self).__init__()

        # 创建位置编码矩阵
        position = torch.arange(
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2) *
            (-np.log(10000.0) / d_model)
        )

        pe = torch.zeros(
            max_len,
            d_model
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term[:pe[:, 1::2].shape[1]]
        )

        # 增加batch维度
        pe = pe.unsqueeze(0)

        # 注册为模型缓冲区
        self.register_buffer("pe", pe)

    def forward(self, x):

        # 将位置编码添加到输入特征
        return x + self.pe[:, :x.size(1), :]


class TransformerModel(nn.Module):

    def __init__(
        self,
        input_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.2
    ):

        super(TransformerModel, self).__init__()

        # 将输入特征映射到d_model维度
        self.embedding = nn.Linear(
            input_size,
            d_model
        )

        # 位置编码
        self.positional_encoding = PositionalEncoding(
            d_model
        )

        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        # 堆叠Transformer编码器
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 全连接输出层
        self.fc = nn.Linear(
            d_model,
            1
        )

    def forward(self, x):

        # 特征维度映射
        x = self.embedding(x)

        # 添加时间位置信息
        x = self.positional_encoding(x)

        # 提取时间序列特征
        x = self.transformer(x)

        # 取最后一个时间步
        x = x[:, -1, :]

        # 输出预测结果
        return self.fc(x)


# ============================================================
# 第七部分：模型训练函数
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    learning_rate=0.001,
    epochs=15,
    model_name="Model"
):

    model = model.to(DEVICE)

    # 均方误差损失函数
    criterion = nn.MSELoss()

    # Adam优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    train_losses = []
    val_losses = []

    best_val_loss = float("inf")

    best_weights = None

    # 早停参数
    patience = 5
    wait = 0

    print("\n开始训练：", model_name)

    start_time = time.time()

    for epoch in range(epochs):

        # ----------------------------------------------------
        # 训练阶段
        # ----------------------------------------------------

        model.train()

        total_train_loss = 0

        for batch_x, batch_y in train_loader:

            batch_x = batch_x.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            # 清空梯度
            optimizer.zero_grad()

            # 前向传播
            prediction = model(batch_x)

            # 计算损失
            loss = criterion(
                prediction,
                batch_y
            )

            # 反向传播
            loss.backward()

            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            # 更新参数
            optimizer.step()

            total_train_loss += (
                loss.item() * len(batch_x)
            )

        train_loss = (
            total_train_loss /
            len(train_loader.dataset)
        )

        # ----------------------------------------------------
        # 验证阶段
        # ----------------------------------------------------

        model.eval()

        total_val_loss = 0

        with torch.no_grad():

            for batch_x, batch_y in val_loader:

                batch_x = batch_x.to(DEVICE)
                batch_y = batch_y.to(DEVICE)

                prediction = model(batch_x)

                loss = criterion(
                    prediction,
                    batch_y
                )

                total_val_loss += (
                    loss.item() * len(batch_x)
                )

        val_loss = (
            total_val_loss /
            len(val_loader.dataset)
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(
            f"{model_name} | "
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.5f} "
            f"Val Loss: {val_loss:.5f}"
        )

        # ----------------------------------------------------
        # 保存验证集效果最好的模型
        # ----------------------------------------------------

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            best_weights = copy.deepcopy(
                model.state_dict()
            )

            wait = 0

        else:

            wait += 1

        # 早停机制
        if wait >= patience:

            print("验证集损失连续多轮未改善，提前停止训练。")
            break

    # 恢复验证集效果最好的模型参数
    if best_weights is not None:

        model.load_state_dict(best_weights)

    elapsed = time.time() - start_time

    print(
        model_name,
        "训练耗时：",
        round(elapsed, 2),
        "秒"
    )

    return model, train_losses, val_losses


# ============================================================
# 第八部分：模型预测与评价
# ============================================================

def evaluate_model(
    model,
    test_loader,
    y_scaler,
    model_name
):

    model.eval()

    predictions = []
    actuals = []

    start_time = time.time()

    with torch.no_grad():

        for batch_x, batch_y in test_loader:

            batch_x = batch_x.to(DEVICE)

            pred = model(batch_x)

            predictions.extend(
                pred.cpu().numpy().flatten()
            )

            actuals.extend(
                batch_y.numpy().flatten()
            )

    prediction_time = time.time() - start_time

    # 还原标准化前的真实PM2.5浓度
    predictions = y_scaler.inverse_transform(
        np.array(predictions).reshape(-1, 1)
    ).flatten()

    actuals = y_scaler.inverse_transform(
        np.array(actuals).reshape(-1, 1)
    ).flatten()

    # 计算MAE
    mae = mean_absolute_error(
        actuals,
        predictions
    )

    # 计算RMSE
    rmse = np.sqrt(
        mean_squared_error(
            actuals,
            predictions
        )
    )

    print("\n" + "=" * 50)
    print(model_name, "测试集评价结果")
    print("=" * 50)

    print("MAE：", round(mae, 4))
    print("RMSE：", round(rmse, 4))

    print(
        "预测耗时：",
        round(prediction_time, 4),
        "秒"
    )

    result = {
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "Prediction_Time(s)": prediction_time
    }

    return result, predictions, actuals


# ============================================================
# 第九部分：绘制训练损失曲线
# ============================================================

def plot_loss(results):

    plt.figure(figsize=(11, 6))

    for name, losses in results.items():

        train_loss, val_loss = losses

        # 训练损失
        plt.plot(
            range(1, len(train_loss) + 1),
            train_loss,
            label=name + " Train"
        )

        # 验证损失
        plt.plot(
            range(1, len(val_loss) + 1),
            val_loss,
            linestyle="--",
            label=name + " Validation"
        )

    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")

    plt.title(
        "LSTM与Transformer训练损失曲线"
    )

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "results/loss_comparison.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 第十部分：绘制预测结果对比图
# ============================================================

def plot_prediction(
    actual,
    predictions
):

    plt.figure(figsize=(14, 6))

    # 显示测试集前300个有效样本
    count = min(300, len(actual))

    # 真实值
    plt.plot(
        actual[:count],
        label="真实PM2.5",
        linewidth=1.5
    )

    # 各模型预测值
    for name, pred in predictions.items():

        plt.plot(
            pred[:count],
            label=name + "预测值",
            alpha=0.85
        )

    plt.xlabel("测试样本（每个样本间隔1小时）")

    plt.ylabel("PM2.5浓度")

    plt.title(
        "LSTM与Transformer PM2.5预测结果对比"
    )

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "results/prediction_comparison.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 第十一部分：绘制MAE对比图
# ============================================================

def plot_mae(all_results):

    plt.figure(figsize=(11, 5))

    plt.bar(
        all_results["Model"],
        all_results["MAE"]
    )

    plt.ylabel("MAE")

    plt.xlabel("模型")

    plt.title(
        "不同模型MAE对比"
    )

    plt.xticks(rotation=20)

    plt.grid(
        axis="y",
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        "results/MAE_comparison.png",
        dpi=300
    )

    plt.show()


# ============================================================
# 第十二部分：主程序
# ============================================================

if __name__ == "__main__":

    # --------------------------------------------------------
    # 1. 加载数据
    # --------------------------------------------------------

    X, y, target_mask = load_data()

    input_size = X.shape[1]

    # --------------------------------------------------------
    # 2. 数据预处理
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
        test_loader,
        y_scaler,
        test_indices
    ) = prepare_data(
        X,
        y,
        target_mask,
        LOOKBACK
    )

    # 保存实验结果
    results = []

    # 保存训练损失
    loss_results = {}

    # 保存预测结果
    prediction_results = {}

    # ========================================================
    # 实验一：LSTM基准模型
    # ========================================================

    print("\n" + "=" * 60)
    print("实验一：LSTM基准模型")
    print("=" * 60)

    lstm = LSTMModel(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    )

    lstm, lstm_train, lstm_val = train_model(
        lstm,
        train_loader,
        val_loader,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        model_name="LSTM"
    )

    lstm_result, lstm_pred, actual = evaluate_model(
        lstm,
        test_loader,
        y_scaler,
        "LSTM"
    )

    results.append(lstm_result)

    loss_results["LSTM"] = (
        lstm_train,
        lstm_val
    )

    prediction_results["LSTM"] = lstm_pred

    # 保存LSTM模型
    torch.save(
        lstm.state_dict(),
        "results/lstm_model.pth"
    )

    # ========================================================
    # 实验二：Transformer基准模型
    # ========================================================

    print("\n" + "=" * 60)
    print("实验二：Transformer基准模型")
    print("=" * 60)

    transformer = TransformerModel(
        input_size=input_size,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.2
    )

    transformer, trans_train, trans_val = train_model(
        transformer,
        train_loader,
        val_loader,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        model_name="Transformer"
    )

    trans_result, trans_pred, actual = evaluate_model(
        transformer,
        test_loader,
        y_scaler,
        "Transformer"
    )

    results.append(trans_result)

    loss_results["Transformer"] = (
        trans_train,
        trans_val
    )

    prediction_results["Transformer"] = trans_pred

    # 保存Transformer模型
    torch.save(
        transformer.state_dict(),
        "results/transformer_model.pth"
    )

    # ========================================================
    # 实验三：绘制基准模型结果
    # ========================================================

    print("\n绘制基准模型训练损失曲线……")

    plot_loss(loss_results)

    print("\n绘制基准模型预测结果……")

    plot_prediction(
        actual,
        prediction_results
    )

    # ========================================================
    # 第十三部分：超参数调整实验
    # ========================================================

    print("\n" + "=" * 60)
    print("第三步：超参数调整实验")
    print("=" * 60)

    tuning_results = []

    # --------------------------------------------------------
    # 实验A：调整LSTM历史窗口长度
    # --------------------------------------------------------

    print("\n实验A：调整LSTM历史窗口长度")

    print("基准窗口：24小时")
    print("调整窗口：48小时")

    window = 48

    (
        train_loader2,
        val_loader2,
        test_loader2,
        scaler2,
        indices2
    ) = prepare_data(
        X,
        y,
        target_mask,
        window
    )

    lstm_tuned = LSTMModel(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    )

    lstm_tuned, _, _ = train_model(
        lstm_tuned,
        train_loader2,
        val_loader2,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        model_name="LSTM_Window_48"
    )

    result, _, _ = evaluate_model(
        lstm_tuned,
        test_loader2,
        scaler2,
        "LSTM_Window_48"
    )

    tuning_results.append(result)

    # --------------------------------------------------------
    # 实验B：调整Transformer隐藏维度
    # --------------------------------------------------------

    print("\n实验B：调整Transformer隐藏维度")

    print("基准维度：64")
    print("调整维度：128")

    transformer_tuned = TransformerModel(
        input_size=input_size,
        d_model=128,
        nhead=4,
        num_layers=2,
        dropout=0.2
    )

    transformer_tuned, _, _ = train_model(
        transformer_tuned,
        train_loader,
        val_loader,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        model_name="Transformer_d_model_128"
    )

    result, _, _ = evaluate_model(
        transformer_tuned,
        test_loader,
        y_scaler,
        "Transformer_d_model_128"
    )

    tuning_results.append(result)

    # ========================================================
    # 第十四部分：保存全部实验结果
    # ========================================================

    print("\n" + "=" * 60)
    print("第四步：实验结果汇总")
    print("=" * 60)

    all_results = pd.DataFrame(
        results + tuning_results
    )

    print(
        all_results.to_string(index=False)
    )

    # 保存CSV文件
    all_results.to_csv(
        "results/experiment_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 绘制MAE对比图
    plot_mae(all_results)

    # 保存实验结果Excel文件
    all_results.to_excel(
        "results/experiment_results.xlsx",
        index=False
    )

    print("\n" + "=" * 60)
    print("所有实验完成！")
    print("实验结果已保存到results文件夹。")
    print("=" * 60)
