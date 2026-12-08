# ==========================================
# 高光谱跨场景 (Cross-Scene)
# 方案：源域预训练 + 目标域少样本微调 (Few-Shot)
# ==========================================
from operator import truediv
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.optim as optim
import time
import os
import scipy.io as sio
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

if __package__:
    from .PCSGNet import PCSGNet
else:
    from PCSGNet import PCSGNet

# ================= 跨场景共有 7 类 =================
COMMON_CLASSES = ['Asphalt', 'Meadows', 'Trees', 'Bare Soil',
                  'Bitumen', 'Self-Blocking Bricks', 'Shadows']

# 映射规则: 原标签 -> 新标签 (0代表背景或非共有类，切片时会直接丢弃)
PU_TO_COMMON = {1: 1, 2: 2, 3: 0, 4: 3, 5: 0, 6: 4, 7: 5, 8: 6, 9: 7}
PC_TO_COMMON = {1: 0, 2: 3, 3: 1, 4: 6, 5: 5, 6: 0, 7: 7, 8: 2, 9: 4}

BATCH_SIZE_TRAIN = 64
DATA_PATH = 'E:/Python_code/Contrast_Algorithm/data/'


def load_and_align_pavia(data_path, is_source_pu=True):
    """
    加载并对齐 PU 和 PC 数据集
    """
    pu_data_file = os.path.join(data_path, "PaviaU.mat")
    pu_gt_file = os.path.join(data_path, "PaviaU_gt.mat")
    pc_data_file = os.path.join(data_path, "Pavia.mat")
    pc_gt_file = os.path.join(data_path, "Pavia_gt.mat")

    pu_x = sio.loadmat(pu_data_file)["paviaU"]
    pu_y = sio.loadmat(pu_gt_file)["paviaU_gt"]
    pc_x = sio.loadmat(pc_data_file)["pavia"]
    pc_y = sio.loadmat(pc_gt_file)["pavia_gt"]

    # 1. 波段对齐 (截取前 102 波段)
    if pu_x.shape[2] == 103:
        pu_x = pu_x[:, :, :102]

    # 2. 标签重映射
    pu_y_new = np.zeros_like(pu_y)
    for old_label, new_label in PU_TO_COMMON.items():
        pu_y_new[pu_y == old_label] = new_label

    pc_y_new = np.zeros_like(pc_y)
    for old_label, new_label in PC_TO_COMMON.items():
        pc_y_new[pc_y == old_label] = new_label

    # 3. 分配 Source 和 Target
    if is_source_pu:
        source_x, source_y = pu_x, pu_y_new
        target_x, target_y = pc_x, pc_y_new
        print(">>> Domain Setting: Source=PU, Target=PC")
    else:
        source_x, source_y = pc_x, pc_y_new
        target_x, target_y = pu_x, pu_y_new
        print(">>> Domain Setting: Source=PC, Target=PU")

    return source_x, source_y, target_x, target_y


def apply_cross_scene_pca(source_x, target_x, num_components):
    """
    带独立归一化的跨场景 PCA：先分别标准化，再用源域拟合 PCA 应用到双域
    """
    H_s, W_s, C = source_x.shape
    H_t, W_t, _ = target_x.shape

    source_flat = np.reshape(source_x, (-1, C))
    target_flat = np.reshape(target_x, (-1, C))

    scaler_s = StandardScaler()
    scaler_t = StandardScaler()

    source_flat = scaler_s.fit_transform(source_flat)
    target_flat = scaler_t.fit_transform(target_flat)

    pca = PCA(n_components=num_components, whiten=True)
    pca.fit(source_flat)

    source_pca_flat = pca.transform(source_flat)
    target_pca_flat = pca.transform(target_flat)

    source_pca = np.reshape(source_pca_flat, (H_s, W_s, num_components))
    target_pca = np.reshape(target_pca_flat, (H_t, W_t, num_components))

    return source_pca, target_pca


# ==================== 画图与指标函数 ====================
def get_classification_map(y_pred, y):
    height, width = y.shape
    k = 0
    cls_labels = np.zeros((height, width))
    for i in range(height):
        for j in range(width):
            target = int(y[i, j])
            if target == 0:
                continue
            else:
                cls_labels[i][j] = y_pred[k] + 1
                k += 1
    return cls_labels


def list_to_colormap(x_list):
    y = np.zeros((x_list.shape[0], 3))
    for index, item in enumerate(x_list):
        if item == 0:
            y[index] = np.array([0, 0, 0]) / 255.
        elif item == 1:
            y[index] = np.array([147, 67, 46]) / 255.
        elif item == 2:
            y[index] = np.array([0, 0, 255]) / 255.
        elif item == 3:
            y[index] = np.array([255, 100, 0]) / 255.
        elif item == 4:
            y[index] = np.array([0, 255, 123]) / 255.
        elif item == 5:
            y[index] = np.array([164, 75, 155]) / 255.
        elif item == 6:
            y[index] = np.array([101, 174, 255]) / 255.
        elif item == 7:
            y[index] = np.array([118, 254, 172]) / 255.
    return y


def classification_map(map, ground_truth, dpi, save_path):
    fig = plt.figure(frameon=False)
    fig.set_size_inches(ground_truth.shape[1] * 2.0 / dpi, ground_truth.shape[0] * 2.0 / dpi)
    ax = plt.Axes(fig, [0., 0., 1., 1.])
    ax.set_axis_off()
    ax.xaxis.set_visible(False)
    ax.yaxis.set_visible(False)
    fig.add_axes(ax)
    ax.imshow(map)
    fig.savefig(save_path, dpi=dpi, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def generate_and_save_map(net, device, test_loader, target_y, output_dir, file_prefix):
    print('\n... ... Generating Classification Map ... ...')
    y_pred, _ = test(device, net, test_loader)
    cls_labels = get_classification_map(y_pred, target_y)

    x = np.ravel(cls_labels)
    gt = target_y.flatten()

    y_list = list_to_colormap(x)
    y_gt = list_to_colormap(gt)

    y_re = np.reshape(y_list, (target_y.shape[0], target_y.shape[1], 3))
    gt_re = np.reshape(y_gt, (target_y.shape[0], target_y.shape[1], 3))

    pred_path = os.path.join(output_dir, f"{file_prefix}_pred.png")
    gt_path = os.path.join(output_dir, f"Target_GT.png")

    classification_map(y_re, target_y, 300, pred_path)
    if not os.path.exists(gt_path):
        classification_map(gt_re, target_y, 300, gt_path)
    print(f'------ Classification maps saved successfully -------')


def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX


def createImageCubes(X, y, windowSize=5, removeZeroLabels=True):
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)
    patchesData = np.zeros((X.shape[0] * X.shape[1], windowSize, windowSize, X.shape[2]))
    patchesLabels = np.zeros((X.shape[0] * X.shape[1]))
    patchIndex = 0
    for r in range(margin, zeroPaddedX.shape[0] - margin):
        for c in range(margin, zeroPaddedX.shape[1] - margin):
            patch = zeroPaddedX[r - margin:r + margin + 1, c - margin:c + margin + 1]
            patchesData[patchIndex, :, :, :] = patch
            patchesLabels[patchIndex] = y[r - margin, c - margin]
            patchIndex = patchIndex + 1
    if removeZeroLabels:
        patchesData = patchesData[patchesLabels > 0, :, :, :]
        patchesLabels = patchesLabels[patchesLabels > 0]
        patchesLabels -= 1  # 转换成 0~6
    return patchesData, patchesLabels


class DatasetDS(torch.utils.data.Dataset):
    def __init__(self, X, y):
        self.len = X.shape[0]
        self.x_data = torch.FloatTensor(X)
        self.y_data = torch.LongTensor(y)

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.len


def AA_andEachClassAccuracy(confusion_matrix):
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc


def acc_reports(y_test, y_pred_test, target_names):
    classification = classification_report(y_test, y_pred_test, digits=4,
                                           target_names=target_names, zero_division=0)
    oa = accuracy_score(y_test, y_pred_test)
    confusion = confusion_matrix(y_test, y_pred_test)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_test, y_pred_test)
    return classification, oa * 100, confusion, each_acc * 100, aa * 100, kappa * 100


def test(device, net, test_loader):
    net.eval()
    y_pred_test = []
    y_test = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            outputs = net(inputs)
            outputs = np.argmax(outputs.detach().cpu().numpy(), axis=1)
            y_pred_test.extend(outputs)
            y_test.extend(labels.numpy())
    return np.array(y_pred_test), np.array(y_test)


# ==================== 阶段一：源域预训练 ====================
def train_source_domain(train_loader, epochs, num_classes, learning_rate):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = PCSGNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    print(">>> Stage 1: Pre-training on Source Domain...")
    for epoch in range(epochs):
        net.train()
        epoch_loss = 0.0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            outputs = net(data)
            loss = criterion(outputs, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            print(f'[Source Epoch {epoch + 1}/{epochs}] Loss: {epoch_loss / len(train_loader):.6f}')

    return net, device


# ==================== 阶段二：目标域少样本微调 ====================
def fine_tune_target_domain(net, target_pca, target_y, patch_size, device, lr=1e-5, few_shot_ratio=0.01, epochs=25):
    print('\n>>> Stage 2: Preparing Target Few-Shot Data for Fine-Tuning ...')

    # 1. 提取目标域所有样本
    X_target_all, y_target_all = createImageCubes(target_pca, target_y, windowSize=patch_size)

    # 2. 划出极少量样本微调 (比如 1%)，剩下 99% 用于盲测评估
    X_ft, X_test, y_ft, y_test = train_test_split(
        X_target_all, y_target_all,
        train_size=few_shot_ratio,
        random_state=42,
        stratify=y_target_all
    )

    print(f'  - Target Fine-tune (Few-Shot) samples: {X_ft.shape[0]}')
    print(f'  - Target Test (Evaluation) samples: {X_test.shape[0]}')

    pca_components = target_pca.shape[2]
    X_ft = X_ft.reshape(-1, patch_size, patch_size, pca_components, 1).transpose(0, 4, 3, 1, 2)
    X_test = X_test.reshape(-1, patch_size, patch_size, pca_components, 1).transpose(0, 4, 3, 1, 2)

    ft_loader = torch.utils.data.DataLoader(DatasetDS(X_ft, y_ft), batch_size=16, shuffle=True)
    test_loader = torch.utils.data.DataLoader(DatasetDS(X_test, y_test), batch_size=64, shuffle=False)

    criterion = nn.CrossEntropyLoss()
    # 采用极小的学习率进行微调，避免灾难性遗忘
    optimizer = optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)

    print('... ... Start Few-Shot Fine-Tuning on Target Domain ... ...')
    for _ in range(epochs):
        net.train()
        for data, target in ft_loader:
            data, target = data.to(device), target.to(device)
            outputs = net(data)
            loss = criterion(outputs, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    return net, test_loader, target_y


# ==================== 主流程控制 ====================
def main_cross_scene_fewshot(is_source_pu, j, patch_size, learning_rate, few_shot_ratio):
    num_classes = len(COMMON_CLASSES)

    # 1. 加载和对齐数据
    source_x, source_y, target_x, target_y = load_and_align_pavia(DATA_PATH, is_source_pu)

    # 2. 独立标准化 + 仅源域拟合 PCA (降维到 30 通道)
    source_pca, target_pca = apply_cross_scene_pca(source_x, target_x, num_components=30)

    # 3. 构造源域全量训练集
    X_source_all, y_source_all = createImageCubes(source_pca, source_y, windowSize=patch_size)
    X_source_all = X_source_all.reshape(-1, patch_size, patch_size, 30, 1).transpose(0, 4, 3, 1, 2)
    train_loader = torch.utils.data.DataLoader(DatasetDS(X_source_all, y_source_all), batch_size=BATCH_SIZE_TRAIN,
                                               shuffle=True)

    # 4. 阶段一：源域预训练
    net, device = train_source_domain(train_loader, epochs=50, num_classes=num_classes, learning_rate=learning_rate)

    # 5. 阶段二：目标域少样本微调与测试
    fine_tune_epochs = 30
    net, test_loader, target_y = fine_tune_target_domain(
        net, target_pca, target_y, patch_size, device, lr=1e-5, few_shot_ratio=few_shot_ratio, epochs=fine_tune_epochs
    )

    # 6. 计算最终综合指标
    y_pred, y_test = test(device, net, test_loader)
    classification, oa, confusion, each_acc, aa, kappa = acc_reports(y_test, y_pred, COMMON_CLASSES)

    print(f"\n===== Final Few-Shot Cross-Scene Results (Run {j}) =====")
    print(f"Overall Accuracy (OA): {oa:.2f}%")
    print(f"Average Accuracy (AA): {aa:.2f}%")
    print(f"Cohen Kappa: {kappa:.2f}%")

    # 7. 保存结果与分类图
    task_name = "PU_to_PC" if is_source_pu else "PC_to_PU"
    output_dir = f"CrossScene_FewShot_Results/{type(net).__name__}/{task_name}/{patch_size}"
    os.makedirs(output_dir, exist_ok=True)

    ratio_str = f"{int(few_shot_ratio * 100)}%"
    file_prefix = f"FewShot_{task_name}_{ratio_str}_run{j}"
    file_name = f"{output_dir}/{file_prefix}.txt"
    weights_path = f"{output_dir}/{file_prefix}_final.pth"
    torch.save(net.state_dict(), weights_path)

    with open(file_name, 'w') as x_file:
        x_file.write(f'Fine-tune epoch: {fine_tune_epochs}\n')
        x_file.write(f'Task: {task_name}, Few-Shot Ratio: {ratio_str}\n')
        x_file.write(f'Kappa accuracy: {kappa:.2f}%\n')
        x_file.write(f'Overall accuracy: {oa:.2f}%\n')
        x_file.write(f'Average accuracy: {aa:.2f}%\n')
        x_file.write(f'Each accuracy: {each_acc}\n\n')
        x_file.write(classification)
        x_file.write('\n')
        x_file.write(np.array2string(confusion, separator=' '))

        # ==================== 【关键修改处】 ====================
        # 为了画整张图，必须构建【目标域全量数据】的 DataLoader
        X_target_all, y_target_all = createImageCubes(target_pca, target_y, windowSize=patch_size)
        X_target_all = X_target_all.reshape(-1, patch_size, patch_size, 30, 1).transpose(0, 4, 3, 1, 2)
        full_target_loader = torch.utils.data.DataLoader(DatasetDS(X_target_all, y_target_all), batch_size=64,
                                                         shuffle=False)

        # 传入全量 loader 生成完美的整张分类图
        generate_and_save_map(net, device, full_target_loader, target_y, output_dir, file_prefix)
        # ========================================================


if __name__ == '__main__':
    PATCH_SIZE = 9
    LEARNING_RATE = 0.0004
    RUN_TIMES = 10
    FEW_SHOT_RATIO = 0.01  # 0.01 代表只取目标域 1% 的标注数据用于微调，剩下的 99% 用于盲测

    print("==================================================")
    print(f"  Starting Few-Shot Cross-Scene Evaluation")
    print(f"  Target Fine-tune Ratio: {FEW_SHOT_RATIO * 100}%")
    print("==================================================")

    for j in range(1, RUN_TIMES + 1):
        main_cross_scene_fewshot(is_source_pu=True, j=j, patch_size=PATCH_SIZE,
                                 learning_rate=LEARNING_RATE, few_shot_ratio=FEW_SHOT_RATIO)