# ==========================================
# 高光谱跨场景 (Cross-Scene)
# 场景：Houston 2013 -> Houston 2018
# ==========================================
from operator import truediv
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from sklearn.decomposition import PCA
import torch
import torch.nn as nn
import torch.optim as optim
import os
import scipy.io as sio
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

if __package__:
    from .PCSGNet import PCSGNet
else:
    from PCSGNet import PCSGNet

# ================= 论文设定的 7 个共有类 =================
COMMON_CLASSES = [
    'Healthy grass', 'Stressed grass', 'Trees', 'Water',
    'Residential buildings', 'Non-residential buildings', 'Road'
]

BATCH_SIZE_TRAIN = 64
DATA_PATH = 'E:/Python_code/Contrast_Algorithm/data/'


def sample_by_class(X, y, num_per_class, random_state=None):
    if random_state is not None:
        np.random.seed(random_state)

    train_indices = []
    test_indices = []

    classes = np.unique(y)
    for c in classes:
        c_indices = np.where(y == c)[0]
        np.random.shuffle(c_indices)

        if isinstance(num_per_class, float) and 0 < num_per_class <= 1.0:
            n_train = int(len(c_indices) * num_per_class)
        else:
            n_train = int(num_per_class)

        n_train = min(n_train, len(c_indices))
        if n_train <= 0:
            n_train = 1

        train_indices.extend(c_indices[:n_train])
        test_indices.extend(c_indices[n_train:])

    np.random.shuffle(train_indices)
    np.random.shuffle(test_indices)

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


def load_and_align_houston(data_path, is_source_h13=True):
    """加载并对齐 Houston 2013 和 Houston 2018 数据集"""
    h13_data_file = os.path.join(data_path, "Houston.mat")
    h13_gt_file = os.path.join(data_path, "Houston_gt.mat")
    h18_data_file = os.path.join(data_path, "houston_hsi.mat")
    h18_gt_file = os.path.join(data_path, "houston_hsi_gt.mat")

    # 注意：需根据实际保存的字典键名调整这里的 "houston" 字符串
    h13_x = sio.loadmat(h13_data_file).get("Houston", sio.loadmat(h13_data_file).get("Houston"))
    h13_y = sio.loadmat(h13_gt_file).get("Houston_gt", sio.loadmat(h13_gt_file).get("Houston_gt"))
    h18_x = sio.loadmat(h18_data_file).get("houston_hsi", sio.loadmat(h18_data_file).get("houston_hsi"))
    h18_y = sio.loadmat(h18_gt_file).get("houston_gt", sio.loadmat(h18_gt_file).get("houston_gt"))

    # ================= 核心修改 1：空间裁剪 =================
    # 论文选取了 209 x 955 的重叠区域
    # 注意：如果你的数据集没有预先对齐，请根据实际情况修改这里的切片起始索引
    crop_h, crop_w = 209, 955
    h13_x = h13_x[:crop_h, :crop_w, :]
    h13_y = h13_y[:crop_h, :crop_w]
    h18_x = h18_x[:crop_h, :crop_w, :]
    h18_y = h18_y[:crop_h, :crop_w]

    # ================= 核心修改 2：波段对齐 =================
    # 论文中提到 H18 为 48 波段，H13 为 144 波段，选取对应的 48 波段
    min_bands = min(h13_x.shape[2], h18_x.shape[2])
    h13_x = h13_x[:, :, :min_bands]
    h18_x = h18_x[:, :, :min_bands]

    # ================= 核心修改 3：标签映射 =================
    # 仅保留前 7 个共有的地物类别，大于 7 的全部舍弃（置为 0）
    h13_y_new = np.zeros_like(h13_y)
    for i in range(1, 8):
        h13_y_new[h13_y == i] = i

    h18_y_new = np.zeros_like(h18_y)
    for i in range(1, 8):
        h18_y_new[h18_y == i] = i

    if is_source_h13:
        source_x, source_y = h13_x, h13_y_new
        target_x, target_y = h18_x, h18_y_new
        print(f">>> Domain Setting: Source=H13, Target=H18 (Cropped to {crop_h}x{crop_w}, {min_bands} bands)")
    else:
        source_x, source_y = h18_x, h18_y_new
        target_x, target_y = h13_x, h13_y_new
        print(f">>> Domain Setting: Source=H18, Target=H13 (Cropped to {crop_h}x{crop_w}, {min_bands} bands)")

    return source_x, source_y, target_x, target_y


def apply_cross_scene_pca(source_x, target_x, num_components):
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


# 颜色映射调整为 7 类
def list_to_colormap(x_list):
    y = np.zeros((x_list.shape[0], 3))
    for index, item in enumerate(x_list):
        if item == 0:
            y[index] = np.array([0, 0, 0]) / 255.
        elif item == 1:
            y[index] = np.array([0, 255, 0]) / 255.  # 亮绿
        elif item == 2:
            y[index] = np.array([255, 255, 0]) / 255.  # 黄色
        elif item == 3:
            y[index] = np.array([45, 138, 86]) / 255.  # 墨绿
        elif item == 4:
            y[index] = np.array([0, 0, 255]) / 255.  # 深蓝
        elif item == 5:
            y[index] = np.array([255, 0, 0]) / 255.  # 红色
        elif item == 6:
            y[index] = np.array([100, 100, 100]) / 255.  # 灰色
        elif item == 7:
            y[index] = np.array([255, 165, 0]) / 255.  # 橙色
    return y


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
        patchesLabels -= 1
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


# ==================== 训练与微调 ====================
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


def fine_tune_target_domain(net, target_pca, target_y, patch_size, device, target_samples_per_class=5, lr=1e-5,
                            epochs=25):
    print('\n>>> Stage 2: Preparing Target Few-Shot Data for Fine-Tuning ...')

    X_target_all, y_target_all = createImageCubes(target_pca, target_y, windowSize=patch_size)
    X_ft, X_test, y_ft, y_test = sample_by_class(X_target_all, y_target_all, target_samples_per_class)

    print(f'  - Target Fine-tune samples: {X_ft.shape[0]} (每类 {target_samples_per_class} 个)')
    print(f'  - Target Test samples: {X_test.shape[0]}')

    pca_components = target_pca.shape[2]
    X_ft = X_ft.reshape(-1, patch_size, patch_size, pca_components, 1).transpose(0, 4, 3, 1, 2)
    X_test = X_test.reshape(-1, patch_size, patch_size, pca_components, 1).transpose(0, 4, 3, 1, 2)

    ft_loader = torch.utils.data.DataLoader(DatasetDS(X_ft, y_ft), batch_size=16, shuffle=True)
    test_loader = torch.utils.data.DataLoader(DatasetDS(X_test, y_test), batch_size=64, shuffle=False)

    criterion = nn.CrossEntropyLoss()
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
def main_cross_scene_fewshot(is_source_h13, j, patch_size, learning_rate, source_samples_per_class,
                             target_samples_per_class):
    num_classes = len(COMMON_CLASSES)

    # 1. 加载并直接裁剪 Houston 数据 (彻底解决 OOM)
    source_x, source_y, target_x, target_y = load_and_align_houston(DATA_PATH, is_source_h13)

    # 2. PCA 降维 (保留 30 波段)
    source_pca, target_pca = apply_cross_scene_pca(source_x, target_x, num_components=30)

    # 3. 构造源域训练集
    X_source_all, y_source_all = createImageCubes(source_pca, source_y, windowSize=patch_size)
    X_source_train, _, y_source_train, _ = sample_by_class(X_source_all, y_source_all,
                                                           num_per_class=source_samples_per_class)

    print(f'  - Source Domain total samples for Pre-training: {X_source_train.shape[0]}')

    X_source_train = X_source_train.reshape(-1, patch_size, patch_size, 30, 1).transpose(0, 4, 3, 1, 2)
    train_loader = torch.utils.data.DataLoader(DatasetDS(X_source_train, y_source_train),
                                               batch_size=BATCH_SIZE_TRAIN, shuffle=True)

    # 4. 预训练
    net, device = train_source_domain(train_loader, epochs=50, num_classes=num_classes, learning_rate=learning_rate)

    # 5. 目标域微调
    fine_tune_epochs = 30
    net, test_loader, target_y = fine_tune_target_domain(
        net, target_pca, target_y, patch_size, device,
        target_samples_per_class=target_samples_per_class, lr=1e-5, epochs=fine_tune_epochs
    )

    # 6. 计算指标
    y_pred, y_test = test(device, net, test_loader)
    classification, oa, confusion, each_acc, aa, kappa = acc_reports(y_test, y_pred, COMMON_CLASSES)

    print(f"\n===== Final Few-Shot Results (Cropped, Run {j}) =====")
    print(f"Overall Accuracy (OA): {oa:.2f}%")
    print(f"Average Accuracy (AA): {aa:.2f}%")
    print(f"Cohen Kappa: {kappa:.2f}%")

    # 7. 保存结果
    task_name = "H13_to_H18" if is_source_h13 else "H18_to_H13"
    output_dir = f"CrossScene_FewShot_Results/{type(net).__name__}/{task_name}/{patch_size}"
    os.makedirs(output_dir, exist_ok=True)

    file_prefix = f"FewShot_{task_name}_{target_samples_per_class}perClass_run{j}"
    file_name = f"{output_dir}/{file_prefix}.txt"
    weights_path = f"{output_dir}/{file_prefix}_final.pth"
    torch.save(net.state_dict(), weights_path)

    with open(file_name, 'w') as x_file:
        x_file.write(f'Fine-tune epoch: {fine_tune_epochs}\n')
        x_file.write(f'Task: {task_name}\n')
        x_file.write(f'Source Domain Samples per class: {source_samples_per_class}\n')
        x_file.write(f'Target Domain Few-Shot Samples per class: {target_samples_per_class}\n')
        x_file.write(f'Kappa accuracy: {kappa:.2f}%\n')
        x_file.write(f'Overall accuracy: {oa:.2f}%\n')
        x_file.write(f'Average accuracy: {aa:.2f}%\n')
        x_file.write(f'Each accuracy: {each_acc}\n\n')
        x_file.write(classification)
        x_file.write('\n')
        x_file.write(np.array2string(confusion, separator=' '))

        # 画图数据 (裁剪后的规模非常小，画图速度极快)
        X_target_all, y_target_all = createImageCubes(target_pca, target_y, windowSize=patch_size)
        X_target_all = X_target_all.reshape(-1, patch_size, patch_size, 30, 1).transpose(0, 4, 3, 1, 2)
        full_target_loader = torch.utils.data.DataLoader(DatasetDS(X_target_all, y_target_all), batch_size=64,
                                                         shuffle=False)

        generate_and_save_map(net, device, full_target_loader, target_y, output_dir, file_prefix)


if __name__ == '__main__':
    PATCH_SIZE = 9
    LEARNING_RATE = 0.0004
    RUN_TIMES = 10

    SOURCE_SAMPLES_PER_CLASS = 1.0  # 读取源域 100% 数据
    TARGET_SAMPLES_PER_CLASS = 5

    print("==================================================")
    print(f"  Starting Few-Shot Evaluation (Cropped Houston)")
    print(f"  Source Train Samples per class: {SOURCE_SAMPLES_PER_CLASS}")
    print(f"  Target Fine-tune Samples per class: {TARGET_SAMPLES_PER_CLASS}")
    print("==================================================")

    for j in range(1, RUN_TIMES + 1):
        main_cross_scene_fewshot(is_source_h13=True, j=j,
                                 patch_size=PATCH_SIZE,
                                 learning_rate=LEARNING_RATE,
                                 source_samples_per_class=SOURCE_SAMPLES_PER_CLASS,
                                 target_samples_per_class=TARGET_SAMPLES_PER_CLASS)