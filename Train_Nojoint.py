from operator import truediv
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report, cohen_kappa_score
from sklearn.decomposition import PCA
import torch.nn as nn
import torch.optim as optim
import time
import os
import math
import numpy as np
import scipy.io as sio
import torch
from thop import profile

if __package__:
    from .PCSGNet import PCSGNet
else:
    from PCSGNet import PCSGNet
from utils.get_cls_map_j import get_cls_map
from utils.utils import BATCH_SIZE_TRAIN

train_ratio = [0.90]

# 定义数据集及其对应的 PATCH_SIZE 和 LEARNING_RATE
DATASET_CONFIG = {
    'HH': [
        {'patch_size': 7, 'learning_rate': 0.0005},
    ]
}

# 定义所有数据集的类别
CLASS_IP = ['Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn', 'Grass-pasture', 'Grass-trees',
            'Grass-pasture-mowed', 'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
            'Soybean-clean', 'Wheat', 'Woods', 'Buildings-Grass-Trees-Drives', 'Stone-Steel-Towers']
CLASS_BA = ['Alfalfa', 'Corn-notill', 'Corn-mintill', 'Corn', 'Grass-pasture', 'Grass-trees',
            'Grass-pasture-mowed', 'Hay-windrowed', 'Oats', 'Soybean-notill', 'Soybean-mintill',
            'Soybean-clean', 'Wheat', 'Woods']
CLASS_PU = ['Asphalt', 'Meadows', 'Gravel', 'Trees', 'Painted metal sheets', 'Bare Soil',
            'Bitumen', 'Self-Blocking Bricks', 'Shadows']
CLASS_HC = ["Strawberry", "Grass", "Cowpea", "Red roof", "Soybean", "Gray roof", "Sorghum", "Plastic",
            "Water spinach", "Bare soil", "Watermelon", "Road", "Greens", "Bright", "Trees", "Water"]
CLASS_HH = ["Red roof", "Brassica chinensis", "Road", "Small Brassica chinensis", "Bare soil", "Lactuca sativa",
            "Cotton", "Celtuce", "Cotton firewood", "Film covered lettuce", "Rape", "Romaine lettuce",
            "Chinese cabbage", "Carrot", "Pakchoi", "White radish", "Cabbage", "Garlic sprout", "Tuber mustard",
            "Broad bean", "Brassica parachinensis", "Tree"]
CLASS_HT = ["Red roof", "Brassica chinensis", "Road", "Small Brassica chinensis", "Bare soil", "Lactuca sativa",
            "Cotton", "Celtuce", "Cotton firewood", "Film covered lettuce", "Rape", "Romaine lettuce",
            "Chinese cabbage", "Carrot", "Pakchoi"]
CLASS_LK = ["Corn", "Cotton", "Sesame", "Broad-leaf soybean", "Narrow-leaf soybean", "Rice", "Water",
            "Roads and houses", "Mixed weed"]
CLASS_SA = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13",
            "14", "15", "16"]
CLASS_KSC = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13"]
CLASS_XA = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15",
            "16", "17", "18", "19", "20"]
CLASS_PC = ['Water', 'Trees', 'Asphalt', 'Self-Blocking Bricks', 'Bitumen', "Tiles",
            'Shadows', 'Meadows', 'Bare Soil']

# 数据集配置
name_list = {
    'IP': ["Indian_pines_corrected.mat",
           "Indian_pines_gt.mat", "indian_pines_corrected", "indian_pines_gt", CLASS_IP],
    'PU': ["PaviaU.mat", "PaviaU_gt.mat", "paviaU", "paviaU_gt", CLASS_PU],
    'KSC': ["KSC.mat", "KSC_gt.mat", "KSC", "KSC_gt", CLASS_KSC],
    'BA': ["Botswana.mat", "Botswana_gt.mat", "Botswana", "Botswana_gt", CLASS_BA],
    'HT': ["Houston.mat", "Houston_gt.mat", "Houston", "Houston_gt", CLASS_HT],
    'HH': ["WHU_Hi_HongHu.mat", "WHU_Hi_HongHu_gt.mat", "WHU_Hi_HongHu", "WHU_Hi_HongHu_gt", CLASS_HH],
    'HC': ["WHU_Hi_HanChuan.mat", "WHU_Hi_HanChuan_gt.mat", "WHU_Hi_HanChuan", "WHU_Hi_HanChuan_gt", CLASS_HC],
    'LK': ["WHU_Hi_LongKou.mat", "WHU_Hi_LongKou_gt.mat", "WHU_Hi_LongKou", "WHU_Hi_LongKou_gt", CLASS_LK],
    'SA': ["Salinas_corrected.mat", "Salinas_gt.mat", "salinas_corrected", "salinas_gt", CLASS_SA],
    'XA': ["XiongAn.mat", "XiongAn_gt.mat", "XiongAn", "XiongAn_gt", CLASS_XA],
    'PC': ["Pavia.mat", "Pavia_gt.mat", "pavia", "pavia_gt", CLASS_PC]
}


def loadData(dataset_name, data_path='E:/Python_code/Contrast_Algorithm/data/'):
    if dataset_name not in name_list:
        raise ValueError(f"Invalid dataset name. Please choose from: {list(name_list.keys())}")
    data_file = os.path.join(data_path, name_list[dataset_name][0])
    gt_file = os.path.join(data_path, name_list[dataset_name][1])
    data = sio.loadmat(data_file)[name_list[dataset_name][2]]
    labels = sio.loadmat(gt_file)[name_list[dataset_name][3]]
    return data, labels


# ================= 新增：严格的区域不相交区块划分 =================
def generate_disjoint_blocks(y, windowSize, testRatio, randomState=345):
    """
    生成严格不相交的训练和测试区块。
    交界处的 patch 会被丢弃，防止任何像素级重叠。
    """
    np.random.seed(randomState)
    H, W = y.shape
    margin = int((windowSize - 1) / 2)

    # 定义区块大小，必须大于 patch_size 以保证有足够的提取空间
    block_size = windowSize * 2
    num_blocks_h = math.ceil(H / block_size)
    num_blocks_w = math.ceil(W / block_size)

    blocks = [(r, c) for r in range(num_blocks_h) for c in range(num_blocks_w)]
    np.random.shuffle(blocks)

    # assignment 矩阵: 0=边界/背景丢弃, 1=Train区块, 2=Test区块
    block_assignment = np.zeros((H, W), dtype=int)

    valid_pixels = np.sum(y > 0)
    target_train_pixels = int(valid_pixels * (1 - testRatio))
    current_train_pixels = 0

    # 随机分配区块给训练集，直到满足 train_ratio
    for r, c in blocks:
        r_start, r_end = r * block_size, min((r + 1) * block_size, H)
        c_start, c_end = c * block_size, min((c + 1) * block_size, W)

        if current_train_pixels < target_train_pixels:
            block_assignment[r_start:r_end, c_start:c_end] = 1
            current_train_pixels += np.sum(y[r_start:r_end, c_start:c_end] > 0)
        else:
            block_assignment[r_start:r_end, c_start:c_end] = 2

    train_centers = np.zeros((H, W), dtype=bool)
    test_centers = np.zeros((H, W), dtype=bool)

    # 扫描整图，只保留严格落在一个区块内的中心点
    for r in range(margin, H - margin):
        for c in range(margin, W - margin):
            if y[r, c] == 0:
                continue

            # 检查当前 patch 的完整感受野范围
            window_assignment = block_assignment[r - margin:r + margin + 1, c - margin:c + margin + 1]

            # 如果感受野内全为1，则是纯净的Train Patch；全为2则是Test Patch
            if np.all(window_assignment == 1):
                train_centers[r, c] = True
            elif np.all(window_assignment == 2):
                test_centers[r, c] = True
            # 如果包含0或同时包含1和2，说明跨越了边界，直接丢弃（死区）

    return train_centers, test_centers


# ================= 新增：防止泄露的 PCA 降维 =================
def apply_PCA_train_only(X, train_centers, numComponents):
    """
    仅在训练像素上 fit PCA，然后 transform 整张图。
    """
    H, W, C = X.shape
    X_flat = np.reshape(X, (-1, C))
    train_centers_flat = np.reshape(train_centers, (-1,))

    # 严格仅使用被划分为 Train 的中心像素来拟合 PCA
    X_train_pixels = X_flat[train_centers_flat == True]

    pca = PCA(n_components=numComponents, whiten=True)
    pca.fit(X_train_pixels)  # Fit on Train

    # 应用到所有像素
    newX_flat = pca.transform(X_flat)
    newX = np.reshape(newX_flat, (H, W, numComponents))
    return newX


def padWithZeros(X, margin=2):
    newX = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    newX[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return newX


# ================= 修改：基于掩码提取不相交 Patch =================
def create_disjoint_image_cubes(X, y, train_centers, test_centers, windowSize=11):
    margin = int((windowSize - 1) / 2)
    zeroPaddedX = padWithZeros(X, margin=margin)

    X_train, y_train = [], []
    X_test, y_test = [], []
    X_all, y_all = [], []

    H, W = y.shape
    for r in range(H):
        for c in range(W):
            if y[r, c] == 0:
                continue

            patch = zeroPaddedX[r:r + windowSize, c:c + windowSize, :]
            label = y[r, c] - 1

            # 【修复点 1】：X_all 需要包含所有的非背景像素，用来重建完整的全图预测
            X_all.append(patch)
            y_all.append(label)

            # 训练集和测试集依然保持严格不相交，死区像素不进入训练和测试评估
            if train_centers[r, c]:
                X_train.append(patch)
                y_train.append(label)
            elif test_centers[r, c]:
                X_test.append(patch)
                y_test.append(label)

    return np.array(X_train), np.array(X_test), np.array(y_train), np.array(y_test), np.array(X_all), np.array(y_all)


BATCH_SIZE_TRAIN = 64


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def compute_flops(model, input_size, device='cuda'):
    dummy_input = torch.randn(1, 1, *input_size).to(device)
    flops, params = profile(model, inputs=(dummy_input,), verbose=False)
    return flops, params


# ================= 修改：整合新的无泄露 Pipeline =================
def create_data_loader(dataset_name, trs, pca_components=30, patch_size=15):
    X, y = loadData(dataset_name)
    test_ratio = trs

    print('Hyperspectral data shape: ', X.shape)
    print('Label shape: ', y.shape)

    print('\n... ... Generating disjoint spatial blocks (Scheme 1) ... ...')
    train_centers, test_centers = generate_disjoint_blocks(y, windowSize=patch_size, testRatio=test_ratio)
    print(f"Valid Train patches generated: {np.sum(train_centers)}")
    print(f"Valid Test patches generated: {np.sum(test_centers)}")

    print('\n... ... PCA tranformation (Fitted on Train Only) ... ...')
    X_pca = apply_PCA_train_only(X, train_centers, numComponents=pca_components)
    print('Data shape after PCA: ', X_pca.shape)

    print('\n... ... Create disjoint data cubes ... ...')
    Xtrain, Xtest, y_train, y_test, X_all, y_all = create_disjoint_image_cubes(
        X_pca, y, train_centers, test_centers, windowSize=patch_size)
    print('Xtrain shape: ', Xtrain.shape)
    print('Xtest  shape: ', Xtest.shape)
    print('X_all  shape: ', X_all.shape)  # X_all 的数量现在应该等同于原图的非背景像素总数

    # 维度转换为 PyTorch 格式
    X_all = X_all.reshape(-1, patch_size, patch_size, pca_components, 1).transpose(0, 4, 3, 1, 2)
    Xtrain = Xtrain.reshape(-1, patch_size, patch_size, pca_components, 1).transpose(0, 4, 3, 1, 2)
    Xtest = Xtest.reshape(-1, patch_size, patch_size, pca_components, 1).transpose(0, 4, 3, 1, 2)

    all_dataset = TestDS(X_all, y_all)
    trainset = TrainDS(Xtrain, y_train)
    testset = TestDS(Xtest, y_test)

    train_loader = torch.utils.data.DataLoader(dataset=trainset, batch_size=BATCH_SIZE_TRAIN, shuffle=True,
                                               num_workers=0)
    test_loader = torch.utils.data.DataLoader(dataset=testset, batch_size=BATCH_SIZE_TRAIN, shuffle=False,
                                              num_workers=0)
    all_data_loader = torch.utils.data.DataLoader(dataset=all_dataset, batch_size=BATCH_SIZE_TRAIN, shuffle=False,
                                                  num_workers=0)

    return train_loader, test_loader, all_data_loader, y


# 保持 TrainDS 和 TestDS 类不变[cite: 1]
class TrainDS(torch.utils.data.Dataset):
    def __init__(self, Xtrain, ytrain):
        self.len = Xtrain.shape[0]
        self.x_data = torch.FloatTensor(Xtrain)
        self.y_data = torch.LongTensor(ytrain)

    def __getitem__(self, index): return self.x_data[index], self.y_data[index]

    def __len__(self): return self.len


class TestDS(torch.utils.data.Dataset):
    def __init__(self, Xtest, ytest):
        self.len = Xtest.shape[0]
        self.x_data = torch.FloatTensor(Xtest)
        self.y_data = torch.LongTensor(ytest)

    def __getitem__(self, index): return self.x_data[index], self.y_data[index]

    def __len__(self): return self.len


def train(train_loader, test_loader, epochs, num_classes, trs, dataset_name, patch_size, learning_rate):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    net = PCSGNet(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=learning_rate)
    total_params, trainable_params = count_parameters(net)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    flops, params = compute_flops(net, (30, patch_size, patch_size), device=device)
    print(f"Total FLOPs: {flops / 1e6:.2f} MFLOPs")

    total_loss = 0
    training_start = time.perf_counter()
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
            total_loss += loss.item()

        epoch_loss /= len(train_loader)
        print('[Epoch: %d]  [loss avg: %.4f]  [current loss: %.6f]' % (
            epoch + 1, total_loss / (epoch + 1), epoch_loss))

    training_time = time.perf_counter() - training_start
    test_start = time.perf_counter()
    y_pred_test, y_test = test(device, net, test_loader)
    classification, oa, confusion, each_acc, aa, kappa = acc_reports(
        y_test, y_pred_test, name_list[dataset_name][4]
    )
    test_time = time.perf_counter() - test_start

    final_metrics = {
        'epoch': epochs,
        'oa': oa,
        'aa': aa,
        'kappa': kappa,
        'each_acc': each_acc,
        'confusion': confusion,
        'classification': classification,
        'training_time': training_time,
        'test_time': test_time,
    }
    print(f"Final epoch {epochs}: OA={oa:.2f}%, AA={aa:.2f}%, Kappa={kappa:.2f}%")
    return net, device, final_metrics, flops, params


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


def AA_andEachClassAccuracy(confusion_matrix):
    list_diag = np.diag(confusion_matrix)
    list_raw_sum = np.sum(confusion_matrix, axis=1)
    each_acc = np.nan_to_num(truediv(list_diag, list_raw_sum))
    average_acc = np.mean(each_acc)
    return each_acc, average_acc


def acc_reports(y_test, y_pred_test, target_names):
    classification = classification_report(y_test, y_pred_test, digits=4, target_names=target_names)
    oa = accuracy_score(y_test, y_pred_test)
    confusion = confusion_matrix(y_test, y_pred_test)
    each_acc, aa = AA_andEachClassAccuracy(confusion)
    kappa = cohen_kappa_score(y_test, y_pred_test)
    return classification, oa * 100, confusion, each_acc * 100, aa * 100, kappa * 100


def main(dataset_name, trs, j, patch_size, learning_rate):
    num_classes = len(name_list[dataset_name][4])

    train_loader, test_loader, all_data_loader, y_all = create_data_loader(dataset_name, trs, patch_size=patch_size)

    net, device, final_metrics, _, _ = train(
        train_loader, test_loader, epochs=100, num_classes=num_classes, trs=trs,
        dataset_name=dataset_name, patch_size=patch_size, learning_rate=learning_rate
    )

    output_dir = f"cls_result_不相交_test/{dataset_name}/{patch_size}/{learning_rate}"
    os.makedirs(output_dir, exist_ok=True)
    file_prefix = f"{dataset_name}_{round((1.0 - trs), 2) * 100}%_{j}"
    file_name = f"{output_dir}/{file_prefix}.txt"
    weights_path = f"{output_dir}/{file_prefix}_final.pth"
    torch.save(net.state_dict(), weights_path)

    with open(file_name, 'w') as x_file:
        x_file.write(f'Final epoch: {final_metrics["epoch"]}\n')
        x_file.write(f'Training_Time: {final_metrics["training_time"]:.2f} (s)\n')
        x_file.write(f'Test_time: {final_metrics["test_time"]:.2f} (s)\n')
        x_file.write(f'Kappa accuracy: {final_metrics["kappa"]:.2f}%\n')
        x_file.write(f'Overall accuracy: {final_metrics["oa"]:.2f}%\n')
        x_file.write(f'Average accuracy: {final_metrics["aa"]:.2f}%\n')
        x_file.write(f'Each accuracy: {final_metrics["each_acc"]}\n')
        x_file.write('\n')
        x_file.write(final_metrics['classification'])
        x_file.write('\n')
        x_file.write(np.array2string(final_metrics['confusion'], separator=' '))

    if trs == 0.90:
        path = f'cls_result_不相交_test/{dataset_name}/{patch_size}/{learning_rate}/classification_maps/'
        os.makedirs(path, exist_ok=True)
        get_cls_map(net, device, all_data_loader, y_all, 2, 0.01, j, path, dataset_name)
        print("####")


if __name__ == '__main__':
    dataset_list = ['IP', 'PU', 'KSC', 'BA', 'HT', 'HH', 'HC', 'LK', 'SA', 'XA', 'PC']
    print("Datasets to be trained:", dataset_list)

    for dataset_name in dataset_list:
        if dataset_name not in name_list:
            print(f"Error: '{dataset_name}' is not a valid dataset. Skipping...")
            continue
        if dataset_name not in DATASET_CONFIG:
            print(f"Error: '{dataset_name}' has no configuration defined. Skipping...")
            continue

        # 获取该数据集的所有配置
        configs = DATASET_CONFIG[dataset_name]
        if not isinstance(configs, list):
            configs = [configs]  # 兼容单个配置的情况

        for config in configs:
            patch_size = config['patch_size']
            learning_rate = config['learning_rate']

            for trs in train_ratio:
                for j in range(1, 11):
                    print(f"-------Dataset: {dataset_name}, train_ratio: {round((1.0 - trs), 2) * 100}%, "
                          f"patch_size: {patch_size}, learning_rate: {learning_rate}, number{j}-------")
                    main(dataset_name, trs, j, patch_size, learning_rate)
