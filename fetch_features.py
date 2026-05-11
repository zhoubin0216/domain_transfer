import os
import numpy as np
import pandas as pd

# ================= 配置基准路径 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def fetch_art_features(domain, scale, model_type, original_filename):
    """
    全矩阵通用特征溯源函数 (3D Routing)

    :param domain: 'western' 或 'chinese'
    :param scale: 'h' (高清无压) 或 'l' (短边压缩)
    :param model_type: 'cnn' (ResNet-18) 或 'vit' (DeiT-Tiny)
    :param original_filename: 原始文件名 (例如: 'Song_故畫00005300000.jpg')
    """
    print(f"\n🔍 [矩阵定位] 领域:{domain} | 尺度:{scale} | 架构:{model_type} | 目标原画:{original_filename}")

    # 1. 🌟 动态构建映射表 (CSV) 和特征库 (NPZ) 路径
    csv_dir = f"dataset_cut_{scale}"
    csv_name = f"{domain}_landscape_mapping.csv"
    csv_path = os.path.join(BASE_DIR, "Dataset", csv_dir, csv_name)

    npz_name = f"{domain}_features_{scale}_{model_type}.npz"
    npz_path = os.path.join(BASE_DIR, "Dataset", npz_name)

    # 路径安全检查
    if not os.path.exists(csv_path):
        print(f"❌ 找不到映射表: {csv_path}")
        return None
    if not os.path.exists(npz_path):
        print(f"❌ 找不到特征库: {npz_path}")
        return None

    # 2. 加载数据
    df = pd.read_csv(csv_path)
    data = np.load(npz_path)
    features = data['features']
    filenames = data['filenames']

    # 3. 在对应的 CSV 中定位原图信息
    match = df[df['Original_Filename'] == original_filename]
    if match.empty:
        print(f"❌ 在 {scale} 尺度的映射表中未找到原画: {original_filename}")
        return None

    row = match.iloc[0]
    category = row['Category'].lower()
    res_type = row['Resolution']
    # 🛡️ 强制 3 位补零对齐
    img_idx = f"{int(row['Image_Index']):03d}"

    # 4. 组装切片前缀匹配模式
    target_prefix = f"{category}_{res_type}_{img_idx}_"
    print(f"🔗 正在匹配前缀: {target_prefix}")

    # 5. 检索所有属于该原画的切片特征
    matching_indices = np.where(np.char.startswith(filenames.astype(str), target_prefix))[0]

    if len(matching_indices) == 0:
        print("⚠️ 映射表中存在该画，但特征库中未找到对应切片。")
        return None

    target_feats = features[matching_indices]
    print(f"✅ 溯源成功！(尺度 {scale}) 获得 {len(target_feats)} 个切片特征向量，维度: {target_feats.shape[-1]}")

    return target_feats


# ================= 矩阵交叉查询示例 =================
if __name__ == "__main__":
    # 【测试 A：架构差异】同一张西方画，无压缩 (h) 下的 CNN vs ViT
    test_western_img = "Van_Goyen,_Paysage_fluvial.jpg"
    print("\n--- 架构交叉对比测试 ---")
    feat_h_cnn = fetch_art_features('western', 'h', 'cnn', test_western_img)
    feat_h_vit = fetch_art_features('western', 'h', 'vit', test_western_img)

    # 【测试 B：尺度差异】同一张中国画，CNN 在有无压缩 (h vs l) 下的切片数量差异
    test_chinese_img = "Song_故畫00005300000.jpg"
    print("\n--- 尺度交叉对比测试 ---")
    feat_h_cnn_cn = fetch_art_features('chinese', 'h', 'cnn', test_chinese_img)
    feat_l_cnn_cn = fetch_art_features('chinese', 'l', 'cnn', test_chinese_img)