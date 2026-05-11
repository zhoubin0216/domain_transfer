import os
import numpy as np
import pandas as pd

# ================= 配置：路径映射中心 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CONFIG = {
    'western': {
        'csv': os.path.join(BASE_DIR, "Dataset", "dataset_cut", "western_landscape_mapping.csv"),
        'cnn_npz': os.path.join(BASE_DIR, "Dataset", "western_features.npz"),
        'vit_npz': os.path.join(BASE_DIR, "Dataset", "western_features_deit.npz"),
        'vit_csv': os.path.join(BASE_DIR, "Dataset", "dataset_cut_vit", "western_landscape_mapping.csv")
    },
    'chinese': {
        'csv': os.path.join(BASE_DIR, "Dataset", "dataset_cut", "chinese_landscape_mapping.csv"),
        'cnn_npz': os.path.join(BASE_DIR, "Dataset", "chinese_features.npz"),
        'vit_npz': os.path.join(BASE_DIR, "Dataset", "chinese_features_deit.npz"),
        'vit_csv': os.path.join(BASE_DIR, "Dataset", "dataset_cut_vit", "chinese_landscape_mapping.csv")
    }
}


def fetch_art_features(domain, model_type, original_filename):
    """
    通用溯源函数
    :param domain: 'western' 或 'chinese'
    :param model_type: 'cnn' 或 'vit'
    :param original_filename: 原始文件名 (例如: 'Song_故畫00005300000.jpg')
    """
    print(f"\n🔍 [溯源中] 领域:{domain} | 模型:{model_type} | 目标:{original_filename}")

    # 1. 获取对应的路径
    conf = CONFIG[domain]
    # ViT 和 CNN 可能对应不同的 CSV（因为切片逻辑不同）
    csv_path = conf['vit_csv'] if model_type == 'vit' else conf['csv']
    npz_path = conf['vit_npz'] if model_type == 'vit' else conf['cnn_npz']

    if not os.path.exists(csv_path) or not os.path.exists(npz_path):
        print(f"❌ 找不到数据文件，请检查路径或确保提取已完成。")
        return None

    # 2. 加载数据
    df = pd.read_csv(csv_path)
    data = np.load(npz_path)
    features = data['features']
    filenames = data['filenames']

    # 3. 在 CSV 中定位原图信息
    match = df[df['Original_Filename'] == original_filename]
    if match.empty:
        print(f"❌ 在映射表中未找到: {original_filename}")
        return None

    row = match.iloc[0]
    category = row['Category'].lower()
    res_type = row['Resolution']
    # 🛡️ 核心修复：强制 3 位补零
    img_idx = f"{int(row['Image_Index']):03d}"

    # 4. 组装切片前缀 (适配中国画的 h_met/h_net 结构)
    target_prefix = f"{category}_{res_type}_{img_idx}_"
    print(f"🔗 匹配前缀: {target_prefix}")

    # 5. 检索
    matching_indices = np.where(np.char.startswith(filenames.astype(str), target_prefix))[0]

    if len(matching_indices) == 0:
        print("⚠️ 未找到匹配特征。")
        return None

    target_feats = features[matching_indices]
    print(f"✅ 提取成功！获得 {len(target_feats)} 个特征向量，维度: {target_feats.shape[-1]}")

    return target_feats


# ================= 使用示例 =================
if __name__ == "__main__":
    # 示例 1: 查看西方莫奈的 CNN 特征 (512d)
    feat1 = fetch_art_features('western', 'cnn', "Van_Goyen,_Paysage_fluvial.jpg")

    # 示例 2: 查看中国宋代画作的 ViT 特征 (192d)
    feat2 = fetch_art_features('chinese', 'vit', 'Song_故畫00005300000.jpg')

