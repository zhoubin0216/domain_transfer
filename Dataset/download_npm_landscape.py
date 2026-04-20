import pandas as pd
import os
import requests
from tqdm import tqdm

print("==========================================")
print(" 台北故宫书画数据获取管线 (A级项目特供版)")
print("==========================================\n")

print("👉 第一阶段：读取与不对称数据打捞...")

# 1. 读取 CSV 文件
# 加上 dtype=str 防止 identifier 等数字开头的字符串被误读
try:
    df = pd.read_csv('npm_data.csv', dtype=str)
except FileNotFoundError:
    print("❌ 错误：找不到 'npm_data.csv'，请确认文件是否在当前目录下！")
    exit()

# 2. 类别过滤：只保留繁体的 '繪畫'
df_paintings = df[df['category'] == '繪畫'].copy()


# 3. 朝代分类与映射
def assign_dynasty(text):
    if type(text) != str: return None
    if '宋' in text:
        return 'Song'
    elif '元' in text:
        return 'Yuan'
    elif '明' in text:
        return 'Ming'
    elif '清' in text:
        return 'Qing'
    else:
        return None


df_paintings.loc[:, 'Dynasty'] = df_paintings['era'].apply(assign_dynasty)

# 4. 实施“不对称打捞”策略 (化解长尾分布)
# 池子 A：明清数据量大，使用严格的正向匹配词库
strict_keywords = '山|水|溪|谿|江|河|湖|峰|景|林|巖|壑|雲|石|雪|春|秋'
mask_ming_qing = (
        (df_paintings['Dynasty'].isin(['Ming', 'Qing'])) &
        (df_paintings['name'].str.contains(strict_keywords, na=False))
)

# 池子 B：宋元数据珍贵，使用反向排除法（排除明显非风景题材）
exclude_keywords = '花|鳥|卉|草|蟲|獸|馬|牛|魚|人|仙|佛|菩薩|羅漢|仕女|肖像|帝'
mask_song_yuan = (
        (df_paintings['Dynasty'].isin(['Song', 'Yuan'])) &
        (~df_paintings['name'].str.contains(exclude_keywords, na=False))
)

# 合并两个池子
df_landscape = df_paintings[mask_ming_qing | mask_song_yuan]

# 5. 终极过滤：必须有朝代，且必须有大图链接
df_final = df_landscape.dropna(subset=['Dynasty', 'imageUrl_m'])

print("\n✅ 清洗完毕！各朝代可用高清水墨画数量分布：")
print(df_final['Dynasty'].value_counts())

# 保存一份干净的 Metadata（这是写进 Report 里的核心数据资产）
clean_csv_name = 'npm_landscape_metadata_clean.csv'
df_final.to_csv(clean_csv_name, index=False, encoding='utf-8-sig')
print(f"✅ 干净的元数据表已保存为: {clean_csv_name}")

print("\n👉 第二阶段：开始批量下载高质图像...")

# 设置图片保存的主目录
base_dir = 'dataset/chinese_landscape'

# 根据存在的朝代自动创建文件夹
for dynasty in df_final['Dynasty'].unique():
    os.makedirs(os.path.join(base_dir, dynasty), exist_ok=True)

# 设定最大类别的数量上限 (Ceiling)
MAX_SAMPLES_PER_CLASS = 400

df_sampled = df_final.groupby('Dynasty', group_keys=False).apply(
    lambda x: x.sample(n=min(len(x), MAX_SAMPLES_PER_CLASS), random_state=42) # random_state 保证每次抽样的结果一致
)

print("\n🎯 经过【欠采样】削峰后的最终训练图像数量：")
print(df_sampled['Dynasty'].value_counts())

# 把用来下载的表替换成抽样后的表
df_final = df_sampled

# 遍历干净的数据表进行下载
# tqdm 提供炫酷的进度条
for index, row in tqdm(df_final.iterrows(), total=df_final.shape[0], desc="Downloading"):
    dynasty = row['Dynasty']
    img_url = row['imageUrl_m']  # 强制使用较大的图片链接
    item_id = row['identifier']

    # 构造安全的文件名：朝代_ID.jpg
    file_name = f"{dynasty}_{item_id}.jpg"
    save_path = os.path.join(base_dir, dynasty, file_name)

    # 如果文件已存在，则跳过（支持断点续传）
    if not os.path.exists(save_path):
        try:
            # 伪装成浏览器请求图片，防止 403 Forbidden
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            }
            response = requests.get(img_url, headers=headers, stream=True, timeout=15)

            if response.status_code == 200:
                with open(save_path, 'wb') as f:
                    # 分块写入，防止撑爆内存
                    for chunk in response.iter_content(1024):
                        f.write(chunk)
            else:
                tqdm.write(f"⚠️ 下载失败 {file_name}，HTTP 状态码: {response.status_code}")

        except Exception as e:
            tqdm.write(f"❌ 请求超时或网络错误 {file_name}: {e}")

print("\n🎉 全部处理完成！你的‘东方水墨画数据集’已构建完毕。")