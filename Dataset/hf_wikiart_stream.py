from datasets import load_dataset
import requests
import os
import time
from tqdm import tqdm
from PIL import Image
from io import BytesIO

print("==========================================")
print(" 🛸 欧洲风景画：HF 标签安检 + CDN 高清直连引擎")
print("==========================================\n")

base_dir = "dataset/western_landscape"
valid_genres = ['landscape', 'cityscape', 'marina', 'cloudscape']
TARGET_NUM = 300
styles_to_download = ['Baroque', 'Romanticism', 'Impressionism', 'Post_Impressionism']

counts = {style: 0 for style in styles_to_download}
for style in styles_to_download:
    os.makedirs(os.path.join(base_dir, style), exist_ok=True)

headers = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
}

print("📡 连接 Hugging Face 枢纽，获取纯净名单...")
dataset = load_dataset("Artificio/WikiArt", split="train", streaming=True)

pbar = tqdm(total=TARGET_NUM * 4, desc="提取高清名画")

for data in dataset:
    if all(c >= TARGET_NUM for c in counts.values()):
        print("\n✅ 所有流派高清图均已满编，收工！")
        break

    style_label = str(data.get('style', '')).strip()
    genre_label = str(data.get('genre', '')).strip().lower()

    # 1. 标签安检
    if not any(valid in genre_label for valid in valid_genres): continue

    target_dir = None
    if 'Baroque' in style_label:
        target_dir = 'Baroque'
    elif 'Romanticism' in style_label:
        target_dir = 'Romanticism'
    elif 'Post-Impressionism' in style_label or 'Post_Impressionism' in style_label:
        target_dir = 'Post_Impressionism'
    elif 'Impressionism' in style_label:
        target_dir = 'Impressionism'

    if not target_dir or counts[target_dir] >= TARGET_NUM: continue

    # 2. 组装高清直链 (CDN Direct Link)
    # HF 里的 artist 和 title 通常带有空格，我们将其转为 WikiArt 标准的 URL 格式（小写+横杠）
    raw_artist = str(data.get('artist', '')).lower().replace(' ', '-').replace('_', '-')
    raw_title = str(data.get('title', '')).lower().replace(' ', '-').replace('_', '-')

    file_name = f"{raw_artist}_{raw_title}.jpg"
    file_path = os.path.join(base_dir, target_dir, file_name)

    if os.path.exists(file_path):
        counts[target_dir] += 1
        pbar.update(1)
        continue

    # 试图从 WikiArt 官方原图库下载
    hd_url = f"https://uploads.wikiart.org/images/{raw_artist}/{raw_title}.jpg"
    success_hd = False

    try:
        # 只等待 5 秒，如果服务器不给，说明拼写有特殊字符
        response = requests.get(hd_url, headers=headers, timeout=5)
        if response.status_code == 200:
            # 校验一下这张图是不是真的大（大于 50KB 肯定是原图）
            if len(response.content) > 50000:
                with open(file_path, 'wb') as f:
                    f.write(response.content)
                success_hd = True
    except:
        pass

    # 3. 终极兜底策略：如果原图没拿到，再保存 HF 自带的压缩图
    if not success_hd:
        img = data['image']
        # 检查压缩图大小，如果太小（比如短边小于 224），干脆不要这幅画了！
        if img.width >= 224 and img.height >= 224:
            img.convert('RGB').save(file_path)
            # 存下压缩图
        else:
            # 图片实在太小，直接丢弃，不计入 count
            continue

    counts[target_dir] += 1
    pbar.update(1)
    time.sleep(0.1)  # 礼貌延时

pbar.close()
print("\n==========================================")
print("🎉 高清/合格西方风景画弹药库构建完毕！")
print("==========================================")