import requests
import os
import time
from tqdm import tqdm

print("==========================================")
print(" 🏛️ 纽约大都会艺术博物馆 (The Met) 宋画打包器")
print("==========================================\n")

base_dir = "dataset/chinese_landscape/Qing_Met"
os.makedirs(base_dir, exist_ok=True)

# 统一设置全局伪装头（告诉服务器：我是正常的 Chrome 浏览器，不是机器人）
headers = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# ==========================================
# 第一阶段：检索候选 ID
# ==========================================
print("👉 第一阶段：检索 The Met 数据库...")
search_url = "https://collectionapi.metmuseum.org/public/collection/v1/search"
params = {
    "departmentId": 6,  # 亚洲艺术部
    "hasImages": "true",  # 必须有图片
    "q": "Qing landscape"  # 英文检索
}

try:
    # 修复：加上了 headers=headers
    response = requests.get(search_url, params=params, headers=headers, timeout=15)
    response.raise_for_status()
    data = response.json()
    object_ids = data.get("objectIDs") or []
    print(f"✅ 找到 {len(object_ids)} 件相关候选文物。")
except Exception as e:
    print(f"❌ 检索 API 失败: {e}")
    exit()

# ==========================================
# 第二阶段：提取元数据并严密筛选
# ==========================================
print("\n👉 第二阶段：筛选纯正的宋代画作 (API 限制，请耐心等待)...")
valid_artworks = []

for obj_id in tqdm(object_ids[:300], desc="Filtering metadata"):
    obj_url = f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{obj_id}"
    try:
        # 修复：加上了 headers=headers
        res = requests.get(obj_url, headers=headers, timeout=10)
        if res.status_code == 200:
            info = res.json()

            culture = info.get("culture", "")
            period = info.get("period", "")
            img_url = info.get("primaryImage")

            # 双重校验：包含 China 和 Qing，且有图片
            if "China" in culture and "Qing" in period and img_url:
                valid_artworks.append({
                    "id": obj_id,
                    "title": info.get("title", "Untitled"),
                    "url": img_url
                })
        time.sleep(0.05)
    except Exception:
        continue

print(f"\n✅ 终极筛选完成！成功锁定 {len(valid_artworks)} 张大都会高清宋画真迹。")

# ==========================================
# 第三阶段：批量下载高清原图
# ==========================================
print("\n👉 第三阶段：开始下载高清原图...")
for art in tqdm(valid_artworks, desc="Downloading"):
    file_name = f"Qing_Met_{art['id']}.jpg"
    save_path = os.path.join(base_dir, file_name)

    # 同样支持断点续传
    if not os.path.exists(save_path):
        try:
            # 大都会的图片通常很大（几MB到十几MB），必须 stream 分块写入
            img_res = requests.get(art["url"], stream=True, timeout=20)
            if img_res.status_code == 200:
                with open(save_path, 'wb') as f:
                    for chunk in img_res.iter_content(1024):
                        f.write(chunk)
        except Exception as e:
            tqdm.write(f"⚠️ 下载失败 {file_name}: {e}")

print("\n🎉 大都会宋画扩充包下载完毕！")
print("你可以将这些图片直接合并到你的台北故宫 Qing 文件夹中。")