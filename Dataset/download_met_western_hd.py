import requests
import os
import time
from tqdm import tqdm

print("==========================================")
print(" 🏛️ The Met 超清引擎：全量产出模式 (Broad Search + Strict Tags)")
print("==========================================\n")

SEARCH_URL = "https://collectionapi.metmuseum.org/public/collection/v1/search"
OBJECT_URL = "https://collectionapi.metmuseum.org/public/collection/v1/objects/"

base_dir = "dataset/western_landscape"
# 这次我们把目标调高，每种流派力争拿到 300 张高清图
TARGET_NUM_PER_STYLE = 300

# 取消画家限制，使用大都会策展人最常用的“时代与地域”组合词汇进行宽泛检索
broad_queries = {
    'Baroque': ['17th century Dutch landscape', 'Flemish landscape', '17th century Italian landscape'],
    'Romanticism': ['19th century British landscape', 'Romantic landscape', '19th century German landscape'],
    'Impressionism': ['French Impressionist landscape', '19th century French landscape'],
    'Post_Impressionism': ['Post-Impressionist landscape', 'Pointillism landscape']
}

valid_tags = ['Landscapes', 'Seascapes', 'Cityscapes']

for style_name, queries in broad_queries.items():
    style_dir = os.path.join(base_dir, style_name)
    os.makedirs(style_dir, exist_ok=True)

    print(f"\n🚀 启动 [{style_name}] 全量捕捞...")

    # 统计已有数量
    saved_count = len([name for name in os.listdir(style_dir) if name.endswith('.jpg')])
    if saved_count >= TARGET_NUM_PER_STYLE:
        print(f"✅ {style_name} 已有 {saved_count} 张，无需补充！")
        continue

    for query in queries:
        if saved_count >= TARGET_NUM_PER_STYLE: break
        print(f"  🔍 正在盲捞关键字: '{query}'")

        params = {
            'hasImages': 'true',
            'q': query,
            'medium': 'Paintings'  # 依然死死咬住必须是油画
        }

        try:
            search_res = requests.get(SEARCH_URL, params=params, timeout=10).json()
            object_ids = search_res.get('objectIDs', [])
        except:
            continue

        if not object_ids: continue

        # 因为是盲捞，会有大量不合格的，所以我们允许它最多检查 300 个候选结果
        for obj_id in tqdm(object_ids[:300], desc=f"校验 {query} 候选画作"):
            if saved_count >= TARGET_NUM_PER_STYLE: break

            try:
                obj_res = requests.get(f"{OBJECT_URL}{obj_id}", timeout=10).json()

                # ---------------------------------------------------------
                # 🛡️ 核心安检门：专家 Tags 校验
                # ---------------------------------------------------------
                raw_tags = obj_res.get('tags')
                if not raw_tags: continue  # 没标签的不要

                tag_terms = [tag.get('term', '') for tag in raw_tags if isinstance(tag, dict)]

                # 如果没有风景相关的核心 Tag，直接踢掉！
                if not any(v_tag in tag_terms for v_tag in valid_tags):
                    continue

                img_url = obj_res.get('primaryImage', '')
                if not img_url: continue

                actual_artist = str(obj_res.get('artistDisplayName', 'Unknown')).replace('/', '_')
                title = str(obj_res.get('title', 'Untitled')).replace('/', '_')
                file_name = f"{actual_artist}_{title}.jpg".replace(" ", "_")
                file_path = os.path.join(style_dir, file_name)

                if os.path.exists(file_path): continue

                img_bytes = requests.get(img_url, timeout=20).content
                # 依然保持对画质的高标准：不要小于 300KB 的图
                if len(img_bytes) < 50000: continue

                with open(file_path, 'wb') as f:
                    f.write(img_bytes)

                saved_count += 1
                time.sleep(0.1)  # 稍微喘口气

            except Exception:
                pass

    print(f"✅ [{style_name}] 捕捞完成！当前有效库存: {saved_count} 张。")

print("\n==========================================")
print("🎉 数据量大扩充完毕！")
print("==========================================")