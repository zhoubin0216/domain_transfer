import os
from PIL import Image
import shutil
from tqdm import tqdm

print("==========================================")
print(" 🚑 东方水墨数据集：抢救与 B+ 级重新过滤")
print("==========================================\n")

base_dir = "dataset/chinese_landscape"
trash_dir = "dataset/chinese_landscape_low_res_trash"

MIN_FILE_SIZE_KB = 50  # 放宽到 50 KB
MIN_SHORTER_EDGE = 300  # 放宽到 300 像素

# 2. 执行温和质检
removed_count = 0
kept_count = 0

for dynasty in ['Song', 'Yuan', 'Ming', 'Qing']:
    dynasty_dir = os.path.join(base_dir, dynasty)
    if not os.path.exists(dynasty_dir): continue

    for filename in tqdm(os.listdir(dynasty_dir), desc=f"检查 {dynasty}"):
        if not filename.lower().endswith(('.jpg', '.jpeg', '.png')): continue

        file_path = os.path.join(dynasty_dir, filename)
        file_size_kb = os.path.getsize(file_path) / 1024

        try:
            with Image.open(file_path) as img:
                width, height = img.size
                shorter_edge = min(width, height)

            # 温和过滤逻辑
            if file_size_kb < MIN_FILE_SIZE_KB or shorter_edge < MIN_SHORTER_EDGE:
                shutil.move(file_path, os.path.join(trash_dir, filename))
                removed_count += 1
            else:
                kept_count += 1

        except Exception as e:
            shutil.move(file_path, os.path.join(trash_dir, filename))
            removed_count += 1

print("\n==========================================")
print(f"✅ B+级质检完成！")
print(f"🗑️  仅剔除了 {removed_count} 张真正的‘马赛克’烂图。")
print(f"✨  成功保留了 {kept_count} 张足够用于 224x224 切片的高质量图！")
print("==========================================")