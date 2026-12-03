from datasets import load_dataset

print("正在下载/加载 VLDBench 数据集，这可能需要几分钟...")
# 从 Hugging Face 加载数据集（如果你国内网络连不上，需要配置 HF 镜像）
dataset = load_dataset("vector-institute/VLDBench", split="train")

print(f"数据集加载成功！总共有 {len(dataset)} 条数据。")

# 查看第一条数据的结构
sample = dataset[0]
print("\n--- 第一条数据的字段 ---")
for key in sample.keys():
    print(f"- {key}")

print("\n--- 文本和标签信息 ---")
print("标题:", sample.get("headline"))
print("真假标签:", sample.get("multimodal_label")) # 可能是 0/1 或者文本

# 保存第一张图片到本地看看
if "image" in sample and sample["image"] is not None:
    image = sample["image"]
    image.save("sample_image.jpg")
    print("\n已成功提取第一张图片并保存为 sample_image.jpg，请去文件夹里查看！")
else:
    print("\n注意：第一条数据没有图片。")