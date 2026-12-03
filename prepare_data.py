import os
import json
from datasets import load_dataset
from PIL import Image

# 1. 基础设置
OUTPUT_DIR = "data_processed"
IMAGE_DIR = os.path.join(OUTPUT_DIR, "images")
os.makedirs(IMAGE_DIR, exist_ok=True)

# 为了跑通流程，我们只取前 500 条数据（后续你可以改大）
NUM_SAMPLES = 500 

def prepare_data():
    print("正在加载 VLDBench 数据集...")
    # 加载训练集
    dataset = load_dataset("vector-institute/VLDBench", split="train")
    
    processed_data = []
    
    print(f"正在处理前 {NUM_SAMPLES} 条数据...")
    for i in range(min(NUM_SAMPLES, len(dataset))):
        item = dataset[i]
        
        # 提取字段
        headline = item.get("headline", "")
        text = item.get("article_text", "")
        label = item.get("multimodal_label", "") # 可能是 "Likely" 或 "Unlikely"
        image = item.get("image")
        
        # 2. 保存图片到本地，并生成相对路径
        image_filename = f"img_{i}.jpg"
        image_path = os.path.join(IMAGE_DIR, image_filename)
        
        if image is not None:
            if isinstance(image, Image.Image):
                image.save(image_path)
            else:
                # 如果 Hugging Face 返回的是 bytes
                with open(image_path, "wb") as f:
                    f.write(image)
        else:
            # 跳过没有图片的样本
            continue

        # 3. 构造对话数据格式 (Qwen-VL 常用格式)
        # 判断真假
        is_fake = (label.lower() == "unlikely") # 假设 unlikely 是假新闻
        answer_text = "判断：虚假。理由：该新闻的图文内容存在潜在的不一致，或者来自不可靠的来源。" if is_fake else "判断：真实。理由：图片与新闻文本描述相符，来源可靠。"
        
        # Qwen 的 prompt 格式
        system_prompt = "你是一个专业的多模态虚假新闻核查助手。请根据提供的新闻图片和文本，判断其真实性，并给出简要理由。"
        user_prompt = f"请核查以下新闻：\n标题：{headline}\n正文：{text}\n<image>"
        
        # 标准的 JSON 数据结构 (兼容 LLaMA-Factory 或 ms-swift)
        conversation = {
            "id": f"vld_{i}",
            "image": image_path,
            "conversations": [
                {"from": "system", "value": system_prompt},
                {"from": "human", "value": user_prompt},
                {"from": "gpt", "value": answer_text}
            ]
        }
        
        processed_data.append(conversation)
        
        if (i + 1) % 100 == 0:
            print(f"已处理 {i + 1} 条...")

    # 4. 保存为 JSON 文件
    json_path = os.path.join(OUTPUT_DIR, "train_data.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(processed_data, f, ensure_ascii=False, indent=4)
        
    print(f"数据处理完成！共保存 {len(processed_data)} 条数据，已存入 {json_path}")
    print(f"图片已保存在 {IMAGE_DIR} 文件夹下。")

if __name__ == "__main__":
    prepare_data()