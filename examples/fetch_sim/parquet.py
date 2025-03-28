import pandas as pd

# 读取 Parquet 文件
df = pd.read_parquet("/home/hairuo/.cache/huggingface/lerobot/mani_lerobot/prepare_groceries/pick/pick_bowl/data/chunk-000/episode_000009.parquet")

# 显示数据
print(df['state'][100])