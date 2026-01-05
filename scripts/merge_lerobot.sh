# 进入存放数据集的父目录
cd /robby/share/robbyvla/zhihuan/data/flexiv/lerobot/flexiv/

# 自动获取所有子目录名称并生成 repo_ids 列表
REPO_IDS=$(ls -d */ | sed 's/\///g' | awk '{printf "'\''flexiv/%s'\'', ", $1}' | sed 's/, $//')

# 执行合并命令
lerobot-edit-dataset \
    --repo_id flexiv/merged_0102 \
    --operation.type merge \
    --operation.repo_ids "[$REPO_IDS]"