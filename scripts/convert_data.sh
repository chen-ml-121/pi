#!/bin/bash

# source ./.venv/bin/activate

# base_dir="/data/vla_dataset/mshab_data/data/scene_datasets/replica_cad_dataset/rearrange-dataset/"

# # Define all task directories
# task_dirs=(
#     "prepare_groceries/pick"
#     # "prepare_groceries/place"
#     # "tidy_house/pick"
#     # "tidy_house/place"
#     # "set_table/close"
#     # "set_table/pick"
#     # "set_table/place"
#     # "set_table/open"
# )

# # Process each directory
# for task_dir in "${task_dirs[@]}"; do
#     full_dir="${base_dir}${task_dir}"
#     echo "Processing directory: $full_dir"
    
#     # Use the task_dir directly as repo_id (e.g., "tidy_house_pick")
#     repo_id=$(echo "$task_dir" | sed 's#^/##; s#/#_#g')
#     echo "Using repo_id: $repo_id"
    
#     # Process each .h5 file in the directory
#     for h5_file in "$full_dir"/*.h5; do
#         if [[ -f "$h5_file" ]]; then
#             echo "Processing file: $h5_file with repo_id: $repo_id"
            
#             uv run examples/fetch_sim/convert_fetch_data_to_lerobot.py \
#                 --dataset_file "$h5_file" \
#                 --repo_id "$repo_id"
            
#             if [[ $? -eq 0 ]]; then
#                 echo "Successfully processed: $h5_file"
#             else
#                 echo "Failed to process: $h5_file"
#             fi
#         fi
#     done
# done

python examples/fetch_sim/convert_fetch_data_to_lerobot.py \
    --dataset_file "/home/hairuo/mobile_benchmark/mshab_exps/gen_data_save_trajectories/prepare_groceries/pick/train/024_bowl/20250512_175040.h5" \
    --repo_id "prepare_groceries_pick/pick_bowl"