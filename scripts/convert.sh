#!/bin/bash

source ./.venv/bin/activate

dataset_dir="/data/vla_dataset/mshab_data/data/scene_datasets/replica_cad_dataset/rearrange-dataset/prepare_groceries/pick"

for h5_file in "$dataset_dir"/*.h5; do
    if [[ -f "$h5_file" ]]; then
        echo "Processing file: $h5_file"
        
        uv run examples/fetch_sim/convert_fetch_data_to_lerobot.py \
            --dataset_file "$h5_file"
        
        if [[ $? -eq 0 ]]; then
            echo "Successfully processed: $h5_file"
        else
            echo "Failed to process: $h5_file"
        fi
    else
        echo "No .h5 files found in directory: $dataset_dir"
    fi
done

deactivate