import h5py

file_path = '/data/vla_dataset/mshab_data/data/scene_datasets/replica_cad_dataset/rearrange-dataset/prepare_groceries/pick/004_sugar_box.h5'
with h5py.File(file_path, 'r') as f:
    print("Keys in the file:", list(f.keys()))
    
    for key in f.keys():
        print(f"\nKey: {key}")
        dataset = f[key]
        print("Shape:", dataset['obs']['sensor_data']['fetch_head']['rgb'])
