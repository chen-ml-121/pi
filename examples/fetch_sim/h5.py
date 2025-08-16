import h5py
import argparse

def print_h5_structure(item, indent=0):
    """
    递归打印HDF5文件的结构，带有缩进以显示层次关系
    
    参数:
        item: HDF5文件、组或数据集
        indent: 当前缩进级别
    """
    # 创建缩进字符串
    indent_str = '    ' * indent
    
    if isinstance(item, h5py.File):
        print(f"{indent_str}File: {item.filename}")
    elif isinstance(item, h5py.Group):
        print(f"{indent_str}Group: {item.name}")
    elif isinstance(item, h5py.Dataset):
        print(f"{indent_str}Dataset: {item.name}")
        print(f"{indent_str}    Shape: {item.shape}")
        print(f"{indent_str}    Dtype: {item.dtype}")
        return
    
    # 递归处理所有子项
    for key in item.keys():
        print(f"{indent_str}  Key: {key}")
        child = item[key]
        print_h5_structure(child, indent + 1)


argparser = argparse.ArgumentParser(description='Print the structure of an HDF5 file')
argparser.add_argument('--file_path', type=str, required=True,
                          help='Path to the HDF5 file')
args = argparser.parse_args()
file_path = args.file_path

# 打开HDF5文件并打印结构
with h5py.File(file_path, 'r') as f:
    print_h5_structure(f['traj_1'])