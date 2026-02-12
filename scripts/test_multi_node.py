import os
import jax

def main():
    # 1. 首先初始化分布式（最重要！）
    coordinator_address = os.environ.get("JAX_COORDINATOR_ADDRESS")
    num_processes = int(os.environ.get("JAX_PROCESS_COUNT", 1))
    process_id = int(os.environ.get("JAX_PROCESS_INDEX", 0))
    
    if num_processes > 1:
        jax.distributed.initialize(
            coordinator_address=coordinator_address,
            num_processes=num_processes,
            process_id=process_id,
        )
    
    # 2. 初始化之后，jax.process_index() 才能正确返回
    print(f"Process {jax.process_index()} / {jax.process_count()}")
    
    # 3. 现在可以正确判断主节点
    if jax.process_index() == 0:
        print("这是主节点")
    else:
        print(f"这是工作节点 {jax.process_index()}")

main()