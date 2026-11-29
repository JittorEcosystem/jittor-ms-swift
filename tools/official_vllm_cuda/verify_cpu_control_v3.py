import multiprocessing
import socket

def run(rank, port):
    import torch
    import torch.distributed as dist
    from vllm.distributed.parallel_state import in_the_same_node_as
    from vllm_cpu_control_v3 import install

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{port}",
                            rank=rank, world_size=2)
    install()
    host = dist.new_group([0, 1], backend="gloo")
    assert dist.get_backend(host) == "gloo"
    assert in_the_same_node_as(host, 0) == [True, True]
    slots = [None, None]
    dist.all_gather_object(slots, {"rank": rank}, group=host)
    assert slots == [{"rank": 0}, {"rank": 1}], slots
    from torch.distributed.distributed_c10d import _world
    assert host in _world.pg_map
    assert dist.get_group_rank(host, rank) == rank
    token = torch.tensor([42 if rank == 0 else -1], device="cpu")
    dist.broadcast(token, src=0, group=host)
    assert token.item() == 42
    device = torch.tensor([rank + 1], device=f"cuda:{rank}")
    dist.all_reduce(device)
    assert device.item() == 3
    print(f"VLLM_CPU_CONTROL_PASS rank={rank} cuda={device.device}", flush=True)
    dist.destroy_process_group(host)
    dist.destroy_process_group()

if __name__ == "__main__":
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    ctx = multiprocessing.get_context("spawn")
    children = [ctx.Process(target=run, args=(rank, port)) for rank in range(2)]
    for child in children:
        child.start()
    for child in children:
        child.join(180)
    failed = [child.exitcode for child in children if child.exitcode != 0]
    for child in children:
        if child.is_alive():
            child.terminate()
            child.join()
    assert not failed, failed
