import torch.distributed as dist
from swift.utils import io_utils


def gather_rows(local_rows):
    rank_rows = [None] * dist.get_world_size()
    dist.all_gather_object(rank_rows, local_rows)
    return [row for rows in rank_rows for row in rows]


io_utils.gather_object = gather_rows
from swift.pipelines import infer_main

infer_main()
