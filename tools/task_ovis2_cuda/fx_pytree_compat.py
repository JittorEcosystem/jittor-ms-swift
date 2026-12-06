"""Use the independent runtime's pure-Python PyTreeSpec implementation."""
import os
from pathlib import Path
import sys
from types import ModuleType
import torch
import torch.fx

name = "torch.fx._pytree"
if not hasattr(torch.fx, "_pytree"):
    p = Path(os.environ["OVIS_FX_PYTREE_SOURCE"])
    s = p.read_text()
    s = s.replace("import torch.return_types", "import torch")
    s = s.replace("import PyTree, tree_flatten, TreeSpec", "import tree_flatten, TreeSpec\nPyTree = Any")
    s = s.replace("torch.return_types.all_return_types", 'getattr(getattr(torch, "return_types", None), "all_return_types", ())')
    module = ModuleType(name)
    module.__file__ = str(p)
    exec(compile(s, str(p), "exec"), module.__dict__)
    sys.modules[name] = module
    torch.fx._pytree = module
