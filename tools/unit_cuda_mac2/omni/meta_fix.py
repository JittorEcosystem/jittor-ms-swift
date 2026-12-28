def install():
    from jittor.compat.torch.installers.nn import module_methods as m
    old=m._module_to_conversion
    def convert(ds,dev,copy,v):
        if dev is None and ds=='float32' and getattr(v,'_jittor_torch_meta',False):
            dev='meta'
        return old(ds,dev,copy,v)
    m._module_to_conversion=convert
