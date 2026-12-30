from PIL import Image, ImageOps
from torchvision.transforms import functional as TF

original=TF.pad
def pad(img,padding,fill=0,padding_mode="constant"):
    if (isinstance(img,Image.Image) and img.mode=="RGB" and
        padding_mode=="constant" and fill==0 and isinstance(padding,tuple)
        and len(padding)==4 and all(isinstance(n,int) and n>=0 for n in padding)):
        return ImageOps.expand(img,border=padding,fill=(0,0,0))
    return original(img,padding,fill,padding_mode)
TF.pad=pad
