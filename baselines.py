import torch
import torch.nn as nn
import torch.nn.functional as F

class LiteFusionCNN(nn.Module):
    def __init__(self, hsi_channels=46, rgb_channels=3, width=64):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(hsi_channels+rgb_channels,width,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(width,width,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(width,hsi_channels,3,padding=1))
    def forward(self, lr,rgb):
        up=F.interpolate(lr,size=rgb.shape[-2:],mode='bicubic',align_corners=False)
        return torch.clamp(up+self.net(torch.cat([up,rgb],1)),0,1)

def bicubic(lr,rgb): return F.interpolate(lr,size=rgb.shape[-2:],mode='bicubic',align_corners=False)

def pca_injection(lr,rgb):
    up=F.interpolate(lr,size=rgb.shape[-2:],mode='bicubic',align_corners=False)
    # Gram-Schmidt/PCA-like component substitution: inject MSI detail along
    # the dominant spectral direction estimated from the upsampled HSI.
    b,c,h,w=up.shape; z=up.permute(0,2,3,1).reshape(b,-1,c)
    zc=z-z.mean(1,keepdim=True); cov=torch.bmm(zc.transpose(1,2),zc)/max(z.shape[1]-1,1)
    val,vec=torch.linalg.eigh(cov); direction=vec[:,:,-1].unsqueeze(1)
    lum=rgb.mean(1,keepdim=True); detail=lum-F.avg_pool2d(lum,5,1,2)
    detail=detail/(detail.flatten(2).std(2,keepdim=True).unsqueeze(-1)+1e-6)
    pc_std=torch.sqrt(val[:,-1].clamp_min(1e-8)).view(b,1,1,1)
    spectral_direction=direction.squeeze(1).unsqueeze(-1).unsqueeze(-1)
    return torch.clamp(up+detail*pc_std*spectral_direction,0,1)
