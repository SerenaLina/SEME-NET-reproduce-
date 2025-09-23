from Models import *
import torch.nn.functional as F
from model.transformer import VitEncoder

class MyModule(nn.Module):
    def __init__(self,
                 hsi_channels,
                 rgb_channels,
                 img_size
                 ):
        super(MyModule, self).__init__()
        self.space_channel = hsi_channels+rgb_channels
        self.speEdge = speEdge(hsi_channels = hsi_channels,rechannel=5) #5forharvard \ houston\ paviau，3 for wv3

        self.vit1 = VitEncoder(inchann=hsi_channels, head_dim=62, num_heads=1, outchann=hsi_channels)  # 62  1
        self.vit2 = VitEncoder(inchann=hsi_channels, head_dim=62, num_heads=2, outchann=hsi_channels)  # 62  2
        self.vit3 = VitEncoder(inchann=hsi_channels, head_dim=62, num_heads=4, outchann=hsi_channels)  # 62  4
        self.vit4 = VitEncoder(inchann=hsi_channels, head_dim=62, num_heads=8, outchann=hsi_channels)  # 62  8

        self.space_31 = DepthwiseSeparableConv(in_channels=self.space_channel, out_channels=hsi_channels,
                                               kernel_size=3)

        self.space1 = spawithAttention(channels = hsi_channels,out_channels = 2*hsi_channels)
        self.space2 = spawithAttention(channels = 2*hsi_channels,out_channels = hsi_channels)
        self.space3 = spawithAttention(channels=hsi_channels, out_channels=2 * hsi_channels)
        self.space4 = spawithAttention(channels=2 * hsi_channels, out_channels=hsi_channels)
        self.space5 = spawithAttention(channels=hsi_channels, out_channels=2 * hsi_channels)
        self.space6 = spawithAttention(channels=2 * hsi_channels, out_channels=hsi_channels)
        self.space7 = spawithAttention(channels=hsi_channels, out_channels=2 * hsi_channels)
        self.space8 = spawithAttention(channels=2 * hsi_channels, out_channels=hsi_channels)


        self.up = UpModle(channels = hsi_channels)
        self.egde1 = edgeConv(channels = rgb_channels)
        self.channelup1 = nn.Conv2d(in_channels=rgb_channels, out_channels=hsi_channels, kernel_size=3,
                                stride=1,
                                padding='same')
        self.egde2 = edgeConv(channels = rgb_channels)
        self.channelup2 = nn.Conv2d(in_channels=rgb_channels, out_channels=hsi_channels, kernel_size=3,
                                    stride=1,
                                    padding='same')
        self.egde3 = edgeConv(channels = rgb_channels)
        self.channelup3 = nn.Conv2d(in_channels=rgb_channels, out_channels=hsi_channels, kernel_size=3,
                                    stride=1,
                                    padding='same')
        self.egde4 = edgeConv(channels=rgb_channels)
        self.channelup4 = nn.Conv2d(in_channels=rgb_channels, out_channels=hsi_channels, kernel_size=3,
                                    stride=1,
                                    padding='same')

        self.out_conv = nn.Sequential(
            nn.Conv2d(in_channels=hsi_channels, out_channels=hsi_channels, kernel_size=3, stride=1,
                      padding='same'),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(in_channels=hsi_channels, out_channels=hsi_channels, kernel_size=3, stride=1,
                      padding='same')
            )


        self.densfuse1 = densfusion(channels = hsi_channels)
        self.densfuse2 = densfusion(channels= hsi_channels)
        self.densfuse3 = densfusion(channels=hsi_channels)
        self.densfuse4 = densfusion(channels=hsi_channels)

    def forward(self, x,y):
        # x--LR-HSI,y--HR-RGB
        x = self.up(x)
        speenhance = self.speEdge(x)

        spec = speenhance.permute(0, 2, 3, 1)
        spec1 = self.vit1(spec)
        spec2 = self.vit2(spec1)
        spec3 = self.vit3(spec2)
        spec4 = self.vit4(spec3)
        spec1 = spec1.permute(0, 3, 1, 2)
        spec2 = spec2.permute(0, 3, 1, 2)
        spec3 = spec3.permute(0, 3, 1, 2)
        spec4 = spec4.permute(0, 3, 1, 2)
        spacein = torch.cat((x, y), dim=1)
        spacein = self.space_31(spacein)
        x_edge1 = self.egde1(y)
        x_edge1 = self.channelup1(x_edge1)
        x_edge2 = self.egde2(y)
        x_edge2 = self.channelup2(x_edge2)
        x_edge3 = self.egde3(y)
        x_edge3 = self.channelup3(x_edge3)
        x_edge4 = self.egde4(y)
        x_edge4 = self.channelup4(x_edge4)

        x1 = self.space1(spacein)
        x1 = self.space2(x1)
        x1 = torch.add(x1, x_edge1)

        x2 = self.space3(x1)
        x2 = self.space4(x2)
        x2 = torch.add(x2, x_edge2)

        x3 = self.space5(x2)
        x3 = self.space6(x3)
        x3 = torch.add(x3, x_edge3)

        x4 = self.space7(x3)
        x4 = self.space8(x4)
        x4 = torch.add(x4, x_edge4)

        fuse1 = self.densfuse1(x,spec1,x1)
        fuse2 = self.densfuse2(fuse1, spec2, x2)
        fuse3 = self.densfuse3(fuse2, spec3, x3)
        fuse4 = self.densfuse4(fuse3, spec4, x4)
        fuse4 = self.out_conv(fuse4)

        return fuse4+x


class UpModle(nn.Module):
    def __init__(self, channels):
        super(UpModle, self).__init__()
        self.channels = channels

        self.convup32 = nn.Sequential(
            nn.ConvTranspose2d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2, padding=0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.ConvTranspose2d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2, padding=0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.ConvTranspose2d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2, padding=0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.ConvTranspose2d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2, padding=0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.ConvTranspose2d(in_channels=channels, out_channels=channels, kernel_size=2, stride=2, padding=0),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )

    def forward(self, inputs):
        convup = self.convup32(inputs)
        _, _ , H, W= inputs.size()
        upX_bicubic = F.interpolate(inputs, size=(H * 32, W * 32), mode='bicubic', align_corners=False)
        out = upX_bicubic + convup
        return out

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(DepthwiseSeparableConv, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, padding = 1,groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        return out