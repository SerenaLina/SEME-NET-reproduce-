import torch
import torch.nn as nn
import cv2 as cv
import numpy as np
import torch.nn.functional as F
import gc


class spacialmodel(nn.Module):
    def __init__(self, in_channels,out_channels):
        super(spacialmodel, self).__init__()

        self.SFSPM = SFSPM(channels = in_channels,outchanels=out_channels)
    def mode2(self,x):
        x_s1 = self.SFSPM(x)
        return x_s1

    def forward(self, x):
        out = self.mode2(x)
        return out

class spawithAttention(nn.Module):
    def __init__(self, channels, out_channels, kernel_size=3, strides=1, padding=1):
        super(spawithAttention, self).__init__()

        self.midchannel = channels * 2
        self.channels = channels
        self.outchannels =out_channels

        self.conv_layer1 = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size, stride=strides, padding=padding),
            nn.Conv2d(self.channels, self.channels, 1, stride=strides),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv_layer3 = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size, stride=strides, padding=padding),
            nn.Conv2d(self.channels, self.channels, 1, stride=strides),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv_layer5 = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size, stride=strides, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )
        self.conv1_1 = nn.Sequential(
            nn.Conv2d(self.channels, 1, 1, stride=strides),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv_layer3D = nn.Conv3d(
            in_channels=1,
            out_channels=1,
            kernel_size=(self.channels, 1, 1),
            stride=1,
            padding=0,
            bias=True
        )
        self.SA1 = SpatialAttention()
        self.SA2 = SpatialAttention()
        self.avg_pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.sigmoid = nn.Sigmoid()
        self.conv1u2 = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2)
        self.conv2u2 = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2)

        self.conv10 = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.conv_out = nn.Conv2d(self.channels, self.outchannels, kernel_size=1, stride=1, padding='same')

    def GLSA(self,X):
        avg = torch.mean(X, dim=1, keepdim=True)
        max, _ = torch.max(X, dim=1, keepdim=True)
        avg_local = self.conv1u2(self.avg_pool(avg))
        max_local = self.conv2u2(self.avg_pool(max))
        glob = self.sigmoid(self.conv1_1(X))

        local = self.conv10(torch.cat([avg_local, max_local],dim=1))
        local = self.sigmoid(local)
        x1 = X*local
        x2 = X*glob
        out = x1+x2
        return out
    def forward(self, input):
        _, height, width, channel = input.shape
        mapnum = 0

        while mapnum == 0:

            vec_norm = torch.unsqueeze(input, dim=1)
            cos = self.conv_layer3D(vec_norm)
            mapo = cos.squeeze(1).squeeze(1)
            map_d = 1 - mapo
            map = mapo.unsqueeze(1)
            map_d = map_d.unsqueeze(1)
            mapnum = 1

        input_1 = map * input
        input_2 = map_d * input
        f1 = self.conv_layer1(input_1)+input_1
        f2 = self.conv_layer3(input_2)+input_2
        wight1 = self.SA1(input_1)
        wight2 = self.SA1(input_2)
        g1 = f1 * wight1
        g2 = f2 * wight2
        G = self.conv_layer5(g1+g2)
        out_glsa = self.GLSA(input)
        out = out_glsa+G
        out = self.conv_out(out)
        return out

class SFSPM(nn.Module):
    def __init__(self, channels, outchanels, kernel_size=3, strides=1, padding=1):
        super(SFSPM, self).__init__()

        self.midchannel = channels * 2
        self.channels = channels

        self.conv_layer1 = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size, stride=strides, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv_layer3 = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, kernel_size, stride=strides, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv_layer5 = nn.Sequential(
            nn.Conv2d(self.midchannel, self.channels, kernel_size, stride=strides, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv_layer7 = nn.Sequential(
            nn.Conv2d(self.midchannel, self.channels, kernel_size, stride=strides, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv_layer9 = nn.Sequential(
            nn.Conv2d(self.midchannel, outchanels, kernel_size, stride=strides, padding=padding),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.conv_layer3D = nn.Conv3d(
            in_channels=1,
            out_channels=1,
            kernel_size=(self.channels, 1, 1),
            stride=1,
            padding=0,
            bias=True
        )

    def forward(self, input):
        _, height, width, channel = input.shape
        mapnum = 0

        while mapnum == 0:
            vec_norm = torch.unsqueeze(input, dim=1)
            cos = self.conv_layer3D(vec_norm)
            mapo = cos.squeeze(1).squeeze(1)
            map_d = 1 - mapo
            map = mapo.unsqueeze(1)
            map_d = map_d.unsqueeze(1)
            mapnum = 1

        input_1 = map * input
        input_2 = map_d * input

        f1 = self.conv_layer1(input_1)
        f2 = self.conv_layer3(input_2)
        f_12 = torch.cat([f1, input_2], dim=1)
        f_21 = torch.cat([f2, input_1], dim=1)
        out1 = self.conv_layer5(f_12)
        out2 = self.conv_layer7(f_21)
        out = torch.cat([out1, out2], dim=1)
        out = self.conv_layer9(out)
        return out


class edgeConv(nn.Module):
    def __init__(self, channels):
        super(edgeConv, self).__init__()
        self.channels = channels
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=channels*2, out_channels=channels, kernel_size=1, stride=1,
                      padding='same'),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        self.deep_conv = nn.Conv2d(in_channels=channels, out_channels=1, kernel_size=1)


    def forward(self, input):
        batch,band,H,W = input.shape
        input1 = input
        input_mean =self.deep_conv(input)
        with torch.no_grad():
            input_mean = input_mean.permute(0, 2, 3, 1)
            input_mean = input_mean.cpu()
            input_mean = input_mean*255
            input_mean = input_mean.detach().numpy() .astype(np.uint8)
            batch_edge = []
            for i in range(batch):
                batch_in = input_mean[i,:,:,:]
                equ = cv.equalizeHist(batch_in)
                mean_value = np.mean(equ)
                threshold1 = 0.8 * mean_value
                threshold2 = 1.2 * threshold1
                edge1 = cv.Canny(equ, threshold1, threshold2)
                x = cv.Sobel(equ, cv.CV_16S, 1, 0)
                y = cv.Sobel(equ, cv.CV_16S, 0, 1)
                absX = cv.convertScaleAbs(x)
                absY = cv.convertScaleAbs(y)
                edge2 = cv.addWeighted(absX, 0.5, absY, 0.5, 0)

                edge = (edge1 + edge2)/255

                batch_edge.append(edge)
        batch_edge = np.array(batch_edge)
        device = torch.device("cuda:0")
        batch_edge = torch.tensor(batch_edge).float()
        batch_edge = batch_edge.to(device)
        batch_edge = batch_edge.unsqueeze(1)
        batch_edge = batch_edge.expand(batch,band,H,W)

        text_feture = input1 - batch_edge
        text_feture_1 = (text_feture-torch.min(text_feture))/(torch.max(text_feture)-torch.min(text_feture))

        edge_feture = input1 + batch_edge
        edge_feture_1 = (edge_feture - torch.min(edge_feture)) / (torch.max(edge_feture) - torch.min(edge_feture))

        w = torch.cat([text_feture_1, edge_feture_1], dim=1)
        out = self.conv(w)
        return out

class speEdge(nn.Module):
    def __init__(self, hsi_channels,rechannel):
        super(speEdge, self).__init__()
        self.d = rechannel

        self.pointwise1 = nn.Sequential(
            nn.Conv2d(self.d * 2, self.d* 2, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Conv2d(self.d * 2, self.d, kernel_size=1, stride=1, padding=0, bias=False)
        )
        self.pointwise2 = nn.Sequential(
            nn.Conv2d(self.d * 2, self.d* 2, kernel_size=1, stride=1, padding=0, bias=False),
            nn.Conv2d(self.d * 2, self.d, kernel_size=1, stride=1, padding=0, bias=False)
        )
        self.chd = nn.Conv2d(in_channels=hsi_channels + 2 * self.d, out_channels=hsi_channels, kernel_size=1,
                             stride=1,
                             padding='same')

    def forward(self, input):
        a = input[:,:self.d,:,:]
        c = input[:, -self.d:, :, :]

        am = torch.flip(a, dims=[1])
        cm = torch.flip(c, dims=[1])
        am_c = self.pointwise1(torch.cat([a,am],dim=1))+am
        cm_c = self.pointwise2(torch.cat([c,cm],dim=1))+cm
        out = torch.cat([am_c, input ,cm_c],dim=1)
        out = self.chd(out)
        return out


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class densfusion(nn.Module):
    def __init__(self, channels):
        super(densfusion, self).__init__()
        self.channels = channels

        self.conv_shall = nn.Sequential(
            nn.Conv2d(in_channels=self.channels, out_channels=self.channels, kernel_size=3, stride=1,
                      padding='same'),

        )
        self.conv_shall1 = nn.Sequential(
            nn.Conv2d(in_channels=self.channels, out_channels=self.channels, kernel_size=3, stride=1,
                      padding='same'),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        self.conv_deep = nn.Sequential(
            nn.Conv2d(in_channels=self.channels , out_channels=self.channels, kernel_size=3, stride=1,
                      padding='same')
        )
        self.conv_deep1 = nn.Sequential(
            nn.Conv2d(in_channels=self.channels, out_channels=self.channels, kernel_size=3, stride=1,
                      padding='same'),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        self.conv_mid = nn.Sequential(
            nn.Conv2d(in_channels=self.channels, out_channels=self.channels, kernel_size=3, stride=1,
                      padding='same'),
            nn.LeakyReLU(negative_slope=0.2, inplace=True)
        )
        self.SA1 = SpatialAttention()
        self.SA2 = SpatialAttention()
        self.CA1 = ChannelAttention(in_planes=self.channels,ratio=2)
        self.CA2 = ChannelAttention(in_planes=self.channels,ratio=2)
    def attention(self,x):

        x1 = self.conv_shall(x)
        x1 = self.conv_shall1(x1)
        x2 = self.conv_deep(x1)
        x2 = self.conv_deep1(x2)
        x_SA1 = self.SA1(x1)
        x_SA2 = self.SA2(x2)
        x_CA1 = self.CA1(x1)
        x_CA2 = self.CA2(x2)
        SA_wight = x_SA1+x_SA2
        CA_wight = x_CA1+x_CA2
        return SA_wight,CA_wight

    def forward(self, f,spa,spe):

        f_sa , f_ca = self.attention(f)
        midf = self.conv_mid(spa+spe)
        out = midf*f_ca
        out = out * f_sa

        return out

