import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, hidden_units, dropout_rate):
        super(MLP, self).__init__()
        self.hidden_units1 = hidden_units * 2
        self.hidden_units2 = hidden_units
        self.dropout_rate = dropout_rate

        self.dense1 = nn.Linear(in_features=hidden_units, out_features=self.hidden_units1)
        self.dense2 = nn.Linear(in_features=self.hidden_units1, out_features=self.hidden_units2)

        self.drop1 = nn.Dropout(p=self.dropout_rate)
        self.drop2 = nn.Dropout(p=self.dropout_rate)

        self.relu = nn.ReLU()

    def forward(self, inputs):
        x = self.dense1(inputs)
        x = self.relu(x)
        x_d = self.drop1(x)

        x1 = self.dense2(x_d)
        x1 = self.relu(x1)
        x1_d = self.drop2(x1)

        return x1_d

class MMHA(nn.Module):
    def __init__(self, feature_band, dim_head, heads_num, outc):
        super(MMHA, self).__init__()
        self.dim_head = dim_head
        self.heads_num = heads_num
        self.outc = outc

        self.conv3d = nn.Conv3d(
            in_channels=1,
            out_channels=1,
            kernel_size=(feature_band,1, 1 ),
            stride=1,
            padding=0
        )

        self.fc1 = nn.Linear(self.outc, self.dim_head * self.heads_num)
        self.fc2 = nn.Linear(self.outc, self.dim_head * self.heads_num)
        self.fc3 = nn.Linear(self.outc, self.dim_head * self.heads_num)
        self.fc4 = nn.Linear(self.outc, self.dim_head * self.heads_num)


        self.mlp = MLP(hidden_units=self.outc, dropout_rate=0.1)
        self.fcout1 = nn.Linear(self.dim_head * self.heads_num, self.outc)
        self.fcout2 = nn.Linear(self.dim_head * self.heads_num, self.outc)

    def forward(self, feature):
        x = feature

        b, dim_h, dim_w, dim_c = x.size()
        feature = feature.permute(0, 3, 1, 2)
        feature = feature.unsqueeze(1)
        feature = self.conv3d(feature)
        feature = feature.squeeze().squeeze()
        feature1 = torch.where(feature > 0.5, 1, 0)
        feature2 = 1-feature1

        x1 = x * feature1.unsqueeze(-1)
        x2 = x * feature2.unsqueeze(-1)

        x = x.view(b, dim_h * dim_w, dim_c)
        x1 = x1.view(b, dim_h * dim_w, dim_c)
        x2 = x2.view(b, dim_h * dim_w, dim_c)

        q1_inp = self.fc1(x)
        k1_inp = self.fc2(x)
        v1_inp = self.fc3(x1)
        v2_inp = self.fc4(x2)

        q_1 = q1_inp.view(b, dim_h * dim_w, self.heads_num, self.dim_head).permute(0, 2, 1, 3)
        k_1 = k1_inp.view(b, dim_h * dim_w, self.heads_num, self.dim_head).permute(0, 2, 1, 3)
        v_1 = v1_inp.view(b, dim_h * dim_w, self.heads_num, self.dim_head).permute(0, 2, 1, 3)
        v_2 = v2_inp.view(b, dim_h * dim_w, self.heads_num, self.dim_head).permute(0, 2, 1, 3)

        q_1 = q_1.permute(0, 1, 3, 2)
        k_1 = k_1.permute(0, 1, 3, 2)
        v_1 = v_1.permute(0, 1, 3, 2)
        v_2 = v_2.permute(0, 1, 3, 2)

        q_1 = F.normalize(q_1, p=2, dim=-1)
        k_1 = F.normalize(k_1, p=2, dim=-1)
        q_1 = q_1.permute(0, 1, 3, 2)

        attn = torch.matmul(k_1, q_1)
        attn = F.softmax(attn, dim=-1)

        x_1 = torch.matmul(attn, v_1)
        x1 = x_1.permute(0, 1, 3, 2)
        x1 = x1.reshape(b, dim_h * dim_w, self.heads_num * self.dim_head)
        x1 = self.fcout1(x1).reshape(b, dim_h, dim_w, dim_c)

        x_2 = torch.matmul(attn, v_2)
        x2 = x_2.permute(0, 1, 3, 2)
        x2 = x2.reshape(b, dim_h * dim_w, self.heads_num * self.dim_head)
        x2 = self.fcout2(x2).reshape(b, dim_h, dim_w, dim_c)
        out = x1+x2

        return out


class VitEncoder(nn.Module):
    def __init__(self, inchann, head_dim, num_heads, outchann):
        super(VitEncoder, self).__init__()
        self.head_dim = head_dim
        self.num_heads = num_heads
        self.outchann = outchann

        self.layernorm1 = nn.LayerNorm(normalized_shape = inchann)
        self.MHA = MMHA(feature_band = inchann ,dim_head=self.head_dim, heads_num=self.num_heads, outc=self.outchann)
        self.layernorm4 = nn.LayerNorm(normalized_shape = inchann)
        self.mlp = MLP(hidden_units=self.outchann, dropout_rate=0.1)

    def forward(self, feature):
        feature = self.layernorm1(feature)
        x2 = self.MHA(feature)
        x3 = x2 + feature
        x4 = self.layernorm4(x3)
        out = self.mlp(x4)
        out = x3 + out
        return out
