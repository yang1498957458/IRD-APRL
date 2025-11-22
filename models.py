import torch
import torch.nn.functional as F
import torch.nn as nn



def init_normalization(channels, type="bn", affine=True, one_d=False):
    assert type in ["bn", "ln", "in", "none", None]
    if type == "bn":
        if one_d:
            return nn.BatchNorm1d(channels, affine=affine)
        else:
            return nn.BatchNorm2d(channels, affine=affine)
    elif type == "ln":
        if one_d:
            return nn.LayerNorm(channels, elementwise_affine=affine)
        else:
            return nn.GroupNorm(1, channels, affine=affine)
    elif type == "in":
        return nn.GroupNorm(channels, channels, affine=affine)
    elif type == "none" or type is None:
        return nn.Identity()


class ResidualBlock(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 norm_type="bn"):
        super().__init__()
        self.block = nn.Sequential(
            Conv2dSame(in_channels, out_channels, 3),
            nn.ReLU(),
            init_normalization(out_channels, norm_type),
            Conv2dSame(out_channels, out_channels, 3),
            init_normalization(out_channels, norm_type),
        )

    def forward(self, x):
        residual = x
        out = self.block(x)
        out += residual
        out = F.relu(out)
        return out


class Conv2dSame(torch.nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 bias=True,
                 stride=1):
        super().__init__()
        ka = kernel_size // 2
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(in_channels, out_channels, 3, bias=bias,
                            stride=stride, padding=ka)
        )

    def forward(self, x):
        return self.net(x)

class TransitionModel(nn.Module):
    def __init__(self,
                 channels,
                 action_dim,
                 blocks=3,
                 hidden_size=256,
                 pixels=36,                 
                 norm_type='bn'):
        super().__init__()
        self.hidden_size = hidden_size
        layers = [Conv2dSame(channels+action_dim, hidden_size, 3),
                  nn.ReLU(),
                  init_normalization(hidden_size, norm_type)]
        for _ in range(blocks):
            layers.append(ResidualBlock(hidden_size,
                                        hidden_size,
                                        norm_type))
        layers.extend([Conv2dSame(hidden_size, channels, 3)])

        self.action_embedding = nn.Embedding(action_dim, pixels*action_dim)

        self.network = nn.Sequential(*layers)
        self.train()

    def forward(self, x, action):
        stacked_image = torch.cat([x,action], dim=-1)
        stacked_image = stacked_image.unsqueeze(2).unsqueeze(3)  # 扩展为 [512, 39206, 1, 1]
        next_state = self.network(stacked_image)
        next_state = F.relu(next_state)
        return next_state.squeeze()


if __name__ == '__main__':
    input = torch.randn(512,39200)
    act = torch.randn(512,6)
    s2att = TransitionModel(channels=39200,
                action_dim=6)
    output = s2att(input,act)
    print(output.shape)
