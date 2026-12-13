import torch.nn as nn


class ConvExpert(nn.Module):
    

    def __init__(self, in_channels, out_channels=None, hidden_channels=None, num_layers=3, residual=False):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or in_channels
        layers = []
        ch = in_channels
        for i in range(num_layers):
            last = i == num_layers - 1
            nxt = out_channels if last else hidden_channels
            layers += [nn.Conv2d(ch, nxt, kernel_size=3, padding=1, bias=False), nn.BatchNorm2d(nxt)]
            if not (last and residual):
                layers.append(nn.ReLU(inplace=True))
            ch = nxt
        self.body = nn.Sequential(*layers)
        if residual:
            last_bn = [m for m in self.body if isinstance(m, nn.BatchNorm2d)][-1]
            nn.init.zeros_(last_bn.weight)
            nn.init.zeros_(last_bn.bias)

    def forward(self, x):
        return self.body(x)
