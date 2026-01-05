import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from torch.hub import load_state_dict_from_url


def _replace_first_conv_in_channels(model: nn.Module, in_channels: int):
    """
    Replace EfficientNet's first conv to accept different input channels.
    """
    # EfficientNet-B0 stem conv is typically: model.features[0][0]
    stem = model.features[0][0]
    if not isinstance(stem, nn.Conv2d):
        raise RuntimeError("Unexpected EfficientNet stem structure. Please check torchvision version.")

    if stem.in_channels == in_channels:
        return

    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=stem.out_channels,
        kernel_size=stem.kernel_size,
        stride=stem.stride,
        padding=stem.padding,
        dilation=stem.dilation,
        groups=stem.groups,
        bias=(stem.bias is not None),
        padding_mode=stem.padding_mode,
    )

    # If going from 3->1 or 1->3, you may want to initialize carefully.
    # Here: copy overlapping channels and average if needed.
    with torch.no_grad():
        if stem.weight.shape[1] == 3 and in_channels == 1:
            new_conv.weight.copy_(stem.weight.mean(dim=1, keepdim=True))
        elif stem.weight.shape[1] == 1 and in_channels == 3:
            new_conv.weight[:, :1].copy_(stem.weight)
            new_conv.weight[:, 1:2].copy_(stem.weight)
            new_conv.weight[:, 2:3].copy_(stem.weight)
        else:
            # Fallback: Kaiming init
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        if new_conv.bias is not None:
            nn.init.zeros_(new_conv.bias)

    model.features[0][0] = new_conv


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_ch, out_ch, 3, 1),
            ConvBNReLU(out_ch, out_ch, 3, 1),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        # Upsample x to skip spatial size
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class DecoderBlockNoSkip(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x, out_size_hw):
        x = F.interpolate(x, size=out_size_hw, mode="bilinear", align_corners=False)
        return self.conv(x)


class EfficientNetB0Encoder(nn.Module):
    """
    Torchvision EfficientNet-B0 encoder with UNet-friendly skip outputs.

    We tap intermediate feature maps at these indices (torchvision EfficientNet features):
      - idx 1: /2  (approx 16 ch)
      - idx 2: /4  (approx 24 ch)
      - idx 3: /8  (approx 40 ch)
      - idx 5: /16 (approx 112 ch)
      - idx 8: /32 (approx 1280 ch)  (bottleneck)
    """
    def __init__(self, pretrained: bool = True, in_channels: int = 3):
        super().__init__()
        
        # 1) Build backbone WITHOUT weights (so torchvision doesn't hash-check)
        self.backbone = efficientnet_b0(weights=None)

        # 2) Manually load weights with check_hash=False
        if pretrained:
            url = EfficientNet_B0_Weights.DEFAULT.url
            sd = load_state_dict_from_url(url, progress=True, check_hash=False)
            self.backbone.load_state_dict(sd, strict=True)

        if in_channels != 3:
            _replace_first_conv_in_channels(self.backbone, in_channels)

        self.features = self.backbone.features

        # Channel hints for the chosen taps (B0 default)
        self.out_channels = {
            "x1": 16,    # /2
            "x2": 24,    # /4
            "x3": 40,    # /8
            "x4": 112,   # /16
            "x5": 1280,  # /32
        }

    def forward(self, x):
        # Collect taps
        x1 = x2 = x3 = x4 = x5 = None

        for i, layer in enumerate(self.features):
            x = layer(x)
            if i == 1:
                x1 = x
            elif i == 2:
                x2 = x
            elif i == 3:
                x3 = x
            elif i == 5:
                x4 = x
            elif i == 8:
                x5 = x

        # Safety checks
        if any(v is None for v in [x1, x2, x3, x4, x5]):
            raise RuntimeError("Failed to collect EfficientNet skip features. Please check torchvision version.")

        return x1, x2, x3, x4, x5


class UNetEfficientNetB0(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        in_channels: int = 3,
        decoder_channels=(256, 128, 64, 32, 16),
    ):
        super().__init__()
        self.encoder = EfficientNetB0Encoder(pretrained=pretrained, in_channels=in_channels)

        ch = self.encoder.out_channels
        bottleneck_ch = ch["x5"]

        # Optional bottleneck refinement
        self.bottleneck = DoubleConv(bottleneck_ch, decoder_channels[0])

        # Decoder: /32->/16->/8->/4->/2 then /1 (no skip)
        self.dec4 = DecoderBlock(decoder_channels[0], ch["x4"], decoder_channels[1])  # -> /16
        self.dec3 = DecoderBlock(decoder_channels[1], ch["x3"], decoder_channels[2])  # -> /8
        self.dec2 = DecoderBlock(decoder_channels[2], ch["x2"], decoder_channels[3])  # -> /4
        self.dec1 = DecoderBlock(decoder_channels[3], ch["x1"], decoder_channels[4])  # -> /2

        self.dec0 = DecoderBlockNoSkip(decoder_channels[4], decoder_channels[4])       # -> /1

        self.head = nn.Conv2d(decoder_channels[4], num_classes, kernel_size=1)

    def forward(self, x):
        # Save original spatial size for final upsample
        out_hw = x.shape[-2], x.shape[-1]

        x1, x2, x3, x4, x5 = self.encoder(x)

        x = self.bottleneck(x5)
        x = self.dec4(x, x4)
        x = self.dec3(x, x3)
        x = self.dec2(x, x2)
        x = self.dec1(x, x1)
        x = self.dec0(x, out_hw)

        logits = self.head(x)

        # Match torchvision segmentation output format
        return {"out": logits}


def build_model(num_classes: int, pretrained: bool = True, **kwargs):
    """
    kwargs examples:
      - in_channels: int (default 3)
      - decoder_channels: tuple (default (256,128,64,32,16))
    """
    model = UNetEfficientNetB0(num_classes=num_classes, pretrained=pretrained, **kwargs)
    return model
