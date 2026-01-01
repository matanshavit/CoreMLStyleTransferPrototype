#!/usr/bin/env python3
"""
Convert PyTorch Fast Neural Style model to CoreML format.

Usage:
    pip install coremltools torch torchvision pillow
    python convert_model.py
"""

import torch
import torch.nn as nn
import coremltools as ct
from pathlib import Path
import urllib.request
import os

# TransformerNet architecture from pytorch/examples/fast_neural_style
class TransformerNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Initial convolution layers
        self.conv1 = ConvLayer(3, 32, kernel_size=9, stride=1)
        self.in1 = nn.InstanceNorm2d(32, affine=True)
        self.conv2 = ConvLayer(32, 64, kernel_size=3, stride=2)
        self.in2 = nn.InstanceNorm2d(64, affine=True)
        self.conv3 = ConvLayer(64, 128, kernel_size=3, stride=2)
        self.in3 = nn.InstanceNorm2d(128, affine=True)
        # Residual layers
        self.res1 = ResidualBlock(128)
        self.res2 = ResidualBlock(128)
        self.res3 = ResidualBlock(128)
        self.res4 = ResidualBlock(128)
        self.res5 = ResidualBlock(128)
        # Upsampling Layers
        self.deconv1 = UpsampleConvLayer(128, 64, kernel_size=3, stride=1, upsample=2)
        self.in4 = nn.InstanceNorm2d(64, affine=True)
        self.deconv2 = UpsampleConvLayer(64, 32, kernel_size=3, stride=1, upsample=2)
        self.in5 = nn.InstanceNorm2d(32, affine=True)
        self.deconv3 = ConvLayer(32, 3, kernel_size=9, stride=1)
        # Non-linearities
        self.relu = nn.ReLU()

    def forward(self, x):
        y = self.relu(self.in1(self.conv1(x)))
        y = self.relu(self.in2(self.conv2(y)))
        y = self.relu(self.in3(self.conv3(y)))
        y = self.res1(y)
        y = self.res2(y)
        y = self.res3(y)
        y = self.res4(y)
        y = self.res5(y)
        y = self.relu(self.in4(self.deconv1(y)))
        y = self.relu(self.in5(self.deconv2(y)))
        y = self.deconv3(y)
        return y


class ConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride):
        super().__init__()
        reflection_padding = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        out = self.reflection_pad(x)
        out = self.conv2d(out)
        return out


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in1 = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = ConvLayer(channels, channels, kernel_size=3, stride=1)
        self.in2 = nn.InstanceNorm2d(channels, affine=True)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.in1(self.conv1(x)))
        out = self.in2(self.conv2(out))
        out = out + residual
        return out


class UpsampleConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, upsample=None):
        super().__init__()
        self.upsample = upsample
        reflection_padding = kernel_size // 2
        self.reflection_pad = nn.ReflectionPad2d(reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)

    def forward(self, x):
        x_in = x
        if self.upsample:
            x_in = nn.functional.interpolate(x_in, mode='nearest', scale_factor=self.upsample)
        out = self.reflection_pad(x_in)
        out = self.conv2d(out)
        return out


def download_model(style_name: str, output_dir: Path) -> Path:
    """Download pre-trained model from PyTorch examples."""
    url = f"https://web.eecs.umich.edu/~justlute/files/saved_models/{style_name}.pth"
    output_path = output_dir / f"{style_name}.pth"

    if output_path.exists():
        print(f"Model already exists: {output_path}")
        return output_path

    print(f"Downloading {style_name} model...")
    urllib.request.urlretrieve(url, output_path)
    print(f"Downloaded to: {output_path}")
    return output_path


def convert_to_coreml(model_path: Path, output_path: Path, input_size: int = 512):
    """Convert PyTorch model to CoreML format."""
    print(f"Loading PyTorch model from {model_path}...")

    # Load model
    model = TransformerNet()
    state_dict = torch.load(model_path, map_location='cpu', weights_only=True)

    # Filter out running stats from old PyTorch checkpoints (pre-0.4.0)
    # InstanceNorm2d no longer tracks running stats by default
    keys_to_remove = [k for k in state_dict.keys() if 'running_mean' in k or 'running_var' in k]
    for key in keys_to_remove:
        del state_dict[key]
        print(f"  Removed legacy key: {key}")

    model.load_state_dict(state_dict)
    model.eval()

    # Trace model
    print(f"Tracing model with input size {input_size}x{input_size}...")
    example_input = torch.rand(1, 3, input_size, input_size)
    traced_model = torch.jit.trace(model, example_input)

    # Convert to CoreML
    print("Converting to CoreML...")

    # Define input as image type
    image_input = ct.ImageType(
        name="inputImage",
        shape=(1, 3, input_size, input_size),
        color_layout=ct.colorlayout.RGB,
        scale=1.0,  # Model expects [0, 255] range
    )

    coreml_model = ct.convert(
        traced_model,
        inputs=[image_input],
        outputs=[ct.TensorType(name="outputImage")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS12,
    )

    # Add metadata
    coreml_model.author = "Fast Neural Style (Johnson et al.)"
    coreml_model.short_description = "Real-time style transfer using perceptual losses"
    coreml_model.version = "1.0"

    # Save
    print(f"Saving CoreML model to {output_path}...")
    coreml_model.save(str(output_path))
    print("Done!")

    return coreml_model


def main():
    script_dir = Path(__file__).parent
    models_dir = script_dir.parent / "CoreMLStyleTransferPrototype" / "Models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Available styles: candy, mosaic, rain_princess, udnie
    style = "candy"

    # Download PyTorch model
    pth_path = download_model(style, script_dir)

    # Convert to CoreML
    mlpackage_path = models_dir / f"{style}.mlpackage"
    convert_to_coreml(pth_path, mlpackage_path)

    print(f"\nCoreML model saved to: {mlpackage_path}")
    print("Add this model to your Xcode project.")


if __name__ == "__main__":
    main()
