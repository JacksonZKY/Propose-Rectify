import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class SRMFilter(nn.Module):
    """SRM high-pass filter."""
    def __init__(self, in_channels=3):
        super().__init__()

        self.in_channels = in_channels
        self.conv = nn.Conv2d(in_channels, 3, kernel_size=5, padding=2)

        kernels = self._get_srm_kernels()
        self.conv.weight.data = torch.from_numpy(kernels).to(self.conv.weight.dtype).to(self.conv.weight.device)
        self.conv.weight.requires_grad = False
        if self.conv.bias is not None:
            self.conv.bias.data.zero_()
            self.conv.bias.requires_grad = False


    def _get_srm_kernels(self):

        srm_kernels = [

            np.array([[0, 0, 0, 0, 0],
                     [0, -1, 2, -1, 0],
                     [0, 2, -4, 2, 0],
                     [0, -1, 2, -1, 0],
                     [0, 0, 0, 0, 0]]),

            np.array([[-1, 2, -2, 2, -1],
                     [2, -6, 8, -6, 2],
                     [-2, 8, -12, 8, -2],
                     [2, -6, 8, -6, 2],
                     [-1, 2, -2, 2, -1]]),

            np.array([[0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0],
                     [0, 1, -2, 1, 0],
                     [0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0]]),
        ]
        kernels = np.stack(srm_kernels)

        kernels = np.expand_dims(kernels, 1)
        kernels_multi = np.repeat(kernels, self.in_channels, axis=1)
        return kernels_multi

    def forward(self, x):
        with torch.no_grad():
            w = self.conv.weight.to(device=x.device, dtype=x.dtype)
            b = self.conv.bias.to(device=x.device, dtype=x.dtype) if self.conv.bias is not None else None
            out = F.conv2d(x, w, b, padding=2)
        return out


class SobelFilter(nn.Module):
    """Sobel edge filter."""
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels


        self.sobel_x, self.sobel_y = self._get_sobel_filters()

    def _get_sobel_filters(self):
        filter_x = np.array([
            [1, 0, -1],
            [2, 0, -2],
            [1, 0, -1],
        ]).astype(np.float32)
        filter_y = np.array([
            [1, 2, 1],
            [0, 0, 0],
            [-1, -2, -1],
        ]).astype(np.float32)

        filter_x = filter_x.reshape((1, 1, 3, 3))
        filter_x = np.repeat(filter_x, self.in_channels, axis=1)
        filter_x = np.repeat(filter_x, self.out_channels, axis=0)

        filter_y = filter_y.reshape((1, 1, 3, 3))
        filter_y = np.repeat(filter_y, self.in_channels, axis=1)
        filter_y = np.repeat(filter_y, self.out_channels, axis=0)

        filter_x = torch.from_numpy(filter_x)
        filter_y = torch.from_numpy(filter_y)
        filter_x = nn.Parameter(filter_x, requires_grad=False)
        filter_y = nn.Parameter(filter_y, requires_grad=False)

        conv_x = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        conv_x.weight = filter_x
        conv_y = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        conv_y.weight = filter_y

        sobel_x = nn.Sequential(conv_x, nn.BatchNorm2d(self.out_channels))
        sobel_y = nn.Sequential(conv_y, nn.BatchNorm2d(self.out_channels))

        return sobel_x, sobel_y

    def forward(self, x):
        target_dtype = self.sobel_x[0].weight.dtype
        target_device = self.sobel_x[0].weight.device
        x_in = x.to(device=target_device, dtype=target_dtype)
        g_x = self.sobel_x(x_in)
        g_y = self.sobel_y(x_in)
        g = torch.sqrt(torch.pow(g_x, 2) + torch.pow(g_y, 2) + 1e-12)
        return (torch.sigmoid(g) * x_in).to(dtype=x.dtype)


class BayarConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1, padding=2):
        super(BayarConv2d, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding


        self.register_buffer('minus1', torch.ones(self.out_channels, self.in_channels, 1) * -1.000)

        self.kernel = nn.Parameter(torch.rand(self.out_channels, self.in_channels, kernel_size ** 2 - 1),
                                   requires_grad=True)

        self.final_kernel = nn.Parameter(torch.zeros(self.out_channels, self.in_channels, kernel_size, kernel_size),
                                   requires_grad=False)
        with torch.no_grad():
            self.final_kernel.copy_(self.bayarConstraint().detach())

    def bayarConstraint(self):
        kernel_data = self.kernel.permute(2, 0, 1)
        kernel_sum = kernel_data.sum(0, keepdim=True)
        eps = torch.where(kernel_sum >= 0, torch.full_like(kernel_sum, 1e-8), torch.full_like(kernel_sum, -1e-8))
        kernel_data = kernel_data / (kernel_sum + eps)
        kernel_data = kernel_data.permute(1, 2, 0)
        ctr = self.kernel_size ** 2 // 2
        minus1 = self.minus1.to(device=kernel_data.device, dtype=kernel_data.dtype)
        real_kernel = torch.cat((kernel_data[:, :, :ctr], minus1, kernel_data[:, :, ctr:]), dim=2)
        real_kernel = real_kernel.reshape((self.out_channels, self.in_channels, self.kernel_size, self.kernel_size))
        return real_kernel

    def forward(self, x):
        if self.training:
            kernel = self.bayarConstraint()
            with torch.no_grad():
                self.final_kernel.copy_(kernel.detach())
        else:
            kernel = self.final_kernel

        kernel = kernel.to(device=x.device, dtype=x.dtype)
        x = F.conv2d(x, kernel, stride=self.stride, padding=self.padding)
        return x