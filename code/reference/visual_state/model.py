"""RGB spatial features -> object pose/velocity; labels never enter forward().

Uses an ImageNet ResNet18 and learned spatial soft-argmax features. Inspired by
supervised object-pose estimation, not a reproduction of PoseCNN's architecture.
"""
import torch
from torch import nn
from torchvision.models import resnet18


class ObjectStateEstimator(nn.Module):
    def __init__(self, frames=2, views=2, pretrained_path=None):
        super().__init__(); self.frames = frames; self.views = views
        backbone = resnet18(weights=None)
        if pretrained_path:
            backbone.load_state_dict(torch.load(pretrained_path, map_location='cpu', weights_only=True))
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])
        self.spatial = nn.Conv2d(512, 32, 1)
        self.head = nn.Sequential(nn.Linear(frames*views*(512+64), 512), nn.LayerNorm(512),
            nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 26))
        self.register_buffer('mean', torch.zeros(26)); self.register_buffer('scale', torch.ones(26))
        self.register_buffer('rgb_mean', torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer('rgb_std', torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def forward(self, images):
        # images[B,history,view,H,W,RGB], strictly current/past frames only.
        if images.ndim != 6 or tuple(images.shape[1:3]) != (self.frames, self.views):
            raise ValueError('RGB observation shape')
        batch = len(images)
        x = images.reshape(-1, *images.shape[-3:]).permute(0, 3, 1, 2).float()/255.
        x = self.encoder((x-self.rgb_mean)/self.rgb_std)
        score = self.spatial(x).float().flatten(2).softmax(-1)
        height, width = x.shape[-2:]
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, height, device=x.device),
            torch.linspace(-1, 1, width, device=x.device), indexing='ij')
        pos = torch.cat(((score*xx.flatten()).sum(-1), (score*yy.flatten()).sum(-1)), -1)
        features = torch.cat((x.float().mean((-2, -1)), pos), -1).reshape(batch, -1)
        return self.head(features)

    def loss(self, images, target):
        predicted = self(images)
        normalized = (target-self.mean)/self.scale
        # Quaternion sign ambiguity: q and -q encode the same orientation.
        normalized = normalized.clone()
        raw = predicted*self.scale+self.mean
        for s in (slice(3, 7), slice(10, 14)):
            q = nn.functional.normalize(raw[:, s], dim=-1)
            truth = target[:, s]
            signed = truth*torch.where((q*truth).sum(-1, keepdim=True)<0, -1., 1.)
            normalized[:, s] = (signed-self.mean[s])/self.scale[s]
        error = nn.functional.smooth_l1_loss(predicted, normalized, reduction='none')
        weights = error.new_ones(26); weights[14:] = .25
        return (error*weights).mean()

    @torch.no_grad()
    def predict(self, images):
        raw = self(images)*self.scale+self.mean
        for s in (slice(3, 7), slice(10, 14)):
            raw[:, s] = nn.functional.normalize(raw[:, s], dim=-1)
        return raw
