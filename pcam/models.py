"""Modèles des expériences PCam, définis une seule fois.

Les noms de sous-modules sont ceux des scripts d'origine, pour que les checkpoints
existants se rechargent tels quels :
- `SidetuneMLPModel`, `AdapterModel`, `FinetuneModel` : scripts/results/final_*.pth
- `SideTuneModel` (base/side/merge/base_proj/transfer) : checkpoints d'ablation et d'optim.

Note : la base gelée reste en mode `train()` pendant l'entraînement (comme dans les
expériences de mars 2026) ; ses statistiques BatchNorm s'adaptent donc à PCam.
"""

import math

import torch
import torch.nn as nn
import torchvision.models as tv_models

FEATURE_DIM = {'resnet18': 512, 'resnet50': 2048}


def resnet(arch='resnet50', pretrained=True):
    """ResNet torchvision (poids ImageNet si pretrained)."""
    if arch == 'resnet18':
        return tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT if pretrained else None)
    if arch == 'resnet50':
        return tv_models.resnet50(weights=tv_models.ResNet50_Weights.DEFAULT if pretrained else None)
    raise ValueError(f"architecture inconnue : {arch}")


def encoder(arch='resnet50', pretrained=True, frozen=True):
    """ResNet sans la couche fc : sortie (B, dim, 1, 1)."""
    enc = nn.Sequential(*list(resnet(arch, pretrained).children())[:-1])
    if frozen:
        for p in enc.parameters():
            p.requires_grad = False
    return enc


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ── Baselines ─────────────────────────────────────────────────────────────────

class FeaturesModel(nn.Module):
    """Base gelée + tête linéaire."""
    def __init__(self, arch='resnet50', pretrained=True):
        super().__init__()
        self.encoder = encoder(arch, pretrained, frozen=True)
        self.head = nn.Linear(FEATURE_DIM[arch], 2)

    def forward(self, x):
        with torch.no_grad():
            f = self.encoder(x).flatten(1)
        return self.head(f)


class FinetuneModel(nn.Module):
    """Réseau entièrement entraînable."""
    def __init__(self, arch='resnet50', pretrained=True):
        super().__init__()
        self.encoder = encoder(arch, pretrained, frozen=False)
        self.head = nn.Linear(FEATURE_DIM[arch], 2)

    def forward(self, x):
        return self.head(self.encoder(x).flatten(1))


# ── Side networks ─────────────────────────────────────────────────────────────

class SideNetSmall(nn.Module):
    """2 conv, 64 filtres → 512."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, 512), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class SideNetMedium(nn.Module):
    """3 conv, 128 filtres → 512."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, 512), nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class SideNetLarge(nn.Module):
    """4 conv, 256 filtres + BatchNorm + dropout → 512."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(256, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(256, 512), nn.ReLU(), nn.Dropout(0.3),
        )

    def forward(self, x):
        return self.net(x)


SIDE_NETS = {'small': SideNetSmall, 'medium': SideNetMedium, 'large': SideNetLarge}


# ── Opérateurs de fusion ──────────────────────────────────────────────────────

class MergeAlpha(nn.Module):
    """alpha * base + (1 - alpha) * side, alpha scalaire appris (init 0,5, borné à [0, 1])."""
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, f_base, f_side):
        a = self.alpha.clamp(0.0, 1.0)
        return a * f_base + (1.0 - a) * f_side


class MergeMLP(nn.Module):
    """concat(base, side) → Linear(2d→d) → ReLU → Linear(d→d)."""
    def __init__(self, dim=512):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, f_base, f_side):
        return self.mlp(torch.cat([f_base, f_side], dim=1))


class MergeProduct(nn.Module):
    """base ⊙ side."""
    def forward(self, f_base, f_side):
        return f_base * f_side


MERGES = {'alpha': MergeAlpha, 'mlp': MergeMLP, 'product': MergeProduct}


# ── Side-Tuning ───────────────────────────────────────────────────────────────

class SideTuneModel(nn.Module):
    """T(Merge(proj(B(x)), S(x))), base B gelée (ablation, optim)."""
    def __init__(self, base_encoder, base_dim, side_net, merge_op, num_classes=2):
        super().__init__()
        self.base = base_encoder
        self.side = side_net
        self.merge = merge_op
        self.base_proj = nn.Linear(base_dim, 512) if base_dim != 512 else nn.Identity()
        self.transfer = nn.Linear(512, num_classes)

    def forward(self, x):
        with torch.no_grad():
            f_base = self.base(x).flatten(1)
        return self.transfer(self.merge(self.base_proj(f_base), self.side(x)))


def build_sidetune(base='resnet18', side='medium', merge='alpha', pretrained=True):
    """Assemble un SideTuneModel à partir de noms (une base neuve par appel)."""
    return SideTuneModel(encoder(base, pretrained, frozen=True), FEATURE_DIM[base],
                         SIDE_NETS[side](), MERGES[merge]())


class SidetuneMLPModel(nn.Module):
    """Configuration retenue : RN50 gelé (→512) + side Large + merge MLP (benchmark, final)."""
    def __init__(self, pretrained=True):
        super().__init__()
        self.base = encoder('resnet50', pretrained, frozen=True)
        self.base_proj = nn.Linear(2048, 512)
        self.side = SideNetLarge()
        self.merge_mlp = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 512))
        self.head = nn.Linear(512, 2)

    def forward(self, x):
        with torch.no_grad():
            f_base = self.base(x).flatten(1)
        merged = self.merge_mlp(torch.cat([self.base_proj(f_base), self.side(x)], dim=1))
        return self.head(merged)


# ── Adapters (Houlsby et al. 2019) ────────────────────────────────────────────

class AdapterLayer(nn.Module):
    """x → LayerNorm → Linear(d→r) → ReLU → Linear(r→d) → + x ; identité à l'init."""
    def __init__(self, d_model, bottleneck=64):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck, d_model)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        if x.dim() == 4:
            h = self.up(self.act(self.down(self.norm(x.permute(0, 2, 3, 1)))))
            return x + h.permute(0, 3, 1, 2)
        return x + self.up(self.act(self.down(self.norm(x))))


class AdapterModel(nn.Module):
    """RN50 gelé avec un adapter après chaque stage (256, 512, 1024, 2048)."""
    def __init__(self, bottleneck=64, pretrained=True):
        super().__init__()
        rn50 = resnet('resnet50', pretrained)
        for p in rn50.parameters():
            p.requires_grad = False
        self.stem = nn.Sequential(rn50.conv1, rn50.bn1, rn50.relu, rn50.maxpool)
        self.layer1, self.layer2 = rn50.layer1, rn50.layer2
        self.layer3, self.layer4 = rn50.layer3, rn50.layer4
        self.avgpool = rn50.avgpool
        self.adapter1 = AdapterLayer(256, bottleneck)
        self.adapter2 = AdapterLayer(512, bottleneck)
        self.adapter3 = AdapterLayer(1024, bottleneck)
        self.adapter4 = AdapterLayer(2048, bottleneck)
        self.head = nn.Linear(2048, 2)

    def forward(self, x):
        x = self.stem(x)
        x = self.adapter1(self.layer1(x))
        x = self.adapter2(self.layer2(x))
        x = self.adapter3(self.layer3(x))
        x = self.adapter4(self.layer4(x))
        return self.head(self.avgpool(x).flatten(1))


# ── LoRA sur convolutions (Hu et al. 2022, adapté aux CNN) ────────────────────

class LoRAConv2d(nn.Module):
    """conv(x) + (alpha/r) · B(A(x)) ; conv d'origine gelée, A (k×k, r canaux) et B (1×1, init 0) appris."""
    def __init__(self, conv, rank=8, alpha=16.0):
        super().__init__()
        self.conv = conv
        for p in self.conv.parameters():
            p.requires_grad = False
        self.scaling = alpha / rank
        self.lora_A = nn.Conv2d(conv.in_channels, rank, conv.kernel_size, stride=conv.stride,
                                padding=conv.padding, dilation=conv.dilation, bias=False)
        self.lora_B = nn.Conv2d(rank, conv.out_channels, 1, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.conv(x) + self.lora_B(self.lora_A(x)) * self.scaling


def inject_lora_conv(module, rank=8, alpha=16.0):
    """Remplace récursivement chaque nn.Conv2d (groups=1) par un LoRAConv2d."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and child.groups == 1:
            setattr(module, name, LoRAConv2d(child, rank, alpha))
        else:
            inject_lora_conv(child, rank, alpha)
    return module


class LoRAModel(nn.Module):
    """RN50 gelé, LoRA (rang 8) sur toutes les convolutions des stages layer1..layer4, tête entraînable.

    Corrige la version de mars 2026, qui ciblait les couches Linear « fc » : le RN50 n'en a
    qu'une, retirée avec la tête, donc aucun LoRA n'était injecté (4 098 paramètres = features).
    """
    def __init__(self, rank=8, pretrained=True):
        super().__init__()
        rn50 = resnet('resnet50', pretrained)
        for p in rn50.parameters():
            p.requires_grad = False
        for stage in (rn50.layer1, rn50.layer2, rn50.layer3, rn50.layer4):
            inject_lora_conv(stage, rank=rank, alpha=float(2 * rank))
        self.encoder = nn.Sequential(*list(rn50.children())[:-1])
        self.head = nn.Linear(2048, 2)

    def forward(self, x):
        return self.head(self.encoder(x).flatten(1))


# ── Prompt tuning adapté aux CNN ──────────────────────────────────────────────

class PromptTuningModel(nn.Module):
    """RN50 gelé ; tokens de prompt appris, attention feature→prompts, tête MLP."""
    def __init__(self, num_prompts=64, prompt_dim=256, pretrained=True):
        super().__init__()
        self.encoder = encoder('resnet50', pretrained, frozen=True)
        self.num_prompts, self.prompt_dim = num_prompts, prompt_dim
        self.prompt_tokens = nn.Parameter(torch.empty(1, num_prompts, prompt_dim).uniform_(-0.5, 0.5))
        self.feat_proj = nn.Linear(2048, prompt_dim)
        self.head = nn.Sequential(nn.Linear(prompt_dim * 2, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 2))

    def forward(self, x):
        with torch.no_grad():
            f = self.encoder(x).flatten(1)
        f_proj = self.feat_proj(f)
        prompts = self.prompt_tokens.expand(x.shape[0], -1, -1)
        attn = torch.softmax(torch.bmm(f_proj.unsqueeze(1), prompts.transpose(1, 2))
                             / math.sqrt(self.prompt_dim), dim=-1)
        ctx = torch.bmm(attn, prompts).squeeze(1)
        return self.head(torch.cat([f_proj, ctx], dim=1))


# ── BitFit (Ben-Zaken et al. 2022) ────────────────────────────────────────────

class BitFitModel(nn.Module):
    """RN50 dont seuls les biais (ici ceux des BatchNorm) + la tête sont entraînables."""
    def __init__(self, pretrained=True):
        super().__init__()
        rn50 = resnet('resnet50', pretrained)
        for name, p in rn50.named_parameters():
            p.requires_grad = 'bias' in name
        self.encoder = nn.Sequential(*list(rn50.children())[:-1])
        self.head = nn.Linear(2048, 2)

    def forward(self, x):
        return self.head(self.encoder(x).flatten(1))


# ── Registre ──────────────────────────────────────────────────────────────────

MODELS = {
    # nom : (constructeur(pretrained), description)
    'features':      (lambda pt=True: FeaturesModel('resnet50', pt), "Base RN50 gelée + tête linéaire"),
    'finetune':      (lambda pt=True: FinetuneModel('resnet50', pt), "Fine-tuning complet RN50"),
    'sidetune':      (lambda pt=True: SidetuneMLPModel(pt), "Side-Tuning RN50 + side Large + merge MLP"),
    'lora':          (lambda pt=True: LoRAModel(pretrained=pt), "LoRA rang 8 sur les convolutions RN50"),
    'adapter':       (lambda pt=True: AdapterModel(pretrained=pt), "Adapters bottleneck 64 après chaque stage RN50"),
    'prompt_tuning': (lambda pt=True: PromptTuningModel(pretrained=pt), "Prompt tuning 64 tokens, dim 256"),
    'bitfit':        (lambda pt=True: BitFitModel(pt), "BitFit : biais seuls entraînables"),
    # démo initiale (ResNet-18)
    'features_rn18': (lambda pt=True: FeaturesModel('resnet18', pt), "Base RN18 gelée + tête linéaire"),
    'finetune_rn18': (lambda pt=True: FinetuneModel('resnet18', pt), "Fine-tuning complet RN18"),
    'sidetune_rn18': (lambda pt=True: build_sidetune('resnet18', 'medium', 'alpha', pt),
                      "Side-Tuning RN18 + side Medium + merge alpha"),
}


def build_model(name, pretrained=True):
    """Construit un modèle du registre (pretrained=False : pas de téléchargement, pour les tests)."""
    if name not in MODELS:
        raise KeyError(f"modèle inconnu : {name!r} (disponibles : {sorted(MODELS)})")
    return MODELS[name][0](pretrained)


def describe(name):
    return MODELS[name][1]
