"""BGDF-Net model and dataset-class definitions.

Dataset class configuration
---------------------------

The default definitions below correspond to the provided multiclass dataset.

To train on another multiclass instance-segmentation dataset:

1. Replace the multiclass entries in CLASS_NAMES with the new dataset classes.
2. Keep "Generic_crack" as the final entry for binary-dataset training.
3. Update PROMPTS using the exact names listed in CLASS_NAMES.
4. Set GENERIC_CRACK_CLASS_ID to the index of "Generic_crack".
5. Assign every class ID to exactly one of THIN_CLASSES or BROAD_CLASSES.

No changes to the model architecture are required.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

CLASS_NAMES = [
    "Transverse",
    "Joint",
    "Sealed_transverse",
    "Longitudinal",
    "Lane_longitudinal",
    "Sealed_longitudinal",
    "Block",
    "Alligator",
    "Pothole",
    "Generic_crack",
]

# Text prompts are used by SAM3 when pseudo-mask supervision is enabled. 

PROMPTS = {
    "Transverse": "transverse cracks",
    "Joint": "joint cracks",
    "Sealed_transverse": "sealed transverse cracks",
    "Longitudinal": "longitudinal cracks",
    "Lane_longitudinal": "lane longitudinal cracks",
    "Sealed_longitudinal": "sealed longitudinal cracks",
    "Block": "block cracks",
    "Alligator": "alligator cracks",
    "Pothole": "pothole cracks",
    "Generic_crack": "pavement cracks",
}
GENERIC_CRACK_CLASS_ID = 9
THIN_CLASSES = {0, 1, 3, 4, 6, 7, 9}
BROAD_CLASSES = {2, 5, 8}

def configure_class_metadata(
    class_names,
    prompts=None,
    thin_classes=None,
    broad_classes=None,
):
    """Apply and validate runtime class definitions.

    This is an internal helper. Users should edit only CLASS_NAMES, PROMPTS,
    GENERIC_CRACK_CLASS_ID, THIN_CLASSES, and BROAD_CLASSES above.
    """
    names = [str(name).strip() for name in class_names]
    if not names or any(not name for name in names):
        raise ValueError("class_names must contain at least one non-empty name")
    if len(set(names)) != len(names):
        raise ValueError("class_names must be unique")

    if prompts is None:
        prompt_map = {name: name.replace("_", " ") for name in names}
    elif isinstance(prompts, dict):
        prompt_map = {
            name: str(prompts.get(name, name.replace("_", " "))).strip()
            for name in names
        }
    else:
        prompt_values = [str(value).strip() for value in prompts]
        if len(prompt_values) != len(names):
            raise ValueError("prompt list must have the same length as class_names")
        prompt_map = dict(zip(names, prompt_values))

    thin = {int(value) for value in (thin_classes or [])}
    broad = {int(value) for value in (broad_classes or [])}
    valid_ids = set(range(len(names)))
    invalid = (thin | broad) - valid_ids
    if invalid:
        raise ValueError(f"shape-group class IDs are outside [0, {len(names) - 1}]: {sorted(invalid)}")
    overlap = thin & broad
    if overlap:
        raise ValueError(f"classes cannot be both thin and broad: {sorted(overlap)}")
    unassigned = valid_ids - thin - broad
    if unassigned:
        missing_names = [names[class_id] for class_id in sorted(unassigned)]
        raise ValueError(
            "Every class must be assigned to thin_classes or broad_classes; "
            f"unassigned: {missing_names}"
        )

    CLASS_NAMES[:] = names
    PROMPTS.clear()
    PROMPTS.update(prompt_map)
    THIN_CLASSES.clear()
    THIN_CLASSES.update(thin)
    BROAD_CLASSES.clear()
    BROAD_CLASSES.update(broad)

def class_name(class_id):
    class_id = int(class_id)
    if 0 <= class_id < len(CLASS_NAMES):
        return CLASS_NAMES[class_id]
    return f"class_{class_id}"


def prompt_for_class(class_id):
    name = class_name(class_id)
    return PROMPTS.get(name, name)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, groups=8):
        super().__init__()
        groups = min(groups, out_channels)
        while out_channels % groups != 0 and groups > 1:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class GatedFusion(nn.Module):
    """Memory-efficient bidirectional, box-guided, class-conditioned fusion."""

    def __init__(self, channels, use_gated_fusion=True, class_embedding_dim=None):
        super().__init__()
        self.use_gated_fusion = bool(use_gated_fusion)
        if not self.use_gated_fusion:
            return
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.box_projection = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=1, bias=False), nn.GroupNorm(groups, channels)
        )
        self.interaction = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
        )
        self.intensity_gate = nn.Conv2d(4, 1, kernel_size=1)
        self.range_gate = nn.Conv2d(4, 1, kernel_size=1)
        self.refine = ConvBlock(channels, channels)
        if class_embedding_dim is not None:
            self.class_projection = nn.Linear(class_embedding_dim, channels)
            nn.init.normal_(self.class_projection.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.class_projection.bias)
        else:
            self.class_projection = None
        self.intensity_exchange_scale = nn.Parameter(torch.tensor(0.05))
        self.range_exchange_scale = nn.Parameter(torch.tensor(0.05))
        self.residual_scale = nn.Parameter(torch.tensor(0.10))
        nn.init.zeros_(self.intensity_gate.weight)
        nn.init.constant_(self.intensity_gate.bias, 1.0)
        nn.init.zeros_(self.range_gate.weight)
        nn.init.constant_(self.range_gate.bias, 0.5)

    def forward(self, intensity_features, range_features, box_prompt, class_vector=None):
        if not self.use_gated_fusion:
            # Fixed equal-weight baseline: preserve feature scale while removing
            # learned interaction, gating, conditioning, and refinement.
            fused = 0.5 * (intensity_features + range_features)
            mean_gate = fused.new_ones((fused.shape[0], 1, *fused.shape[-2:]))
            return fused, mean_gate
        box = F.interpolate(box_prompt, size=intensity_features.shape[-2:], mode="nearest").clamp(0.0, 1.0)
        box_features = self.box_projection(box)
        interaction_input = intensity_features + range_features + box_features
        if self.class_projection is not None and class_vector is not None:
            class_bias = self.class_projection(class_vector)[:, :, None, None]
            interaction_input = interaction_input + class_bias * box
        interaction = self.interaction(interaction_input)
        gate_input = torch.cat(
            [
                intensity_features.mean(dim=1, keepdim=True),
                range_features.mean(dim=1, keepdim=True),
                interaction.mean(dim=1, keepdim=True),
                box,
            ],
            dim=1,
        )
        intensity_gate = torch.sigmoid(self.intensity_gate(gate_input))
        range_gate = torch.sigmoid(self.range_gate(gate_input))
        intensity_cross = intensity_features + (
            self.intensity_exchange_scale * intensity_gate * range_features * box
        )
        range_cross = range_features + (self.range_exchange_scale * range_gate * intensity_features * box)
        gate_sum = intensity_gate + range_gate + 1e-6
        base_fusion = (intensity_gate * intensity_cross + range_gate * range_cross) / gate_sum
        residual_input = intensity_gate * intensity_cross + range_gate * range_cross + box_features
        fused = base_fusion + self.residual_scale * self.refine(residual_input)
        return fused, 0.5 * (intensity_gate + range_gate)


class BoxLocalRefinement(nn.Module):
    """Lightweight residual refinement of fused features."""

    def __init__(self, channels):
        super().__init__()
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.local = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels, bias=False),
            nn.GroupNorm(groups, channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
        )
        # Zero initialization makes the module an exact identity at startup.
        self.residual_scale = nn.Parameter(torch.zeros(1))

    def forward(self, features):
        residual = self.local(features)
        return features + self.residual_scale * residual


class LightweightAtrousContext(nn.Module):
    def __init__(self, channels, dilations=(1, 2, 4)):
        super().__init__()
        self.dilations = tuple(int(value) for value in dilations)
        if not self.dilations:
            raise ValueError("dilations must not be empty")
        groups = min(8, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        channels,
                        channels,
                        kernel_size=3,
                        padding=dilation,
                        dilation=dilation,
                        groups=channels,
                        bias=False,
                    ),
                    nn.GroupNorm(groups, channels),
                    nn.SiLU(inplace=True),
                )
                for dilation in self.dilations
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(channels * len(self.dilations), channels, kernel_size=1, bias=False),
            nn.GroupNorm(groups, channels),
        )

    def forward(self, x):
        context = torch.cat([branch(x) for branch in self.branches], dim=1)
        return F.silu(x + self.project(context), inplace=True)


class UpBlock(nn.Module):
    """Standard U-Net decoder block using bilinear upsampling and convolution."""

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.up_projection = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(self._valid_groups(out_channels), out_channels),
            nn.SiLU(inplace=True),
        )
        self.conv = ConvBlock(out_channels + skip_channels, out_channels)

    @staticmethod
    def _valid_groups(channels, maximum=8):
        groups = min(maximum, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        return groups

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up_projection(x)
        return self.conv(torch.cat([x, skip], dim=1))


class UncertaintyFusionUNet(nn.Module):
    def __init__(
        self,
        base=24,
        num_classes=10,
        use_class_conditioning=True,
        use_gated_fusion=True,
        use_atrous_context=True,
        use_bottleneck=True,
        atrous_dilations=(1, 2, 4),
        channels_per_modality=3,
        use_local_refinement=False,
    ):
        super().__init__()
        self.base = int(base)
        self.num_classes = int(num_classes)
        self.use_class_conditioning = bool(use_class_conditioning)
        self.use_gated_fusion = bool(use_gated_fusion)
        self.use_atrous_context = bool(use_atrous_context)
        self.use_bottleneck = bool(use_bottleneck)
        self.atrous_dilations = tuple(int(value) for value in atrous_dilations)
        self.channels_per_modality = int(channels_per_modality)
        self.use_local_refinement = bool(use_local_refinement)
        if self.channels_per_modality not in {1, 3}:
            raise ValueError("channels_per_modality must be 1 or 3")
        self.pool = nn.MaxPool2d(2)
        self.i1 = ConvBlock(self.channels_per_modality, base)
        self.r1 = ConvBlock(self.channels_per_modality, base)
        self.i2 = ConvBlock(base, base * 2)
        self.r2 = ConvBlock(base, base * 2)
        self.i3 = ConvBlock(base * 2, base * 4)
        self.r3 = ConvBlock(base * 2, base * 4)
        self.i4 = ConvBlock(base * 4, base * 8)
        self.r4 = ConvBlock(base * 4, base * 8)
        fusion_class_dim = base * 16 if self.use_class_conditioning else None
        self.f1 = GatedFusion(base, use_gated_fusion, fusion_class_dim)
        self.f2 = GatedFusion(base * 2, use_gated_fusion, fusion_class_dim)
        self.f3 = GatedFusion(base * 4, use_gated_fusion, fusion_class_dim)
        self.f4 = GatedFusion(base * 8, use_gated_fusion, fusion_class_dim)
        if self.use_local_refinement:
            self.local1 = BoxLocalRefinement(base)
            self.local2 = BoxLocalRefinement(base * 2)
            self.local3 = BoxLocalRefinement(base * 4)
            self.local4 = BoxLocalRefinement(base * 8)
        else:
            self.local1 = nn.Identity()
            self.local2 = nn.Identity()
            self.local3 = nn.Identity()
            self.local4 = nn.Identity()
        if self.use_bottleneck:
            self.bottleneck = ConvBlock(base * 8, base * 16)
        else:
            # Preserve the decoder interface while removing the two 3x3
            # bottleneck convolutions. This projection only matches channels.
            bottleneck_groups = min(8, base * 16)
            while (base * 16) % bottleneck_groups != 0 and bottleneck_groups > 1:
                bottleneck_groups -= 1
            self.bottleneck = nn.Sequential(
                nn.Conv2d(base * 8, base * 16, kernel_size=1, bias=False),
                nn.GroupNorm(bottleneck_groups, base * 16),
                nn.SiLU(inplace=True),
            )
        if self.use_atrous_context:
            self.context = LightweightAtrousContext(base * 16, dilations=self.atrous_dilations)
        else:
            self.context = nn.Identity()
        self.d4 = UpBlock(base * 16, base * 8, base * 8)
        self.d3 = UpBlock(base * 8, base * 4, base * 4)
        self.d2 = UpBlock(base * 4, base * 2, base * 2)
        self.d1 = UpBlock(base * 2, base, base)
        self.head = nn.Conv2d(base, 1, kernel_size=1)
        self.range_aux = nn.Conv2d(base, 1, kernel_size=1)
        if self.use_class_conditioning:
            self.class_embedding = nn.Embedding(self.num_classes, base * 16)
            self.class_affine = nn.Sequential(nn.SiLU(inplace=False), nn.Linear(base * 16, base * 32))
            # Active but stable initialization: class conditioning affects
            # the bottleneck from the first step without overwhelming shared
            # pretrained features.
            nn.init.normal_(self.class_embedding.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.class_affine[-1].weight, mean=0.0, std=1e-2)
            nn.init.zeros_(self.class_affine[-1].bias)
        else:
            self.class_embedding = None
            self.class_affine = None

    def architecture_config(self):
        return {
            "base_channels": self.base,
            "num_classes": self.num_classes,
            "use_class_conditioning": (self.use_class_conditioning),
            "use_gated_fusion": (self.use_gated_fusion),
            "fusion_type": (
                "lightweight_bidirectional_box_class_gated" if self.use_gated_fusion else "equal_weight_mean"
            ),
            "class_conditioned_fusion": (self.use_class_conditioning and self.use_gated_fusion),
            "use_atrous_context": (self.use_atrous_context),
            "use_bottleneck": self.use_bottleneck,
            "bottleneck_type": ("conv_block" if self.use_bottleneck else "channel_projection"),
            "use_local_refinement": (self.use_local_refinement),
            "atrous_dilations": list(self.atrous_dilations),
            "modal_input_channels": (2 * self.channels_per_modality),
            "intensity_channels": (self.channels_per_modality),
            "range_channels": (self.channels_per_modality),
        }

    def _apply_local_refinement(self, module, features):
        if self.use_local_refinement:
            return module(features)
        return features

    def forward(self, modal, box_prompt, class_ids=None):
        expected_modal_channels = 2 * self.channels_per_modality
        if modal.ndim != 4 or modal.shape[1] != expected_modal_channels:
            raise ValueError(
                f"modal must have shape [B, {expected_modal_channels}, H, W], got {tuple(modal.shape)}"
            )
        if box_prompt.ndim != 4 or box_prompt.shape[1] != 1:
            raise ValueError(f"box_prompt must have shape [B, 1, H, W], got {tuple(box_prompt.shape)}")
        class_vector = None
        if self.use_class_conditioning:
            if class_ids is None:
                raise ValueError("class_ids are required when class conditioning is enabled")
            class_ids = class_ids.to(device=modal.device, dtype=torch.long)
            if class_ids.ndim != 1 or class_ids.shape[0] != modal.shape[0]:
                raise ValueError("class_ids must have shape [B]")
            if torch.any(class_ids < 0) or torch.any(class_ids >= self.num_classes):
                raise ValueError(f"class_ids must be in [0, {self.num_classes - 1}]")
            class_vector = self.class_embedding(class_ids)
        channels = self.channels_per_modality
        intensity = modal[:, :channels]
        range_image = modal[:, channels : (2 * channels)]
        i1 = self.i1(intensity)
        r1 = self.r1(range_image)
        s1, g1 = self.f1(i1, r1, box_prompt, class_vector)
        s1 = self._apply_local_refinement(self.local1, s1)
        i2 = self.i2(self.pool(i1))
        r2 = self.r2(self.pool(r1))
        s2, g2 = self.f2(i2, r2, box_prompt, class_vector)
        s2 = self._apply_local_refinement(self.local2, s2)
        i3 = self.i3(self.pool(i2))
        r3 = self.r3(self.pool(r2))
        s3, g3 = self.f3(i3, r3, box_prompt, class_vector)
        s3 = self._apply_local_refinement(self.local3, s3)
        i4 = self.i4(self.pool(i3))
        r4 = self.r4(self.pool(r3))
        s4, g4 = self.f4(i4, r4, box_prompt, class_vector)
        s4 = self._apply_local_refinement(self.local4, s4)
        x = self.bottleneck(self.pool(s4))
        x = self.context(x)
        if self.use_class_conditioning:
            gamma, beta = self.class_affine(class_vector).chunk(2, dim=1)
            x = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        x = self.d4(x, s4)
        x = self.d3(x, s3)
        x = self.d2(x, s2)
        x = self.d1(x, s1)
        segmentation_logits = self.head(x)
        range_aux_logits = self.range_aux(r1)
        return segmentation_logits, range_aux_logits, [g1, g2, g3, g4]
