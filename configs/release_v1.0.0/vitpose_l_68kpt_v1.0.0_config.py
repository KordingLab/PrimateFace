"""Portable inference config for PrimateFace v1.0.0 ViTPose-L (68 keypoints).

License: Apache-2.0. Zero custom_imports, zero machine-specific paths.
Requires ``mmpretrain`` installed for ``mmpretrain.VisionTransformer``.
"""

default_scope = "mmpose"
codec = dict(
    type="UDPHeatmap",
    input_size=(192, 256),
    heatmap_size=(48, 64),
    sigma=2,
)

dataset_info = dict(
    dataset_name="coco_wholebody_face",
    keypoint_info={
        i: dict(name=f"face-{i}", id=i, color=[255, 0, 0], type="", swap="")
        for i in range(68)
    },
    skeleton_info={},
    joint_weights=[1.0] * 68,
    sigmas=[
        0.042, 0.043, 0.044, 0.043, 0.040, 0.035, 0.031, 0.025, 0.020, 0.023,
        0.029, 0.032, 0.037, 0.038, 0.043, 0.041, 0.045, 0.013, 0.012, 0.011,
        0.011, 0.012, 0.012, 0.011, 0.011, 0.013, 0.015, 0.009, 0.007, 0.007,
        0.007, 0.012, 0.009, 0.008, 0.016, 0.010, 0.017, 0.011, 0.009, 0.011,
        0.009, 0.007, 0.013, 0.008, 0.011, 0.012, 0.010, 0.034, 0.008, 0.008,
        0.009, 0.008, 0.008, 0.007, 0.010, 0.008, 0.009, 0.009, 0.009, 0.007,
        0.007, 0.008, 0.011, 0.008, 0.008, 0.008, 0.010, 0.008,
    ],
)
_SWAPS = {
    0: 16, 1: 15, 2: 14, 3: 13, 4: 12, 5: 11, 6: 10, 7: 9,
    17: 26, 18: 25, 19: 24, 20: 23, 21: 22,
    31: 35, 32: 34,
    36: 45, 37: 44, 38: 43, 39: 42, 40: 47, 41: 46,
    48: 54, 49: 53, 50: 52, 55: 59, 56: 58,
    60: 64, 61: 63, 65: 67,
}
for _a, _b in _SWAPS.items():
    dataset_info["keypoint_info"][_a]["swap"] = f"face-{_b}"
    dataset_info["keypoint_info"][_b]["swap"] = f"face-{_a}"

model = dict(
    type="TopdownPoseEstimator",
    data_preprocessor=dict(
        type="PoseDataPreprocessor",
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
    ),
    backbone=dict(
        type="mmpretrain.VisionTransformer",
        arch="large",
        img_size=(256, 192),
        patch_size=16,
        qkv_bias=True,
        drop_path_rate=0.3,
        with_cls_token=False,
        out_type="featmap",
        patch_cfg=dict(padding=2),
        init_cfg=None,
    ),
    head=dict(
        type="HeatmapHead",
        in_channels=1024,
        out_channels=68,
        deconv_out_channels=(256, 256),
        deconv_kernel_sizes=(4, 4),
        loss=dict(type="KeypointMSELoss", use_target_weight=True),
        decoder=codec,
    ),
    test_cfg=dict(flip_test=True, flip_mode="heatmap", shift_heatmap=False),
)

test_pipeline = [
    dict(type="LoadImage"),
    dict(type="GetBBoxCenterScale"),
    dict(type="TopdownAffine", input_size=codec["input_size"], use_udp=True),
    dict(type="PackPoseInputs"),
]

test_dataloader = dict(
    batch_size=32,
    num_workers=2,
    dataset=dict(
        type="CocoDataset",
        data_mode="topdown",
        metainfo=dataset_info,
        pipeline=test_pipeline,
        test_mode=True,
    ),
)
