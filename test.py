#!/usr/bin/python3
# coding=utf-8
"""Inference of a BlooDet checkpoint on a test set: saves masks, bleeding points and
existence scores per frame (same format as the original test.py), plus optional overlays.

The architecture options (point -> mask gate, encoder) are read from the model_config.json
next to the checkpoint, exactly as in Evaluate2/Evaluate3, so v1-v8 and DINO checkpoints all
run as they were evaluated. The click to the mask decoder always comes from the MLP.

Point readout (--readout):
  auto    -> 'fusion' for v8 checkpoints (official readout), 'mlp' otherwise
  mlp     -> MLP coordinates (original BlooDet)
  heatmap -> peak of the point heatmap (v8 only)
  fusion  -> confidence-weighted MLP + heatmap (v8 only)

Outputs in --save_path:
  videos-mask/<video>/<frame>.jpg          blood probability x 255 (resized to 512x512)
  videos-point/<video>/<frame>.txt         "x y" normalised to [0, 1] (selected readout)
  videos-exited-score/<video>/<frame>.txt  sigmoid of the point-existence score
  videos-overlay/<video>/<frame>.jpg       (--overlay) frame + mask + points
  videos-heatmap/<video>/<frame>.jpg       (--save_heatmap, v8) point heatmap
  videos-mp4/<video>.mp4                   (--video) the overlays as a video

Example:
  python3 models/blood_det/test.py \
      --weights /work/.../Hemo_Cholec_SurgBlood_finetune_v8_baseline/best_dice_finetuned_v8.pth \
      --data_path /work/.../03_processed/SurgBlood_test/ \
      --save_path /work/.../04_results/inference_v8_baseline_SurgBlood --overlay --video
"""
import argparse
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sam2_video_baseline import SAM2_Video_baseline as network
from sam2_video_baseline import apply_model_config, load_model_config
from datasetVideoTest import CholeBPTest
from sam2.modeling.point_heatmap import decode_heatmap, fuse_points

sys.dont_write_bytecode = True

SIZE = 512
MASK_COLOR = (0, 0, 255)      # BGR red: predicted blood
PRED_COLOR = (0, 255, 0)      # green: predicted bleeding point
GT_COLOR = (0, 255, 255)      # yellow: annotated bleeding point


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True, type=str, help='checkpoint .pth (model_config.json next to it)')
    p.add_argument('--data_path', required=True, type=str, help='dataset root containing <mode>/videos-image')
    p.add_argument('--save_path', required=True, type=str)
    p.add_argument('--mode', default='test', type=str, help='sub-folder of data_path (default: test)')
    p.add_argument('--readout', choices=['auto', 'mlp', 'heatmap', 'fusion'], default='auto')
    p.add_argument('--point_gate', choices=['auto', 'on', 'off'], default='auto',
                   help='auto = from model_config.json (v7/v8: off)')
    p.add_argument('--threshold', type=float, default=0.5, help='mask threshold for the overlay')
    p.add_argument('--overlay', action='store_true', help='save frame + mask + points images')
    p.add_argument('--save_heatmap', action='store_true', help='save the point heatmap (v8)')
    p.add_argument('--video', action='store_true', help='also write one mp4 per video (implies --overlay)')
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--videos', nargs='*', default=None, help='only these video names (default: all)')
    return p.parse_args()


def draw_overlay(frame_bgr, prob, point, exist_p, gt_point, readout, threshold):
    out = frame_bgr.copy()
    blood = prob >= threshold
    if blood.any():
        color = np.zeros_like(out)
        color[blood] = MASK_COLOR
        out = cv2.addWeighted(out, 1.0, color, 0.45, 0)
        contours, _ = cv2.findContours(blood.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, MASK_COLOR, 2)
    if gt_point is not None:
        cv2.drawMarker(out, gt_point, GT_COLOR, cv2.MARKER_CROSS, 22, 2)
    if exist_p > 0.5:  # draw the predicted point only if the model says there is one
        cv2.circle(out, point, 9, PRED_COLOR, 2)
        cv2.circle(out, point, 2, PRED_COLOR, -1)
    text = f"punto ({readout}): {'si' if exist_p > 0.5 else 'no'}  p={exist_p:.2f}"
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


@torch.no_grad()
def main():
    args = parse_args()
    if args.video:
        args.overlay = True

    cfg = load_model_config(args.weights)
    model_cfg = cfg.get('model_cfg', 'sam2_hiera_b+.yaml')
    readout = args.readout
    if readout == 'auto':
        readout = 'fusion' if str(cfg.get('version', '')).startswith('v8') else 'mlp'

    net = network(model_cfg=model_cfg)
    net.load_state_dict(torch.load(args.weights))
    apply_model_config(net, args.weights, args.point_gate)
    net.predictor.click_source = 'mlp'
    net.eval().cuda()
    print(f"Checkpoint: {args.weights}")
    print(f"Model config: {model_cfg} | version: {cfg.get('version', 'n/d')} | "
          f"interruttore: {'ON' if net.predictor.point_gates_mask else 'OFF'} | punto: {readout}")

    dataset = CholeBPTest(args.data_path, mode=args.mode)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    image_root = os.path.join(args.data_path, args.mode, 'videos-image')

    for sample in loader:
        video_name = sample['video_meta_dict']['filename_or_obj'][0]
        if args.videos and video_name not in args.videos:
            continue
        frame_names = [f[0] for f in sample['frame_names']]
        gt_points = sample['points'].squeeze(0)
        images = sample['images'].cuda().view(-1, 3, SIZE, SIZE)
        print(f"{video_name}: {len(frame_names)} frame")

        video_segments = net(images)

        dirs = {k: os.path.join(args.save_path, k, video_name)
                for k in ('videos-mask', 'videos-point', 'videos-exited-score')}
        if args.overlay:
            dirs['videos-overlay'] = os.path.join(args.save_path, 'videos-overlay', video_name)
        if args.save_heatmap:
            dirs['videos-heatmap'] = os.path.join(args.save_path, 'videos-heatmap', video_name)
        for d in dirs.values():
            os.makedirs(d, exist_ok=True)

        writer = None
        for i, frame_name in enumerate(frame_names):
            out = video_segments[i][1]

            # mask
            logits = F.interpolate(out['mask_logits'].unsqueeze(1), size=(SIZE, SIZE),
                                   mode='bilinear', align_corners=False)
            prob = torch.sigmoid(logits[0, 0]).cpu().numpy()
            cv2.imwrite(os.path.join(dirs['videos-mask'], frame_name + '.jpg'),
                        np.round(prob * 255).astype(np.uint8))

            # point (selected readout)
            mlp_pt = out['iou'].float().view(1, 2)
            hm = out.get('point_heatmap')
            if readout != 'mlp' and hm is None:
                raise SystemExit(f"--readout {readout} richiede la heatmap (solo checkpoint v8)")
            if readout == 'mlp':
                pt = mlp_pt
            else:
                heat_pt, peak = decode_heatmap(hm.unsqueeze(0))
                pt = heat_pt if readout == 'heatmap' else fuse_points(mlp_pt, heat_pt, peak)
            x, y = pt[0].cpu().tolist()
            with open(os.path.join(dirs['videos-point'], frame_name + '.txt'), 'w') as f:
                f.write(f"{x} {y}\n")

            # existence score
            exist_p = float(torch.sigmoid(out['object_score']).view(-1)[0])
            with open(os.path.join(dirs['videos-exited-score'], frame_name + '.txt'), 'w') as f:
                f.write(f"{exist_p:.6f}")

            if args.save_heatmap and hm is not None:
                h = torch.sigmoid(hm.float().view(1, 1, *hm.shape[-2:]) - 4.6)
                h = F.interpolate(h, size=(SIZE, SIZE), mode='bilinear', align_corners=False)[0, 0]
                h = (h / h.max().clamp(min=1e-6)).cpu().numpy()
                cv2.imwrite(os.path.join(dirs['videos-heatmap'], frame_name + '.jpg'),
                            cv2.applyColorMap(np.round(h * 255).astype(np.uint8), cv2.COLORMAP_JET))

            if args.overlay:
                frame = cv2.imread(os.path.join(image_root, video_name, frame_name + '.jpg'))
                frame = cv2.resize(frame, (SIZE, SIZE))
                gt = gt_points[i].tolist()
                gt_xy = None if (gt[0] == 0 and gt[1] == 0) else (int(gt[0] * SIZE), int(gt[1] * SIZE))
                vis = draw_overlay(frame, prob, (int(x * SIZE), int(y * SIZE)), exist_p, gt_xy,
                                   readout, args.threshold)
                cv2.imwrite(os.path.join(dirs['videos-overlay'], frame_name + '.jpg'), vis)
                if args.video:
                    if writer is None:
                        os.makedirs(os.path.join(args.save_path, 'videos-mp4'), exist_ok=True)
                        writer = cv2.VideoWriter(os.path.join(args.save_path, 'videos-mp4', video_name + '.mp4'),
                                                 cv2.VideoWriter_fourcc(*'mp4v'), args.fps, (SIZE, SIZE))
                    writer.write(vis)
        if writer is not None:
            writer.release()
        del video_segments
        torch.cuda.empty_cache()

    print(f"Risultati salvati in {args.save_path}")


if __name__ == '__main__':
    main()
