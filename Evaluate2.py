import datetime
import argparse
import sys
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter
import torch.optim as optim
import wandb
import numpy as np
# import SAM2_Video_baseline as network
from sam2_video_baseline import SAM2_Video_baseline as network
from sam2_video_baseline import apply_model_config, load_model_config

from datasetVideoTrain import CholeBPTrain
from datasetVideoTest  import CholeBPTest

from metrics.maskIouFloder import SegmentationMetric
from sam2.modeling.point_heatmap import decode_heatmap, fuse_points


def parser():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', default=1, type=int)
    parser.add_argument('--save_path', default="/work/cvcs2026/blood_overflow/04_results/SurgBlood_evaluate_Hemo_Cholec_v5", type=str)
    parser.add_argument('--data_path', default="/work/cvcs2026/blood_overflow/03_processed/SurgBlood_test/", type=str)
    parser.add_argument('--max_epochs', type=int, default=20, help='maximum epoch number to train')
    parser.add_argument('--base_lr', type=float, default=6e-5, help='segmentation network learning rate')
    parser.add_argument('--img_size', type=int, default=512, help='input patch size of network input')
    # parser.add_argument('--img_size', type=int, default=128, help='input patch size of network input')

    parser.add_argument('--warmup', action='store_true', help='If activated, warp up the learning from a lower lr to the base_lr')
    parser.add_argument('--AdamW', action='store_true', help='If activated, use AdamW to finetune SAM model')
    parser.add_argument('--snapshot', type=str, default=None, help='path to the snapshot')

    parser.add_argument('--test_data_path', default="/work/cvcs2026/blood_overflow/03_processed/SurgBlood_test/",type=str)

    parser.add_argument('--run_name', type=str, default='SurgBlood_metrics_Finetuned_Hemo_Cholec_v5', help='Nome della run su W&B')
    parser.add_argument('--model_variant', type=str, default='finetuned_Hemo_Cholec_v5', help='baseline o finetuned_cholec')
    parser.add_argument('--point_gate', choices=['auto', 'on', 'off'], default='auto',
                        help="auto = legge model_config.json accanto al checkpoint (v7: off; v1-v6: on)")
    parser.add_argument('--soft_gate', choices=['auto', 'on', 'off'], default='auto',
                        help="on = nessun click al mask decoder quando lo score dice 'nessun punto'")
    parser.add_argument('--click_source', choices=['mlp', 'heatmap', 'fusion', 'oracle'], default='mlp',
                        help="v8: da dove arriva il click alla maschera (mlp = come sempre; oracle = punto vero, solo SurgBlood)")
    # analisi (pubblicazione)
    parser.add_argument('--per_frame', action='store_true',
                        help="salva <save_path>/per_frame.csv (TP/FP/FN, errori del punto, tracking, porta LeVJEPA) per bootstrap e test appaiati")
    parser.add_argument('--levjepa_ablation', choices=['none', 'off', 'single', 'shuffle'], default='none',
                        help="solo v9: off = niente LeVJEPA; single = ogni frame da solo (niente moto); shuffle = ordine temporale casuale")
    parser.add_argument('--no_wandb', action='store_true', help="non crea la run W&B (risultati solo su log e per_frame.csv)")

    parser.parse_args()
    return parser.parse_args()



def train(Network,testpath):
    args = parser()
    print(f"Processing {testpath}.............................................................")

    # Inizializzazione W&B (salva i file temporanei su /work per non sporcare la cartella del progetto)
    run = wandb.init(
        mode="disabled" if args.no_wandb else None,
        entity="mgualtieri01-unimore",
        project="BlooDet",
        name=args.run_name,
        dir="/work/cvcs2026/blood_overflow/temp_wandb",  # Directory temporanea per i file W&B
        job_type="evaluation",
        tags=["evaluation", "SurgBlood", args.model_variant, testpath],
        config={
            "checkpoint": args.snapshot,
            "dataset": "SurgBlood",
            "split": testpath,
            "model_variant": args.model_variant,
            "img_size": args.img_size,
            "threshold": 0.5,
            "point_gate": args.point_gate,
            "soft_gate": args.soft_gate,
            "click_source": args.click_source,
            "levjepa_ablation": args.levjepa_ablation,
        }
    )

    test_dataset = CholeBPTest(args.test_data_path, mode=testpath)
    testloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)


    # Usa --snapshot se passato, altrimenti il checkpoint di default
    path = args.snapshot 
    # Architettura dal model_config.json (default Hiera-B+ per v1-v7)
    model_cfg = load_model_config(path).get('model_cfg', 'sam2_hiera_b+.yaml')
    print(f"Model config: {model_cfg}")
    # v9: LeVJEPA fusion on the point branch if the config has it (None for v1-v8, DINO)
    net = Network(model_cfg=model_cfg, levjepa=load_model_config(path).get('levjepa'))
    print(f"Checkpoint: {path}")
    net.load_state_dict(torch.load(path))
    apply_model_config(net, path, args.point_gate, args.soft_gate)
    net.predictor.click_source = args.click_source
    print(f"Click alla maschera da: {args.click_source}")
    has_levjepa = net.predictor.levjepa_fusion is not None
    if args.levjepa_ablation != 'none':
        assert has_levjepa, "--levjepa_ablation richiede un checkpoint v9"
    net.levjepa_ablation = args.levjepa_ablation
    if has_levjepa:
        print(f"LeVJEPA ablation: {args.levjepa_ablation}")
    rows = []  # --per_frame
    net.eval()
    net.cuda()


    #############################test############################################
    net.eval()
    ignore_labels = [255]
    metric = SegmentationMetric(2)

    frame_length_total = 0
    iou_list = []#iou
    dice_list = []#dice
    point_exist_TP = 0#count the TP point_exist score
    point_exist_total = 0#calculate the MPCK if the point is existed
    point_MPCK5_TP = 0
    point_MPCK10_TP = 0
    point_MPCK20_TP = 0
    empty_frames = 0      # frame senza sangue nella GT
    empty_frames_fp = 0   # ... in cui il modello predice comunque sangue (falso positivo)
    metric_blood_point = SegmentationMetric(2)    # frame con sangue E punto annotato
    metric_blood_nopoint = SegmentationMetric(2)  # frame con sangue ma SENZA punto
    n_blood_point = n_blood_nopoint = 0
    n_pred_nopoint = 0    # frame in cui lo score dice "nessun punto" (= click tolto se soft gate ON)
    pck_extra = {'heatmap': [0, 0, 0], 'fusione': [0, 0, 0]}  # v8: PCK2/5/10 delle altre letture del punto
    has_heatmap = None
    # v9: point tracking between consecutive annotated frames (pixels at 512):
    #   err  = || (p_t - p_t-1) - (g_t - g_t-1) ||   displacement error (lower = better tracking)
    #   jump = || p_t - p_t-1 ||                      how much the predicted point moves
    track = {k: {'err': 0.0, 'jump': 0.0} for k in ('MLP', 'heatmap', 'fusione')}
    track_pairs = 0
    track_gt_motion = 0.0

    with torch.no_grad():
        for step, sample in enumerate(testloader):
            images, masks, points, video_name_dict, frame_names = sample['images'], sample['masks'], sample['points'], sample['video_meta_dict'],sample['frame_names']
            sample['frame_names']
            images = images.cuda()
            images = images.view(-1, 3, 512, 512)
            shape = (512, 512)
            frame_length = images.size(0)
            if args.click_source == 'oracle':
                net.predictor.oracle_points = points.squeeze(0).float()  # punto vero per frame
            if has_levjepa:
                net.predictor.levjepa_log = {}
            video_segments = net(images)
            lj_log = net.predictor.levjepa_log if has_levjepa else None

            video_name = video_name_dict['filename_or_obj'][0]
            masks = masks.squeeze(0).cpu()
            points = points.squeeze(0).cpu()

            frame_length_total+=frame_length
            prev_pts = None  # v9 tracking: points of the previous frame (reset per video)

            for i in range(frame_length):
                # mask
                current_pred_mask = video_segments[i][1]['mask_logits'].unsqueeze(1)
                frame_name = frame_names[i][0]
                # calculate iou
                sam_pre = current_pred_mask
                sam_pre = torch.sigmoid(sam_pre)

                sam_gt = masks[i].cpu()
                sam_pre = F.interpolate(sam_pre, size=shape, mode='bilinear', align_corners=False)
                sam_pre= sam_pre.squeeze(1)


                sam_pre = (sam_pre > 0.5).float()#
                sam_gt = (sam_gt > 0.5).float()

                sam_pre = (sam_pre > 0.5).int()
                sam_gt = (sam_gt > 0.5).int()
                hist = metric.addBatch(sam_pre, sam_gt, ignore_labels)
                _p, _g = sam_pre.cpu(), sam_gt.cpu()
                row = {'video': video_name, 'frame': frame_name,
                       'tp': int((_p * _g).sum()), 'fp': int((_p * (1 - _g)).sum()),
                       'fn': int(((1 - _p) * _g).sum()), 'gt_blood': int(_g.sum() > 0),
                       'pred_blood': int(_p.sum() > 0)}
                rows.append(row)
                if sam_gt.sum() == 0:
                    empty_frames += 1
                    empty_frames_fp += int(sam_pre.sum() > 0)

                # GT
                existed_label = ( points[i][0] != 0 and points[i][1] != 0)
                # point_exist_TP
                exited_score_logits = video_segments[i][1]['object_score']
                # Apply sigmoid and convert to numpy array
                exited_score_logits = torch.sigmoid(exited_score_logits).cpu().numpy()
                # >0.5 is 1, <0.5 is 0
                existed_pred = (exited_score_logits > 0.5).astype(int)
                n_pred_nopoint += int(not existed_pred.all())
                row['has_point'] = int(bool(existed_label))
                row['exist_pred'] = int(existed_pred.all())
                if lj_log and i in lj_log:
                    row['gate_mean'] = lj_log[i]['gate'].mean().item()
                    row['ratio'] = lj_log[i]['ratio']
                    if existed_label:  # gate in the 32x32 cell of the true point
                        g = lj_log[i]['gate']
                        cx = min(int(points[i][0] * g.shape[1]), g.shape[1] - 1)
                        cy = min(int(points[i][1] * g.shape[0]), g.shape[0] - 1)
                        row['gate_pt'] = g[cy, cx].item()
                if sam_gt.sum() > 0:
                    if existed_label:
                        metric_blood_point.addBatch(sam_pre, sam_gt, ignore_labels); n_blood_point += 1
                    else:
                        metric_blood_nopoint.addBatch(sam_pre, sam_gt, ignore_labels); n_blood_nopoint += 1
                # Calculate TP
                point_exist_TP += (existed_pred == existed_label.cpu().numpy()).all()

                if not existed_label:
                    prev_pts = None
                if existed_label:
                    point_exist_total += 1

                    # point
                    pre_point = video_segments[i][1]['iou']
                    point_gt = points[i]*512
                    point_pre = pre_point*512

                    # Calculate MPCK10_TP
                    distances = torch.sqrt(torch.sum((point_gt.cpu() - point_pre.cpu()) ** 2, dim=-1))
                    row['d_mlp'] = float(distances)
                    if distances < (512*0.05):
                        point_MPCK5_TP += 1
                    if distances < (512*0.1):
                        point_MPCK10_TP += 1
                    if distances < (512*0.02):
                        point_MPCK20_TP += 1

                    # v8: stesso PCK per la heatmap e per la fusione MLP+heatmap
                    hm = video_segments[i][1].get('point_heatmap')
                    has_heatmap = hm is not None
                    if has_heatmap:
                        heat_pt, peak = decode_heatmap(hm.unsqueeze(0))
                        mlp_pt = pre_point.float().view(1, 2)
                        cur_pts = {'MLP': point_pre.float().cpu().view(2)}
                        for name, pt in (('heatmap', heat_pt), ('fusione', fuse_points(mlp_pt, heat_pt, peak))):
                            d = torch.sqrt(torch.sum((point_gt.cpu().view(1, 2) - pt.cpu() * 512) ** 2, dim=-1)).item()
                            for j, th in enumerate((0.02, 0.05, 0.10)):
                                pck_extra[name][j] += int(d < 512 * th)
                            cur_pts[name] = (pt.cpu() * 512).view(2)
                            row['d_' + ('heat' if name == 'heatmap' else 'fus')] = d
                    else:
                        cur_pts = {'MLP': point_pre.float().cpu().view(2)}
                    # v9: tracking between this frame and the previous one (both annotated)
                    gt_now = point_gt.float().cpu().view(2)
                    if prev_pts is not None:
                        dg = gt_now - prev_pts['gt']
                        track_pairs += 1
                        track_gt_motion += dg.norm().item()
                        row['gt_motion'] = dg.norm().item()
                        for k, p in cur_pts.items():
                            dp = p - prev_pts[k]
                            track[k]['err'] += (dp - dg).norm().item()
                            track[k]['jump'] += dp.norm().item()
                            kk = {'MLP': 'mlp', 'heatmap': 'heat', 'fusione': 'fus'}[k]
                            row['err_' + kk] = (dp - dg).norm().item()
                            row['jump_' + kk] = dp.norm().item()
                    prev_pts = {'gt': gt_now, **cur_pts}

    if args.per_frame:
        import csv, os
        os.makedirs(args.save_path, exist_ok=True)
        cols = ['video', 'frame', 'tp', 'fp', 'fn', 'gt_blood', 'pred_blood', 'has_point', 'exist_pred',
                'd_mlp', 'd_heat', 'd_fus', 'gt_motion', 'err_mlp', 'err_heat', 'err_fus',
                'jump_mlp', 'jump_heat', 'jump_fus', 'gate_mean', 'gate_pt', 'ratio']
        out = os.path.join(args.save_path, 'per_frame.csv')
        with open(out, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
        print(f"per_frame.csv salvato: {out} ({len(rows)} frame)")
    if has_levjepa:
        gm = [r['gate_mean'] for r in rows if 'gate_mean' in r]
        gp = [r['gate_pt'] for r in rows if 'gate_pt' in r]
        rt = [r['ratio'] for r in rows if 'ratio' in r]
        if gm:
            print(f"LeVJEPA porta: media {np.mean(gm):.3f} | nella cella del punto vero {np.mean(gp) if gp else float('nan'):.3f} "
                  f"| ||g*P||/||F_h|| {np.mean(rt):.3f}")

    # Calculate metrics
    precision_exist = point_exist_TP / frame_length_total

    print(point_exist_total)

    MPCK5 = point_MPCK5_TP / point_exist_total
    MPCK10 = point_MPCK10_TP / point_exist_total
    MPCK20 = point_MPCK20_TP / point_exist_total
    iou_scores = metric.IntersectionOverUnion()
    dice_scores = metric.DiceCoefficient()
    print(f"IoU: {iou_scores}")
    print(f"Dice: {dice_scores}")

    print("precision_exist:", precision_exist)
    print("MPCK2:", MPCK20)
    print("MPCK5:", MPCK5)
    print("MPCK10:", MPCK10)
    if has_heatmap:
        print("PCK2/5/10  MLP      : " + " / ".join(f"{100 * v:.2f}" for v in (MPCK20, MPCK5, MPCK10)))
        for name, c in pck_extra.items():
            print(f"PCK2/5/10  {name:9s}: " + " / ".join(f"{100 * v / point_exist_total:.2f}" for v in c))
    if track_pairs:
        print(f"Tracking ({track_pairs} coppie di frame consecutivi con punto; "
              f"spostamento medio del punto vero {track_gt_motion / track_pairs:.1f} px)")
        for k, v in track.items():
            if k == 'MLP' or has_heatmap:
                print(f"Tracking  {k:9s}: errore di spostamento {v['err'] / track_pairs:.1f} px | "
                      f"salto medio del punto {v['jump'] / track_pairs:.1f} px")
    print(f"Frame senza sangue: {empty_frames} | con falso positivo: {empty_frames_fp} "
          f"({100 * empty_frames_fp / max(empty_frames, 1):.1f}%)")
    def _blood(m):
        d = m.DiceCoefficient(); i = m.IntersectionOverUnion()
        return float(d[1]), float(i[1])
    if n_blood_point:
        d, i = _blood(metric_blood_point)
        print(f"Frame con sangue e punto: {n_blood_point} | Dice {d:.4f} | IoU {i:.4f}")
    if n_blood_nopoint:
        d, i = _blood(metric_blood_nopoint)
        print(f"Frame con sangue SENZA punto: {n_blood_nopoint} | Dice {d:.4f} | IoU {i:.4f}")
    print(f"Frame in cui lo score dice 'nessun punto': {n_pred_nopoint} / {frame_length_total}")

    # Log delle metriche su W&B
    iou_arr = iou_scores.detach().cpu().numpy() if torch.is_tensor(iou_scores) else np.asarray(iou_scores)
    dice_arr = dice_scores.detach().cpu().numpy() if torch.is_tensor(dice_scores) else np.asarray(dice_scores)

    iou_blood = float(iou_arr[1]) if iou_arr.ndim > 0 and len(iou_arr) > 1 else float(iou_arr)
    dice_blood = float(dice_arr[1]) if dice_arr.ndim > 0 and len(dice_arr) > 1 else float(dice_arr)
    miou = float(iou_arr.mean())
    mdice = float(dice_arr.mean())

    metrics_to_log = {
        "test/IoU_blood": iou_blood,
        "test/Dice_blood": dice_blood,
        "test/mIoU": miou,
        "test/mDice": mdice,
        "test/total_frames": frame_length_total,
    }
    # point metrics (PCK of the three readings, tracking)
    metrics_to_log.update({"test/PCK2": MPCK20, "test/PCK5": MPCK5, "test/PCK10": MPCK10,
                           "test/precision_exist": float(precision_exist)})
    if has_heatmap:
        for name, c in pck_extra.items():
            key = 'heatmap' if name == 'heatmap' else 'fusion'
            for th, v in zip((2, 5, 10), c):
                metrics_to_log[f"test/PCK{th}_{key}"] = v / point_exist_total
    if track_pairs:
        for k, v in track.items():
            if k == 'MLP' or has_heatmap:
                key = {'MLP': 'mlp', 'heatmap': 'heatmap', 'fusione': 'fusion'}[k]
                metrics_to_log[f"test/track_err_px_{key}"] = v['err'] / track_pairs
                metrics_to_log[f"test/track_jump_px_{key}"] = v['jump'] / track_pairs
    run.log(metrics_to_log)
    run.summary.update(metrics_to_log)
    run.finish()
"""
def train(Network,testpath):
    args = parser()
    print(f"Processing {testpath}.............................................................")

    test_dataset = CholeBPTest(args.test_data_path, mode=testpath)
    testloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)

    net = Network()

    path = '/work/cvcs2026/blood_overflow/weights/cholec_finetune_v1/best_finetuned_cholec.pth'
    net.load_state_dict(torch.load(path))
    net.eval()
    net.cuda()

    #############################test############################################
    ignore_labels = [255]
    metric = SegmentationMetric(2)

    frame_length_total = 0

    with torch.no_grad():
        for step, sample in enumerate(testloader):
            # Estrazione esclusiva di immagini, maschere e metadati (punti ignorati)
            images = sample['images']
            masks = sample['masks']
            video_name_dict = sample['video_meta_dict']
            frame_names = sample['frame_names']
            
            images = images.cuda()
            images = images.view(-1, 3, 512, 512)
            shape = (512, 512)
            frame_length = images.size(0)
            
            # Inferenza del modello
            video_segments = net(images)

            video_name = video_name_dict['filename_or_obj'][0]
            masks = masks.squeeze(0).cpu()

            frame_length_total += frame_length

            for i in range(frame_length):
                # Estrazione maschera predetta
                current_pred_mask = video_segments[i][1]['mask_logits'].unsqueeze(1)
                frame_name = frame_names[i][0]
                
                # Calcolo IoU e Dice
                sam_pre = current_pred_mask
                sam_pre = torch.sigmoid(sam_pre)

                sam_gt = masks[i].cpu()
                sam_pre = F.interpolate(sam_pre, size=shape, mode='bilinear', align_corners=False)
                sam_pre = sam_pre.squeeze(1)

                # Binarizzazione a soglia 0.5
                sam_pre = (sam_pre > 0.5).int()
                sam_gt = (sam_gt > 0.5).int()
                
                # Aggiunta al calcolatore di metriche
                hist = metric.addBatch(sam_pre, sam_gt, ignore_labels)

    # Stampa esclusiva delle metriche di segmentazione
    print(f"IoU: {metric.IntersectionOverUnion()}")
    print(f"Dice: {metric.DiceCoefficient()}")
"""

if __name__ == '__main__':
    # test_paths = [
    #     "testHemoSet",
    # ]
    test_paths = [
        "test",
    ]
    # test_paths = [
    #     "test751",
    # ]
    # test_paths = [
    #     "NIPSRebuttalDataset",
    # ]
    # test_paths = [
    #     "testGallbladder",
    #     "testCysticTriangle",
    #     "testVessel",
    #     "testGallbladderBed",
    # ]

    # 遍历测试路径并执行训练或测试函数
    for test_path in test_paths:
        train(network, testpath=test_path)  # 调用 train 函数