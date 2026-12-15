"""
COCO val2017 evaluation (mAP) for the official EMS-YOLO EMS-ResNet34 model.

The val.py in the official repository is configured for the Gen1 dataset
(2 classes, event input). This script evaluates the COCO model using the
repository's own data loader, model loader, NMS and metric functions, with the
settings used during the authors' training (conf 0.001, IoU 0.6, size 640).
Results are also computed with the official COCO API (pycocotools).

Usage (inside the EMS-YOLO folder, after apply_fixes.py):
    python eval_coco.py --data /content/coco/val2017.txt --weights weights/best.pt
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

import models.common as common
from models.common import DetectMultiBackend
from utils.datasets import create_dataloader
from utils.general import (check_img_size, coco80_to_coco91_class, non_max_suppression,
                           scale_coords, xywh2xyxy, xyxy2xywh)
from utils.metrics import ap_per_class, box_iou

ROAD_CLASSES = ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck', 'traffic light']


def process_batch(detections, labels, iouv):
    """Mark each detection as correct or not at IoU thresholds 0.5:0.95."""
    correct = torch.zeros(detections.shape[0], iouv.shape[0], dtype=torch.bool, device=iouv.device)
    iou = box_iou(labels[:, 1:], detections[:, :4])
    x = torch.where((iou >= iouv[0]) & (labels[:, 0:1] == detections[:, 5]))
    if x[0].shape[0]:
        matches = torch.cat((torch.stack(x, 1), iou[x[0], x[1]][:, None]), 1).cpu().numpy()
        if x[0].shape[0] > 1:
            matches = matches[matches[:, 2].argsort()[::-1]]
            matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
            matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
        matches = torch.tensor(matches, device=iouv.device)
        correct[matches[:, 1].long()] = matches[:, 2:3] >= iouv
    return correct


@torch.no_grad()
def main(opt):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = DetectMultiBackend(opt.weights, device=device)
    model.model.float().eval()
    stride = int(max(model.stride)) if hasattr(model.stride, '__len__') else int(model.stride)
    imgsz = check_img_size(opt.imgsz, s=stride)
    names = dict(enumerate(model.names)) if isinstance(model.names, (list, tuple)) else model.names
    print(f'Model: {opt.weights} | time steps: {common.time_window} | image size: {imgsz} | device: {device}')

    loader = create_dataloader(opt.data, imgsz, opt.batch_size, stride, pad=0.5, rect=True,
                               workers=opt.workers, prefix='val: ')[0]

    iouv = torch.linspace(0.5, 0.95, 10, device=device)
    niou = iouv.numel()
    class_map = coco80_to_coco91_class()
    stats, jdict, seen = [], [], 0

    for im, targets, paths, shapes in tqdm(loader, desc='Testing'):
        im = im.to(device).float() / 255
        targets = targets.to(device)
        nb, _, h, w = im.shape
        out = model(im)
        targets[:, 2:] *= torch.tensor([w, h, w, h], device=device)
        out = non_max_suppression(out, conf_thres=opt.conf_thres, iou_thres=opt.iou_thres, max_det=300)

        for si, pred in enumerate(out):
            labels = targets[targets[:, 0] == si, 1:]
            nl = len(labels)
            tcls = labels[:, 0].tolist() if nl else []
            path, shape = Path(paths[si]), shapes[si][0]
            seen += 1
            if len(pred) == 0:
                if nl:
                    stats.append((torch.zeros(0, niou, dtype=torch.bool), torch.Tensor(), torch.Tensor(), tcls))
                continue
            predn = pred.clone()
            scale_coords(im[si].shape[1:], predn[:, :4], shape, shapes[si][1])
            if nl:
                tbox = xywh2xyxy(labels[:, 1:5])
                scale_coords(im[si].shape[1:], tbox, shape, shapes[si][1])
                correct = process_batch(predn, torch.cat((labels[:, 0:1], tbox), 1), iouv)
            else:
                correct = torch.zeros(pred.shape[0], niou, dtype=torch.bool)
            stats.append((correct.cpu(), pred[:, 4].cpu(), pred[:, 5].cpu(), tcls))

            if path.stem.isnumeric():  # COCO-format results for pycocotools
                box = xyxy2xywh(predn[:, :4])
                box[:, :2] -= box[:, 2:] / 2
                for p, b in zip(predn.tolist(), box.tolist()):
                    jdict.append({'image_id': int(path.stem), 'category_id': class_map[int(p[5])],
                                  'bbox': [round(x, 3) for x in b], 'score': round(p[4], 5)})

    stats = [np.concatenate(x, 0) for x in zip(*stats)]
    p, r, ap, f1, ap_class = ap_per_class(*stats, names=names)
    ap50, ap5095 = ap[:, 0], ap.mean(1)
    nt = np.bincount(stats[3].astype(np.int64), minlength=len(names))

    print('\n' + '=' * 72)
    print(f'{"Class":>15}{"Images":>9}{"Objects":>9}{"P":>8}{"R":>8}{"mAP@0.5":>10}{"mAP@.5:.95":>12}')
    print(f'{"all":>15}{seen:>9}{nt.sum():>9}{p.mean():>8.3f}{r.mean():>8.3f}{ap50.mean():>10.3f}{ap5095.mean():>12.3f}')
    print('-' * 72 + '\nRoad-user classes:')
    for i, c in enumerate(ap_class):
        if names[c] in ROAD_CLASSES:
            print(f'{names[c]:>15}{seen:>9}{nt[c]:>9}{p[i]:>8.3f}{r[i]:>8.3f}{ap50[i]:>10.3f}{ap5095[i]:>12.3f}')
    print('=' * 72)
    print(f'Paper (Su et al., 2023), EMS-ResNet34 on COCO: mAP@0.5 = 0.501, mAP@0.5:0.95 = 0.310')

    # Official COCO API evaluation
    ann = Path(opt.data).parent / 'annotations' / 'instances_val2017.json'
    if jdict and ann.exists():
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
            json.dump(jdict, open('ems_yolo_predictions.json', 'w'))
            gt = COCO(str(ann))
            dt = gt.loadRes('ems_yolo_predictions.json')
            e = COCOeval(gt, dt, 'bbox')
            e.params.imgIds = [int(Path(x).stem) for x in loader.dataset.img_files]
            e.evaluate(); e.accumulate()
            print('\nOfficial COCO tool (pycocotools):')
            e.summarize()
        except Exception as ex:
            print(f'pycocotools step skipped: {ex}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='/content/coco/val2017.txt', help='list of validation images')
    ap.add_argument('--weights', default='weights/best.pt')
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--conf-thres', type=float, default=0.001)
    ap.add_argument('--iou-thres', type=float, default=0.6)
    main(ap.parse_args())
