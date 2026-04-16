import logging
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval, R1_mAP
from torch.cuda import amp
import torch.distributed as dist
from layers.supcontrast import SupConLoss
import shutil
from datetime import datetime


def rename_output_dir_with_map(cfg, mAP, logger):
    """
    Rename output directory to mAP_timestamp format when mAP is updated.
    """
    try:
        old_output_dir = cfg.OUTPUT_DIR
        base_dir = os.path.dirname(old_output_dir)
        
        # Extract timestamp from current directory name
        # Format can be: YYYYMMDD_HHMMSS or mAP_YYYYMMDD_HHMMSS (e.g., 85.23_20231216_143022)
        dir_name = os.path.basename(old_output_dir)
        
        # Try to extract timestamp from directory name
        # Check if it's in format: mAP_YYYYMMDD_HHMMSS (e.g., 85.23_20231216_143022)
        parts = dir_name.split('_')
        timestamp = None
        
        # Look for timestamp pattern: YYYYMMDD_HHMMSS (17 chars: 8_6)
        for i in range(len(parts) - 1):
            if len(parts[i]) == 8 and len(parts[i+1]) == 6:
                # Check if parts are numeric (timestamp format)
                if parts[i].isdigit() and parts[i+1].isdigit():
                    timestamp = f"{parts[i]}_{parts[i+1]}"
                    break
        
        # If no timestamp found, check if directory name is just timestamp
        if timestamp is None and len(dir_name) == 17 and dir_name[8] == '_' and dir_name.replace('_', '').isdigit():
            timestamp = dir_name
        elif timestamp is None:
            # Use current time if no timestamp found
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Format mAP as percentage with 2 decimal places (e.g., 0.8523 -> 85.23)
        map_str = f"{mAP * 100:.2f}"
        new_dir_name = f"mambapro_{map_str}_{timestamp}"
        new_output_dir = os.path.join(base_dir, new_dir_name)
        
        # Only rename if the new name is different
        if old_output_dir != new_output_dir and os.path.exists(old_output_dir):
            # Move the directory
            shutil.move(old_output_dir, new_output_dir)
            
            # Update cfg.OUTPUT_DIR
            cfg.defrost()
            cfg.OUTPUT_DIR = new_output_dir
            cfg.freeze()
            
            # Update logger file handler
            for handler in logger.handlers:
                if isinstance(handler, logging.FileHandler):
                    old_path = handler.baseFilename
                    new_path = os.path.join(new_output_dir, os.path.basename(old_path))
                    handler.close()
                    logger.removeHandler(handler)
                    # Create new file handler
                    new_handler = logging.FileHandler(new_path, mode='a')
                    new_handler.setLevel(logging.DEBUG)
                    formatter = logging.Formatter("%(asctime)s %(name)s %(levelname)s: %(message)s")
                    new_handler.setFormatter(formatter)
                    logger.addHandler(new_handler)
                    break
            
            logger.info(f"Output directory renamed to: {new_output_dir}")
            return new_output_dir
    except Exception as e:
        logger.warning(f"Failed to rename output directory: {e}")
    return cfg.OUTPUT_DIR


def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             val_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_query, local_rank):
    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS
    logging.getLogger().setLevel(logging.INFO)
    logger = logging.getLogger("MambaPro.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None
    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1 and cfg.MODEL.DIST_TRAIN:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank],
                                                              find_unused_parameters=True)

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    # Handle both tuple and string formats for DATASETS.NAMES
    dataset_name = cfg.DATASETS.NAMES
    if isinstance(dataset_name, tuple):
        dataset_name = dataset_name[0]
    if dataset_name == "MSVR310":
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    else:
        evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler()
    # train
    best_index = {'mAP': 0, "Rank-1": 0, 'Rank-5': 0, 'Rank-10': 0}
    for epoch in range(1, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        scheduler.step(epoch)
        model.train()
        for n_iter, (img, vid, target_cam, target_view, _) in enumerate(train_loader):
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            img = {'RGB': img['RGB'].to(device),
                   'NI': img['NI'].to(device),
                   'TI': img['TI'].to(device)}
            target = vid.to(device)
            target_cam = target_cam.to(device)
            target_view = target_view.to(device)
            with amp.autocast(enabled=True):
                output = model(img, label=target, cam_label=target_cam, view_label=target_view)
                # 最后一个元素是 moe_loss（可能为 None），独立处理
                moe_loss = output[-1]
                output = output[:-1]
                loss = 0
                index = len(output)
                for i in range(0, index, 2):
                    loss_tmp = loss_fn(score=output[i], feat=output[i + 1], target=target, target_cam=target_cam)
                    loss = loss + loss_tmp
                if moe_loss is not None:
                    loss = loss + moe_loss

            if (n_iter + 1) % log_period == 0:
                _bb = model.module.BACKBONE if hasattr(model, "module") else getattr(model, "BACKBONE", None)
                if _bb is not None and getattr(_bb, "current_expert_weights", None) is not None:
                    with torch.no_grad():
                        _ew = _bb.current_expert_weights.mean(dim=0).cpu()
                        _ws = " | ".join(["E%d:%.3f" % (i, _ew[i].item()) for i in range(len(_ew))])
                        _ml = moe_loss.item() if moe_loss is not None else 0.0
                        logger.info("[MoE] Epoch[%d] Iter[%d/%d] Weights:[%s] Loss:%.4f" % (epoch, n_iter+1, len(train_loader), _ws, _ml))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()
            if isinstance(output, list):
                acc = (output[0][0].max(1)[1] == target).float().mean()
            else:
                acc = (output[0].max(1)[1] == target).float().mean()

            loss_meter.update(loss.item(), img['RGB'].shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                # print(scheduler._get_lr(epoch))
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, acc_meter.avg, scheduler._get_lr(epoch)[0]))

        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)
        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                        .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                if dist.get_rank() == 0:
                    model.eval()
                    for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                        with torch.no_grad():
                            img = {'RGB': img['RGB'].to(device),
                                   'NI': img['NI'].to(device),
                                   'TI': img['TI'].to(device)}
                            camids = camids.to(device)
                            target_view = target_view.to(device)
                            feat = model(img, cam_label=camids, view_label=target_view)
                            if dataset_name == "MSVR310":
                                evaluator.update((feat, vid, camid, target_view, _))
                            else:
                                evaluator.update((feat, vid, camid))
                    cmc, mAP, _, _, _, _, _ = evaluator.compute()
                    logger.info("Validation Results - Epoch: {}".format(epoch))
                    logger.info("mAP: {:.1%}".format(mAP))
                    for r in [1, 5, 10]:
                        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                    torch.cuda.empty_cache()
            else:
                model.eval()
                for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                    with torch.no_grad():
                        img = {'RGB': img['RGB'].to(device),
                               'NI': img['NI'].to(device),
                               'TI': img['TI'].to(device)}
                        camids = camids.to(device)
                        scenceids = target_view
                        target_view = target_view.to(device)
                        feat = model(img, cam_label=camids, view_label=target_view)
                        if dataset_name == "MSVR310":
                            evaluator.update((feat, vid, camid, scenceids, _))
                        else:
                            evaluator.update((feat, vid, camid))
                cmc, mAP, _, _, _, _, _ = evaluator.compute()
                logger.info("Validation Results - Epoch: {}".format(epoch))
                logger.info("mAP: {:.1%}".format(mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
                if mAP >= best_index['mAP']:
                    best_index['mAP'] = mAP
                    best_index['Rank-1'] = cmc[0]
                    best_index['Rank-5'] = cmc[4]
                    best_index['Rank-10'] = cmc[9]
                    torch.save(model.state_dict(),
                               os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + 'best.pth'))
                    # Rename output directory with new mAP
                    rename_output_dir_with_map(cfg, mAP, logger)
                logger.info("Best mAP: {:.1%}".format(best_index['mAP']))
                logger.info("Best Rank-1: {:.1%}".format(best_index['Rank-1']))
                logger.info("Best Rank-5: {:.1%}".format(best_index['Rank-5']))
                logger.info("Best Rank-10: {:.1%}".format(best_index['Rank-10']))
                _bb = model.module.BACKBONE if hasattr(model, 'module') else getattr(model, 'BACKBONE', None)
                if _bb is not None and getattr(_bb, 'current_expert_weights', None) is not None:
                    with torch.no_grad():
                        _ew = _bb.current_expert_weights.mean(dim=0).cpu()
                        parts = ['E%d:%.3f' % (i, _ew[i].item()) for i in range(len(_ew))]
                        _ws = ' | '.join(parts)
                        logger.info('[MoE-Val] Epoch[%d] ExpertWeights:[%s]' % (epoch, _ws))
                torch.cuda.empty_cache()


def do_inference(cfg,
                 model,
                 val_loader,
                 num_query):
    device = "cuda"
    logger = logging.getLogger("MambaPro.test")
    logger.info("Enter inferencing")

    # Handle both tuple and string formats for DATASETS.NAMES
    dataset_name = cfg.DATASETS.NAMES
    if isinstance(dataset_name, tuple):
        dataset_name = dataset_name[0]

    if dataset_name == "MSVR310":
        evaluator = R1_mAP(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
        evaluator.reset()
    else:
        evaluator = R1_mAP_eval(num_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
        evaluator.reset()
    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()
    img_path_list = []
    for n_iter, (img, pid, camid, camids, target_view, imgpath) in enumerate(val_loader):
        with torch.no_grad():
            img = {'RGB': img['RGB'].to(device),
                   'NI': img['NI'].to(device),
                   'TI': img['TI'].to(device)}
            camids = camids.to(device)
            scenceids = target_view
            target_view = target_view.to(device)
            feat = model(img, cam_label=camids, view_label=target_view)
            if dataset_name == "MSVR310":
                evaluator.update((feat, pid, camid, scenceids, imgpath))
            else:
                evaluator.update((feat, pid, camid))
            img_path_list.extend(imgpath)

    cmc, mAP, _, _, _, _, _ = evaluator.compute()
    logger.info("Validation Results ")
    logger.info("mAP: {:.1%}".format(mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, cmc[r - 1]))
    return cmc[0], cmc[4]
