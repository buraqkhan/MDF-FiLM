"""
Multi-Dataset Fusion (MDF) Training Utilities
Based on 3DTrans: https://github.com/PJLab-ADG/3DTrans
"""
import numpy as np
import torch
import tqdm
from torch.nn.utils import clip_grad_norm_


def merge_batch_dicts(batch_1, batch_2):
    """
    Merge two collated batch dicts into a single batch for joint forward pass.

    Handles batch index offsetting for sparse tensor keys (voxel_coords, points)
    and gt_boxes re-padding. Both batches must share the same voxel_size and
    point_cloud_range (enforced by the unified MDF config).

    Args:
        batch_1: Collated batch dict from dataset 1 (e.g., Waymo)
        batch_2: Collated batch dict from dataset 2 (e.g., NuScenes)

    Returns:
        merged: Single batch dict with combined samples from both datasets
    """
    B1 = batch_1['batch_size']
    B2 = batch_2['batch_size']
    merged = {}

    # Keys where column 0 is the batch index — offset batch_2 by B1
    BATCH_INDEX_KEYS = {'voxel_coords', 'points'}
    # Keys that are concatenated directly (no batch dimension)
    CONCAT_KEYS = {'voxels', 'voxel_num_points'}
    # Keys kept as lists
    LIST_KEYS = {'frame_id', 'calib', 'metadata', 'image_paths'}

    for key in set(batch_1.keys()) | set(batch_2.keys()):
        if key == 'batch_size':
            continue

        val_1 = batch_1.get(key)
        val_2 = batch_2.get(key)

        # Skip keys only present in one batch
        if val_1 is None or val_2 is None:
            merged[key] = val_1 if val_1 is not None else val_2
            continue

        if key in BATCH_INDEX_KEYS:
            # Offset batch_2's batch index (column 0) by B1
            val_2_offset = val_2.copy()
            val_2_offset[:, 0] += B1
            merged[key] = np.concatenate([val_1, val_2_offset], axis=0)

        elif key in CONCAT_KEYS:
            merged[key] = np.concatenate([val_1, val_2], axis=0)

        elif key == 'gt_boxes':
            # Shape: (B, max_gt, C) — re-pad to shared max_gt, concat along batch dim
            max_gt = max(val_1.shape[1], val_2.shape[1])
            C = val_1.shape[-1]
            merged_gt = np.zeros((B1 + B2, max_gt, C), dtype=np.float32)
            merged_gt[:B1, :val_1.shape[1], :] = val_1
            merged_gt[B1:, :val_2.shape[1], :] = val_2
            merged[key] = merged_gt

        elif key in LIST_KEYS:
            if isinstance(val_1, list) and isinstance(val_2, list):
                merged[key] = val_1 + val_2
            else:
                merged[key] = val_1

        elif isinstance(val_1, np.ndarray) and isinstance(val_2, np.ndarray):
            # Arrays with batch dimension (B, ...) — concatenate along dim 0
            if val_1.shape[0] == B1 and val_2.shape[0] == B2:
                merged[key] = np.concatenate([val_1, val_2], axis=0)
            else:
                # No batch dim — concatenate directly
                merged[key] = np.concatenate([val_1, val_2], axis=0)

        elif isinstance(val_1, torch.Tensor) and isinstance(val_2, torch.Tensor):
            merged[key] = torch.cat([val_1, val_2], dim=0)

        else:
            # Non-array, non-list values — keep batch_1's value
            merged[key] = val_1

    merged['batch_size'] = B1 + B2
    return merged


def train_one_epoch_multi_db(model, optimizer, train_loader_1, train_loader_2, model_func, lr_scheduler,
                              accumulated_iter, optim_cfg, rank, tbar, total_it_each_epoch,
                              dataloader_iter_1, dataloader_iter_2, tb_log=None, leave_pbar=False):
    """
    Train one epoch with two dataloaders, computing merged loss.

    Args:
        model: The detection model
        optimizer: Optimizer
        train_loader_1: First dataset loader (e.g., Waymo)
        train_loader_2: Second dataset loader (e.g., NuScenes)
        model_func: Model function decorator for forward pass
        lr_scheduler: Learning rate scheduler
        accumulated_iter: Current iteration count
        optim_cfg: Optimization config
        rank: Process rank for distributed training
        tbar: Progress bar
        total_it_each_epoch: Total iterations per epoch
        dataloader_iter_1: Iterator for first loader
        dataloader_iter_2: Iterator for second loader
        tb_log: Tensorboard logger
        leave_pbar: Whether to leave progress bar after completion

    Returns:
        accumulated_iter: Updated iteration count
    """
    if total_it_each_epoch == len(train_loader_1):
        dataloader_iter_1 = iter(train_loader_1)

    if rank == 0:
        pbar = tqdm.tqdm(total=total_it_each_epoch, leave=leave_pbar, desc='train', dynamic_ncols=True)

    for cur_it in range(total_it_each_epoch):
        # Load batch from first dataset
        try:
            batch_1 = next(dataloader_iter_1)
        except StopIteration:
            dataloader_iter_1 = iter(train_loader_1)
            batch_1 = next(dataloader_iter_1)

        # Load batch from second dataset
        try:
            batch_2 = next(dataloader_iter_2)
        except StopIteration:
            dataloader_iter_2 = iter(train_loader_2)
            batch_2 = next(dataloader_iter_2)

        lr_scheduler.step(accumulated_iter)

        try:
            cur_lr = float(optimizer.lr)
        except:
            cur_lr = optimizer.param_groups[0]['lr']

        if tb_log is not None:
            tb_log.add_scalar('meta_data/learning_rate', cur_lr, accumulated_iter)

        model.train()
        optimizer.zero_grad()

        # Merge both batches into a single batch for joint forward pass
        merged_batch = merge_batch_dicts(batch_1, batch_2)
        loss, tb_dict, disp_dict = model_func(model, merged_batch)
        loss.backward()

        clip_grad_norm_(model.parameters(), optim_cfg.GRAD_NORM_CLIP)
        optimizer.step()

        accumulated_iter += 1
        disp_dict.update({'loss': loss.item(), 'lr': cur_lr})

        if rank == 0:
            pbar.update()
            pbar.set_postfix(dict(total_it=accumulated_iter))
            tbar.set_postfix(disp_dict)
            tbar.refresh()

            if tb_log is not None:
                tb_log.add_scalar('train/loss', loss.item(), accumulated_iter)
                for key, val in tb_dict.items():
                    tb_log.add_scalar('train/' + key, val, accumulated_iter)

    if rank == 0:
        pbar.close()
    return accumulated_iter


def train_multi_db_model(model, optimizer, train_loader_1, train_loader_2, model_func, lr_scheduler,
                         optim_cfg, start_epoch, total_epochs, start_iter, rank, tb_log, ckpt_save_dir,
                         sampler_1=None, sampler_2=None, lr_warmup_scheduler=None, ckpt_save_interval=1,
                         max_ckpt_save_num=50, merge_all_iters_to_one_epoch=False, logger=None,
                         logger_iter_interval=50, ckpt_save_time_interval=300, use_logger_to_record=True,
                         show_gpu_stat=False, use_amp=False, cfg=None):
    """
    Train model with two datasets using merged loss approach.
    """
    accumulated_iter = start_iter

    # Calculate total iterations per epoch (max of both loaders)
    total_it_each_epoch = max(len(train_loader_1), len(train_loader_2))
    if merge_all_iters_to_one_epoch:
        total_it_each_epoch = len(train_loader_1)

    dataloader_iter_1 = iter(train_loader_1)
    dataloader_iter_2 = iter(train_loader_2)

    with tqdm.trange(start_epoch, total_epochs, desc='epochs', dynamic_ncols=True, leave=(rank == 0)) as tbar:
        for cur_epoch in tbar:
            # Set epoch for samplers (for distributed training)
            if sampler_1 is not None:
                sampler_1.set_epoch(cur_epoch)
            if sampler_2 is not None:
                sampler_2.set_epoch(cur_epoch)

            # Train one epoch
            accumulated_iter = train_one_epoch_multi_db(
                model=model,
                optimizer=optimizer,
                train_loader_1=train_loader_1,
                train_loader_2=train_loader_2,
                model_func=model_func,
                lr_scheduler=lr_scheduler,
                accumulated_iter=accumulated_iter,
                optim_cfg=optim_cfg,
                rank=rank,
                tbar=tbar,
                total_it_each_epoch=total_it_each_epoch,
                dataloader_iter_1=dataloader_iter_1,
                dataloader_iter_2=dataloader_iter_2,
                tb_log=tb_log,
                leave_pbar=(cur_epoch + 1 == total_epochs)
            )

            # Save checkpoint
            trained_epoch = cur_epoch + 1
            if trained_epoch % ckpt_save_interval == 0 and rank == 0:
                ckpt_list = glob.glob(str(ckpt_save_dir / 'checkpoint_epoch_*.pth'))
                ckpt_list.sort(key=os.path.getmtime)

                if len(ckpt_list) >= max_ckpt_save_num:
                    for cur_ckpt in ckpt_list[:-max_ckpt_save_num + 1]:
                        os.remove(cur_ckpt)

                ckpt_name = ckpt_save_dir / ('checkpoint_epoch_%d.pth' % trained_epoch)
                save_checkpoint(
                    checkpoint_state(model, optimizer, trained_epoch, accumulated_iter), filename=ckpt_name
                )

                if logger is not None:
                    logger.info(f'Saved checkpoint to {ckpt_name}')


def checkpoint_state(model, optimizer=None, epoch=None, it=None):
    """Create checkpoint state dict."""
    optim_state = optimizer.state_dict() if optimizer is not None else None
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()
    return {
        'epoch': epoch,
        'it': it,
        'model_state': model_state,
        'optimizer_state': optim_state
    }


def save_checkpoint(state, filename='checkpoint'):
    """Save checkpoint to file."""
    filename = str(filename)
    if not filename.endswith('.pth'):
        filename += '.pth'
    torch.save(state, filename)


# Import required modules at module level for checkpoint saving
import glob
import os
