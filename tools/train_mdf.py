"""
Multi-Dataset Fusion (MDF) Training Script
Based on 3DTrans direct merging approach: trains on two datasets with merged loss.
https://github.com/PJLab-ADG/3DTrans
"""
import _init_path
import argparse
import datetime
import glob
import os
from pathlib import Path
from test import repeat_eval_ckpt

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_mdf_utils import train_multi_db_model


def parse_config():
    parser = argparse.ArgumentParser(description='Multi-Dataset Fusion Training')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for training')

    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for training')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='number of epochs to train for')
    parser.add_argument('--workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this experiment')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to start from')
    parser.add_argument('--pretrained_model', type=str, default=None, help='pretrained_model')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--tcp_port', type=int, default=18888, help='tcp port for distrbuted training')
    parser.add_argument('--sync_bn', action='store_true', default=False, help='whether to use sync bn')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='')
    parser.add_argument('--ckpt_save_interval', type=int, default=1, help='number of training epochs')
    parser.add_argument('--local_rank', type=int, default=None, help='local rank for distributed training')
    parser.add_argument('--max_ckpt_save_num', type=int, default=30, help='max number of saved checkpoint')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER,
                        help='set extra config keys if needed')

    parser.add_argument('--max_waiting_mins', type=int, default=0, help='max waiting minutes')
    parser.add_argument('--start_epoch', type=int, default=0, help='')
    parser.add_argument('--num_epochs_to_eval', type=int, default=0, help='number of checkpoints to be evaluated')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='')

    parser.add_argument('--use_tqdm_to_record', action='store_true', default=False,
                        help='if True, the intermediate losses will not be logged to file, only tqdm will be used')
    parser.add_argument('--logger_iter_interval', type=int, default=50, help='')
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300, help='in terms of seconds')
    parser.add_argument('--wo_gpu_stat', action='store_true', help='')
    parser.add_argument('--use_amp', action='store_true', help='use mix precision training')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    # Handle both relative (cfgs/...) and absolute (/path/to/tools/cfgs/...) cfg_file paths
    cfg_file_parts = args.cfg_file.replace('\\', '/').split('/')
    if 'cfgs' in cfg_file_parts:
        cfgs_idx = len(cfg_file_parts) - 1 - cfg_file_parts[::-1].index('cfgs')
        cfg.EXP_GROUP_PATH = '/'.join(cfg_file_parts[cfgs_idx:-1])
    else:
        cfg.EXP_GROUP_PATH = '/'.join(cfg_file_parts[1:-1])

    args.use_amp = args.use_amp or cfg.OPTIMIZATION.get('USE_AMP', False)

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()

    # Check if multi-db is enabled
    if not cfg.get('DATA_CONFIG_SRC_2', None):
        raise ValueError("DATA_CONFIG_SRC_2 must be defined in config for MDF training. "
                        "Use train.py for single-dataset training.")

    if args.launcher == 'none':
        dist_train = False
        total_gpus = 1
    else:
        if args.local_rank is None:
            args.local_rank = int(os.environ.get('LOCAL_RANK', '0'))

        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, 'Batch size should match the number of gpus'
        args.batch_size = args.batch_size // total_gpus

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    if args.fix_random_seed:
        common_utils.set_random_seed(666 + cfg.LOCAL_RANK)

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    log_file = output_dir / ('train_%s.log' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # Log to file
    logger.info('**********************Start MDF Training**********************')
    logger.info('Multi-Dataset Fusion: Two dataloaders with merged loss')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('Training in distributed mode : total_batch_size: %d' % (total_gpus * args.batch_size))
    else:
        logger.info('Training with a single process')

    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    tb_log = SummaryWriter(log_dir=str(output_dir / 'tensorboard')) if cfg.LOCAL_RANK == 0 else None

    # ==================== Build Dataset 1 (e.g., Waymo) ====================
    logger.info("----------- Loading Dataset 1 (Primary) -----------")
    logger.info(f'Class names: {cfg.CLASS_NAMES}')

    source_set_1, source_loader_1, source_sampler_1 = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train,
        workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        seed=666 if args.fix_random_seed else None
    )
    logger.info(f'Dataset 1: {len(source_set_1)} samples')

    # ==================== Build Dataset 2 (e.g., NuScenes) ====================
    logger.info("----------- Loading Dataset 2 (Secondary) -----------")
    class_names_2 = cfg.DATA_CONFIG_SRC_2.CLASS_NAMES
    logger.info(f'Class names: {class_names_2}')

    source_set_2, source_loader_2, source_sampler_2 = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG_SRC_2,
        class_names=class_names_2,
        batch_size=args.batch_size,
        dist=dist_train,
        workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        seed=666 if args.fix_random_seed else None
    )
    logger.info(f'Dataset 2: {len(source_set_2)} samples')

    logger.info("----------- Create network & optimizer -----------")

    # Build model with first dataset (primary)
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=source_set_1)
    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # Load checkpoint if available
    start_epoch = it = 0
    last_epoch = -1
    if args.pretrained_model is not None:
        model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=dist_train, optimizer=optimizer,
                                                           logger=logger)
        last_epoch = start_epoch + 1
    else:
        ckpt_list = glob.glob(str(ckpt_dir / '*.pth'))

        if len(ckpt_list) > 0:
            ckpt_list.sort(key=os.path.getmtime)
            while len(ckpt_list) > 0:
                try:
                    it, start_epoch = model.load_params_with_optimizer(
                        ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger
                    )
                    last_epoch = start_epoch + 1
                    break
                except:
                    ckpt_list = ckpt_list[:-1]

    model.train()
    if dist_train:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()])
    logger.info(f'----------- Model {cfg.MODEL.NAME} created, param count: {sum([m.numel() for m in model.parameters()])} -----------')
    logger.info(model)

    # Calculate total iterations per epoch (use max of both loaders)
    total_iters_each_epoch = max(len(source_loader_1), len(source_loader_2))
    logger.info(f'Total iterations per epoch: {total_iters_each_epoch} (loader1: {len(source_loader_1)}, loader2: {len(source_loader_2)})')

    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=total_iters_each_epoch, total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION
    )

    # ==================== Start Training ====================
    logger.info('**********************Start MDF training %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    logger.info(f'Loss weight for dataset 2: {cfg.OPTIMIZATION.get("DB_2_W", 1.0)}')

    train_multi_db_model(
        model=model,
        optimizer=optimizer,
        train_loader_1=source_loader_1,
        train_loader_2=source_loader_2,
        model_func=model_fn_decorator(),
        lr_scheduler=lr_scheduler,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        tb_log=tb_log,
        ckpt_save_dir=ckpt_dir,
        sampler_1=source_sampler_1,
        sampler_2=source_sampler_2,
        lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        logger=logger,
        logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval,
        use_logger_to_record=not args.use_tqdm_to_record,
        show_gpu_stat=not args.wo_gpu_stat,
        use_amp=args.use_amp,
        cfg=cfg
    )

    # Clean up shared memory if used
    if hasattr(source_set_1, 'use_shared_memory') and source_set_1.use_shared_memory:
        source_set_1.clean_shared_memory()
    if hasattr(source_set_2, 'use_shared_memory') and source_set_2.use_shared_memory:
        source_set_2.clean_shared_memory()

    logger.info('**********************End MDF training %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    # ==================== Evaluation ====================
    eval_model = model.module if dist_train else model
    args.start_epoch = max(args.epochs - args.num_epochs_to_eval, 0)

    # --- Evaluate on Dataset 1 (Primary, e.g. Waymo) ---
    logger.info('**********************Start evaluation on Dataset 1 %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    _, test_loader_1, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers, logger=logger, training=False
    )
    eval_output_dir_1 = output_dir / 'eval' / 'eval_with_train' / 'dataset_1'
    eval_output_dir_1.mkdir(parents=True, exist_ok=True)

    repeat_eval_ckpt(
        eval_model, test_loader_1, args, eval_output_dir_1, logger, ckpt_dir,
        dist_test=dist_train
    )
    logger.info('**********************End evaluation on Dataset 1**********************')

    # --- Evaluate on Dataset 2 (Secondary, e.g. NuScenes) ---
    logger.info('**********************Start evaluation on Dataset 2 %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    _, test_loader_2, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG_SRC_2,
        class_names=cfg.DATA_CONFIG_SRC_2.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers, logger=logger, training=False
    )
    eval_output_dir_2 = output_dir / 'eval' / 'eval_with_train' / 'dataset_2'
    eval_output_dir_2.mkdir(parents=True, exist_ok=True)

    repeat_eval_ckpt(
        eval_model, test_loader_2, args, eval_output_dir_2, logger, ckpt_dir,
        dist_test=dist_train
    )
    logger.info('**********************End evaluation on Dataset 2**********************')


if __name__ == '__main__':
    main()
