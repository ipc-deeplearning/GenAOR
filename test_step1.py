from __future__ import absolute_import, division, print_function, unicode_literals
import os
import sys
import random
import argparse
import copy
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
from torch.multiprocessing import Process
from logger import Logger
# from distributed_util import init_processes
# from corruption import build_corruption
# from dataset import imagenet
from irsb import Runner, download_ckpt
import colored_traceback.always
from ipdb import set_trace as debug
from dataset.create_dataset import IRSBImgDataset
import yaml
import torchvision.transforms as transforms
import shutil
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
from dataset.create_dataset import custom_collate_fn

RESULT_DIR = Path("results")

def create_training_options():
    parser = argparse.ArgumentParser()
    # --------------- basic ---------------
    parser.add_argument("--name",       type=str,   default="test",         help="experiment ID")
    parser.add_argument("--dataset",    type=str,   default="MoNuSeg",      help="dataset name")
    #{"ShanghaiTech_Dense","ShanghaiTech_Sparse","MoNuSeg","TXL_PBC","RSNA_PBAC","IMDB_WIKI",
    # "microCO_24k","KonIQ_10k","KADID_10k"}
    network_path = None
    parser.add_argument("--load_step1", type=Path,  default=None,   help="load network checkpoint name")
    parser.add_argument("--split",      type=float, default=0.99,           help="split ratio")
    parser.add_argument("--val_feq",    type=int,   default=1000,           help="validation frequency")
    parser.add_argument("--val_ceil",   type=int,   default=100,            help="validation number ceil") 
    parser.add_argument("--val_num",    type=int,   default=4,              help="number of saving validation images")
    parser.add_argument("--confidence", type=int,   default=1,              help="caculate confidence")
    parser.add_argument("--ckpt",       type=str,   default=None,           help="resumed checkpoint name")
    # --------------- SB model ---------------
    parser.add_argument("--t0",         type=float, default=1e-4,           help="sigma start time in network parametrization")
    parser.add_argument("--T",          type=float, default=1.,             help="sigma end time in network parametrization")
    parser.add_argument("--interval",   type=int,   default=1000,           help="number of interval")
    parser.add_argument("--beta-max",   type=float, default=0.3,            help="max diffusion for the diffusion model")
    parser.add_argument("--cond-x1",    action="store_true",                help="conditional the network on degraded images")
    parser.add_argument("--ot-ode",     action="store_true",                help="use OT-ODE model")
    parser.add_argument("--clip-denoise",action="store_true",               help="clamp predicted image to [-1,1] at each")
    # --------------- optimizer and loss ---------------
    parser.add_argument("--iter",       type=int,   default=10000,          help="training iteration")
    parser.add_argument("--batch-size", type=int,   default=1,              help="batch size")
    parser.add_argument("--lr",         type=float, default=5e-5,           help="learning rate")
    parser.add_argument("--lr-gamma",   type=float, default=0.99,           help="learning rate decay ratio")
    parser.add_argument("--lr-step",    type=int,   default=1000,           help="learning rate decay step size")
    parser.add_argument("--l2-norm",    type=float, default=0.0)
    parser.add_argument("--ema",        type=float, default=0.99)
    # --------------- path and logging ---------------

    opt = parser.parse_args()

    opt.device='cuda'
    opt.use_fp16 = False # disable fp16 for training 

    opt.ckpt_path = RESULT_DIR / opt.dataset / opt.name / f"test_step1_{network_path.stem}"
    if os.path.exists(opt.ckpt_path):
        shutil.rmtree(opt.ckpt_path)
    os.makedirs(opt.ckpt_path, exist_ok=True)
    opt.load = opt.load_step1

    return opt

def main(opt):
    now = datetime.now().strftime("%Y%m%d%H%M")
    log_path = os.path.join("log", now+"_test_step1_"+opt.dataset)
    log = Logger(log_dir=log_path)
    log.info("=======================================================")
    log.info(f"                IRSB Testing Step 1")
    log.info("=======================================================")
    log.info("Command used:\n{}".format(" ".join(sys.argv)))
    log.info(f"Experiment ID: {opt.dataset}")

    with open("dataset/dataset_path.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    dataset = IRSBImgDataset(config[opt.dataset+"_test"]["dataset"],
                            target_param=config[opt.dataset+"_test"]["target_param"],
                            target_range=config[opt.dataset+"_test"][config[opt.dataset+"_test"]["target_param"]]["target_range"],
                            transform_target=transforms.Resize((256, 256)),
                            transform_mask=transforms.Resize((256, 256)),
                            transform_prior=transforms.Resize((256, 256)),
                            logger=log)
    if len(dataset) > opt.val_ceil:
        dataset, _ = dataset.split(opt.val_ceil/len(dataset),shuffle=False)
    
    dataset_loader = DataLoader(
            dataset,
            batch_size=opt.batch_size,
            shuffle=False,
            drop_last=False,
            pin_memory=False,
            collate_fn=custom_collate_fn
        )

    run = Runner(opt, log)
    run.val_id = np.random.choice(len(dataset)-1, opt.val_num, replace=False)
    run.evaluation(opt, val_loader=dataset_loader, confidence=opt.confidence)
    log.info("Finish!")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    opt = create_training_options()
    main(opt)
    