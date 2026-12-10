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

RESULT_DIR = Path("results")

def create_training_options():
    parser = argparse.ArgumentParser()
    # --------------- basic ---------------
    parser.add_argument("--name",       type=str,   default="MELT1",         help="experiment ID")
    parser.add_argument("--dataset",    type=str,   default="ShanghaiTech_Dense256",      help="dataset name")
    #{"ShanghaiTech_Dense","ShanghaiTech_Sparse","MoNuSeg","TXL_PBC","RSNA_PBAC","IMDB_WIKI",
    # "microCO_24k","KonIQ_10k","KADID_10k","AADB","ICAA_17k","ShanghaiTech_Dense256"}
    parser.add_argument("--split",      type=float, default=0.98,           help="split ratio")
    parser.add_argument("--val_feq",    type=int,   default=2000,           help="validation frequency")
    parser.add_argument("--val_ceil",   type=int,   default=20,             help="validation number ceil") 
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
    # --------------- melt ---------------
    parser.add_argument("--eval-stop",  type=bool,   default=True,         help="stop evaluation during training")
    parser.add_argument("--A1",         type=bool,   default=False,          help="melt replace prior with target")
    parser.add_argument("--A2",         type=bool,   default=False,          help="melt replace prior with target")

    opt = parser.parse_args()

    opt.device='cuda'
    opt.use_fp16 = False # disable fp16 for training 

    opt.ckpt_path = RESULT_DIR / opt.dataset / opt.name
    if os.path.exists(opt.ckpt_path):
        shutil.rmtree(opt.ckpt_path)
    os.makedirs(opt.ckpt_path, exist_ok=True)
    if opt.ckpt is not None:
        ckpt_file = RESULT_DIR / opt.ckpt / "latest.pt"
        assert ckpt_file.exists()
        opt.load = ckpt_file
    else:
        opt.load = None

    return opt

def main(opt):
    now = datetime.now().strftime("%Y%m%d%H%M")
    log_path = os.path.join("log", now+"_train_step1_"+opt.dataset)
    log = Logger(log_dir=log_path)
    log.info("=======================================================")
    log.info(f"                IRSB Training Step 1")
    log.info("=======================================================")
    log.info("Command used:\n{}".format(" ".join(sys.argv)))
    log.info(f"Experiment ID: {opt.dataset}")

    with open("dataset/dataset_path.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    dataset = IRSBImgDataset(config[opt.dataset+"_train"]["dataset"],
                            target_param=config[opt.dataset+"_train"]["target_param"],
                            transform_target=transforms.Resize((256, 256)),
                            transform_mask=transforms.Resize((256, 256)),
                            transform_prior=transforms.Resize((256, 256)),
                            logger=log)
    train_dataset, val_dataset = dataset.split(opt.split)

    run = Runner(opt, log)
    run.train(opt, train_dataset, val_dataset)
    log.info("Finish!")

if __name__ == "__main__":
    mp.set_start_method('spawn', force=True)
    opt = create_training_options()
    main(opt)
    