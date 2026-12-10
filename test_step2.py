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
from irsb import Ruler, download_ckpt
import colored_traceback.always
from ipdb import set_trace as debug
from dataset.create_dataset import IRSBImgDataset
import yaml
import torchvision.transforms as transforms
import shutil
import torch.multiprocessing as mp
from pathlib import Path

RESULT_DIR = Path("results")

def create_training_options():
    parser = argparse.ArgumentParser()
    # --------------- basic ---------------
    parser.add_argument("--name",       type=str,   default="MELT7",         help="experiment ID")
    parser.add_argument("--dataset",    type=str,   default="IMDB_WIKI",      help="dataset name")
    #{"ShanghaiTech_Dense","ShanghaiTech_Sparse","MoNuSeg","TXL_PBC","RSNA_PBAC","IMDB_WIKI",
    # "microCO_24k","KonIQ_10k","KADID_10k","AADB","ICAA_17k"}
    network_path = Path("")
    parser.add_argument("--load_step1", type=Path,  default=None,   help="load network checkpoint name")
    network_path1 = None
    parser.add_argument("--load_step2", type=Path,  default=network_path1,   help="load network checkpoint name")
    # --------------- SB model ---------------
    parser.add_argument("--t0",         type=float, default=1e-4,           help="sigma start time in network parametrization")
    parser.add_argument("--T",          type=float, default=1.,             help="sigma end time in network parametrization")
    parser.add_argument("--interval",   type=int,   default=1000,           help="number of interval")
    parser.add_argument("--inter_min",  type=int,   default=50,            help="minimum of interval")
    parser.add_argument("--inter_max",  type=int,   default=100,            help="maximum of interval")
    parser.add_argument("--beta-max",   type=float, default=0.3,            help="max diffusion for the diffusion model")
    parser.add_argument("--cond-x1",    action="store_true",                help="conditional the network on degraded images")
    parser.add_argument("--ot-ode",     action="store_true",                help="use OT-ODE model")
    parser.add_argument("--clip-denoise",action="store_true",               help="clamp predicted image to [-1,1] at each")
    # --------------- optimizer and loss ---------------
    parser.add_argument("--iter",       type=int,   default=20000,          help="training iteration")
    parser.add_argument("--prop",       type=int,   default=5,              help="")
    parser.add_argument("--batch-size", type=int,   default=1,              help="batch size")
    parser.add_argument("--lr",         type=float, default=5e-5,           help="learning rate")
    parser.add_argument("--lr-gamma",   type=float, default=0.99,           help="learning rate decay ratio")
    parser.add_argument("--lr-step",    type=int,   default=1000,           help="learning rate decay step size")
    parser.add_argument("--l2-norm",    type=float, default=0.0)
    parser.add_argument("--ema",        type=float, default=0.99)
    # --------------- test ---------------
    parser.add_argument("--n_level",    type=int,   default=101,            help="number of test levels")
    parser.add_argument("--n_step",     type=int,   default=10,             help="number of steps")
    # --------------- p-search ---------------
    parser.add_argument("--p-bygrad",   type=bool,  default=True,           help="use gradient descent to find p")
    parser.add_argument("--p-init",     type=float, default=0.5,            help="initial p")
    parser.add_argument("--p-tol",      type=float, default=1e-5,           help="tolerance")
    parser.add_argument("--p-delta-tol",type=float, default=1e-7,           help="delta tolerance")
    parser.add_argument("--p-max-iters",type=int,   default=200,            help="maximum iterations")
    parser.add_argument("--p-hess-eps", type=float, default=1e-8,           help="hessian eps")
    parser.add_argument("--p-gd-lr",    type=float, default=0.05,           help="gradient descent learning rate")
    # --------------- melt ---------------
    parser.add_argument("--eval-stop",  type=bool,   default=True,         help="stop evaluation during training")
    parser.add_argument("--A1",         type=bool,   default=False,          help="melt replace prior with target")
    parser.add_argument("--A2",         type=bool,   default=False,          help="melt replace prior with target")
    parser.add_argument("--A3",         type=bool,   default=False,          help="melt delate pretrain")
    parser.add_argument("--B1",         type=bool,   default=False,          help="cut CE-EE relationship")
    parser.add_argument("--B2",         type=bool,   default=False,          help="cut EE-CE relationship")
    parser.add_argument("--C1",         type=bool,   default=False,          help="delate 1order loss")
    parser.add_argument("--C2",         type=bool,   default=True,          help="delate 2order loss")
    parser.add_argument("--C3",         type=bool,   default=False,          help="delate generation loss")

    opt = parser.parse_args()

    opt.device='cuda'
    opt.use_fp16 = False # disable fp16 for training

    opt.ckpt_path = RESULT_DIR / opt.dataset / opt.name / f"test_step2_{network_path1.stem}"
    if os.path.exists(opt.ckpt_path):
        shutil.rmtree(opt.ckpt_path)
    os.makedirs(opt.ckpt_path, exist_ok=True)

    assert opt.load_step2 is not None, "load_step2 is None" 
    
    return opt

def main(opt):
    now = datetime.now().strftime("%Y%m%d%H%M")
    log_path = os.path.join("log", now+"_test_step2_"+opt.dataset)
    log = Logger(log_dir=log_path)
    log.info("=======================================================")
    log.info(f"                IRSB Testing Step 2")
    log.info("=======================================================")
    log.info("Command used:\n{}".format(" ".join(sys.argv)))
    log.info(f"Experiment ID: {opt.dataset}")

    with open("dataset/dataset_path.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    train_dataset = IRSBImgDataset(config[opt.dataset+"_train"]["dataset"],
                            target_param=config[opt.dataset+"_train"]["target_param"],
                            target_range=config[opt.dataset+"_train"][config[opt.dataset+"_train"]["target_param"]]["target_range"],
                            transform_target=transforms.Resize((256, 256)),
                            transform_mask=transforms.Resize((256, 256)),
                            transform_prior=transforms.Resize((256, 256)),
                            logger=log)
    test_dataset = IRSBImgDataset(config[opt.dataset+"_test"]["dataset"],
                            target_param=config[opt.dataset+"_test"]["target_param"],
                            target_range=config[opt.dataset+"_test"][config[opt.dataset+"_test"]["target_param"]]["target_range"],
                            transform_target=transforms.Resize((256, 256)),
                            transform_mask=transforms.Resize((256, 256)),
                            transform_prior=transforms.Resize((256, 256)),
                            logger=log)
    test_dataset.transform_params = train_dataset.transform_params
    test_dataset.intransform_params = train_dataset.intransform_params

    run = Ruler(opt, log)
    run.evaluation(opt, val_dataset=test_dataset, it=None, net=None)
    log.info("Finish!")

if __name__ == '__main__':
    opt = create_training_options()
    main(opt)