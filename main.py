import argparse
import itertools
import os
import warnings
from sched import scheduler
import random

import torch
from torch.optim import lr_scheduler

from model import ComSRE
from data_utils import *
from configure import get_default_config

parser = argparse.ArgumentParser()
parser.add_argument('--device', type=str, default='cpu', help='gpu device ids')
parser.add_argument('--print_num', type=int, default='100', help='gap of print evaluations')
parser.add_argument('--city', type=str, default='xa')
# 新添加：选择图结构消融实验
parser.add_argument('--graph_ablation', type=str, default='A0', choices=['A0', 'A1', 'A2', 'A3'], help='graph ablation experiment')
# 新添加：控制随机种子
parser.add_argument('--seed', type=int, default=42, help='random seed for reproducibility')
# 新添加：选择图融合方式
parser.add_argument('--fusion', type=str, default='saif', choices=['saif', 'frequency'], help='graph fusion method')


args = parser.parse_args()


def main():
    config = get_default_config()
    config['city'] = args.city
    config['print_num'] = args.print_num
    # 新添加
    config['graph_ablation'] = args.graph_ablation
    config['seed'] = args.seed
    config['fusion'] = args.fusion

    # Environments
    warnings.filterwarnings("ignore")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.device)
    use_cuda = torch.cuda.is_available()
    device = torch.device(args.device)

    seed = config['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 打印当前实验信息
    print("=" * 60)
    print("City:", config['city'])
    print("Graph Ablation:", config['graph_ablation'])
    print("Fusion:", config['fusion'])
    print("Random seed:", config['seed'])
    print("Learning rate:", config[args.city]['lr'])
    print("POI k:", config['training']['poi_k'])
    print("Flow k:", config['training']['flow_k'])
    print("=" * 60)

    comsre = ComSRE(config).to(device)
    
    optimizer = torch.optim.Adam(
        comsre.parameters(),
        lr=config[args.city]['lr'], 
        weight_decay=1e-3,
    )

    comsre.to_device(device)

    # Load data
    redata = RegionData(config)
    xs_raw = [redata.a_m, redata.s_m, redata.d_m]
    xs = []
    for view in range(len(xs_raw)):
        xs.append(torch.from_numpy(xs_raw[view]).float().to(device))

    # Training
    comsre.fit(config, redata, xs, optimizer, device)



main()
