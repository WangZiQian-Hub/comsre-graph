"""版本 C2：拼接原始 ComSRE 语义表示、区域规模和细粒度 POI 属性。默认运行北京。"""

import argparse
import importlib.util
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from configure import get_default_config
from data_utils import RegionData
from tasks import predict_task


ROOT = Path(__file__).resolve().parent
ORIG = ROOT.parent / "code" / "model" / "ComSRE-main"
RUNS = ORIG / "experiments/04_repeated_validation/results/three_cities_300/runs"
CITIES = ("bj", "xa", "cd")
TASKS = ("co2", "gdp", "population")


def get_h(city, xs):
    """模块 a：提取并校验原始 ComSRE 的 128 维区域表示。"""
    # 当前项目的 model.py 包含 A/B 图分支，按路径单独加载原始模型。
    spec = importlib.util.spec_from_file_location("original_comsre", ORIG / "model.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)

    path = RUNS / city / "seed_42/checkpoints/epoch_200.pth"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck["city"], ck["seed"], ck["epoch"]) != (city, 42, 200):
        raise ValueError(f"权重的城市、种子或轮数不匹配：{path}")

    model = original.ComSRE(ck["config"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    # 原版重写了 train()，region_embeddings 内部会将各子模块切换为评估模式。
    with torch.no_grad():
        h = model.region_embeddings(*xs)

    matched = sha256(h.tobytes()).hexdigest() == ck["embedding_sha256"]
    print("H shape:", h.shape, "| Original embedding matched:", matched)
    if not matched:
        raise RuntimeError("H 与历史记录不一致，请检查数据顺序、原版模型和 CPU 线程设置。")
    return h.astype(np.float64)


def make_c2(xs, h):
    """计算 C2 区域表示 [H, S, 0.1 F]。"""
    poi, out, inc = [x.double().numpy() for x in xs]

    # 流出和流入的最后一列是总量。三项规模取对数后按全市区域逐列标准化。
    v = np.column_stack([poi.sum(axis=1), out[:, -1], inc[:, -1]])
    log_v = np.log1p(v)
    scale = (log_v - log_v.mean(axis=0)) / np.maximum(log_v.std(axis=0), 1e-8)
    poi_features = np.log1p(poi)
    return np.hstack([h, scale, 0.1 * poi_features])


def run(city):
    cfg = get_default_config()
    cfg["city"] = city
    # 让数据路径相对于脚本所在目录解析，兼容从其他目录启动。
    for key, value in cfg[city].items():
        if key.endswith("_path"):
            cfg[city][key] = ROOT / value

    print(f"\nCity: {city} | seed: 42 | epoch: 200")
    data = RegionData(cfg)
    xs = [torch.from_numpy(x).float() for x in (data.a_m, data.s_m, data.d_m)]
    h = get_h(city, xs)
    z = make_c2(xs, h)

    # 使用同一份 C2 表示进行三个下游任务的五折岭回归。
    print(f"{'Model':<9}{'Dim':>4}  {'Task':<12}{'MAE':>13}{'RMSE':>14}{'R2':>12}")
    for task in TASKS:
        y = np.load(cfg[city][task + "_sum_path"])
        scores = predict_task(z, y, task, if_print=False)
        print(
            f"{'C2':<9}{z.shape[1]:>4}  {task:<12}"
            f"{scores['MAE_' + task]:>13.6f}"
            f"{scores['RMSE_' + task]:>14.6f}"
            f"{scores['R2_' + task]:>12.6f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=(*CITIES, "all"), default="bj")
    args = parser.parse_args()

    # 与历史权重生成时的 CPU 线程设置一致，便于逐字节校验 H。
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for city in CITIES if args.city == "all" else (args.city,):
            run(city)
