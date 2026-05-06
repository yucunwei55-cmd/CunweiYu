import argparse
import os
import random
from collections import defaultdict, deque
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from spikingjelly.activation_based import functional, layer, neuron, surrogate

# =========================
# Config / CLI
# =========================
# 两个原始脚本的差异集中在这些超参数上：
# dataset1: C. elegans_somatic nervous system
# dataset2: zebrafish_main
PRESETS = {
    'dataset1': {
        'num_classes': None,  # auto infer from dataset
        'epochs': 60,
        'batch_size': 1,      # keep batch_size=1 for variable-size graphs
        'data_path': 'C. elegans_somatic nervous system',
        'seed': 42,
        'branch_seq_len': 128,
        'hidden_dim': 96,
        'log_dir': 'log_branch_junction_snn',
        'model_dir': 'models_branch_junction_snn',
        'dropout': 0.30,
        'use_subtree': True,
        'attn_heads': 4,
        'snn_t': 4,
        'snn_tau': 2.0,
        'label_smoothing': 0.02,
        'augment_prob': 0.25,
        'augment_scale': 0.004,
        'train_ratio': 0.80,
        'lr': 1e-4,
        'weight_decay': 7e-4,
        'scheduler_factor': 0.5,
        'scheduler_patience': 6,
        'min_lr': 5e-6,
        'early_stopping_patience': 15,
        'enable_early_stopping': False,
        'num_workers': 0,
    },
    'dataset2': {
        'num_classes': None,  # auto infer from dataset
        'epochs': 60,
        'batch_size': 1,      # keep batch_size=1 for variable-size graphs
        'data_path': 'zebrafish_main',
        'seed': 42,
        'branch_seq_len': 64,
        'hidden_dim': 64,
        'log_dir': 'log_branch_junction_snn',
        'model_dir': 'models_branch_junction_snn',
        'dropout': 0.25,
        'use_subtree': True,
        'attn_heads': 4,
        'snn_t': 4,
        'snn_tau': 2.0,
        'label_smoothing': 0.05,
        'augment_prob': 0.50,
        'augment_scale': 0.008,
        'train_ratio': 0.80,
        'lr': 1e-4,
        'weight_decay': 7e-4,
        'scheduler_factor': 0.5,
        'scheduler_patience': 6,
        'min_lr': 5e-6,
        'early_stopping_patience': 15,
        'enable_early_stopping': False,
        'num_workers': 0,
    },
}

# 保留这些全局名，兼容类/函数默认参数；main() 会显式传入命令行配置。
_DEFAULT = PRESETS['dataset1']
NUM_CLASSES = _DEFAULT['num_classes']
EPOCHS = _DEFAULT['epochs']
BATCH_SIZE = _DEFAULT['batch_size']
DATA_PATH = _DEFAULT['data_path']
SEED = _DEFAULT['seed']
BRANCH_SEQ_LEN = _DEFAULT['branch_seq_len']
HIDDEN_DIM = _DEFAULT['hidden_dim']
LOG_DIR = _DEFAULT['log_dir']
MODEL_DIR = _DEFAULT['model_dir']
DROPOUT = _DEFAULT['dropout']
USE_SUBTREE = _DEFAULT['use_subtree']
ATTN_HEADS = _DEFAULT['attn_heads']
SNN_T = _DEFAULT['snn_t']
SNN_TAU = _DEFAULT['snn_tau']
LABEL_SMOOTHING = _DEFAULT['label_smoothing']
AUGMENT_PROB = _DEFAULT['augment_prob']
AUGMENT_SCALE = _DEFAULT['augment_scale']


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Unified Branch-Junction SNN + Dual-Path Mixer trainer for dataset1/dataset2.'
    )
    parser.add_argument('--preset', choices=sorted(PRESETS.keys()), default='dataset1',
                        help='Load the hyperparameter preset copied from the original dataset1 or dataset2 script.')
    parser.add_argument('--data-path', type=str, default=None, help='Dataset root directory.')
    parser.add_argument('--num-classes', type=int, default=None, help='Number of classes. Omit to infer automatically.')
    parser.add_argument('--epochs', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=None,
                        help='This code path supports batch_size=1 because graphs have variable sizes.')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--branch-seq-len', type=int, default=None)
    parser.add_argument('--hidden-dim', type=int, default=None)
    parser.add_argument('--log-dir', type=str, default=None)
    parser.add_argument('--model-dir', type=str, default=None)
    parser.add_argument('--dropout', type=float, default=None)
    parser.add_argument('--use-subtree', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--attn-heads', type=int, default=None)
    parser.add_argument('--snn-t', type=int, default=None)
    parser.add_argument('--snn-tau', type=float, default=None)
    parser.add_argument('--label-smoothing', type=float, default=None)
    parser.add_argument('--augment-prob', type=float, default=None)
    parser.add_argument('--augment-scale', type=float, default=None)
    parser.add_argument('--train-ratio', type=float, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--weight-decay', type=float, default=None)
    parser.add_argument('--scheduler-factor', type=float, default=None)
    parser.add_argument('--scheduler-patience', type=int, default=None)
    parser.add_argument('--min-lr', type=float, default=None)
    parser.add_argument('--early-stopping-patience', type=int, default=None)
    parser.add_argument('--enable-early-stopping', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable/disable early stopping. The original scripts had it disabled.')
    parser.add_argument('--num-workers', type=int, default=None)
    return parser


def parse_args() -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args()
    cfg = PRESETS[args.preset].copy()
    cfg['preset'] = args.preset

    # 命令行显式传入的参数覆盖 preset。
    for key, value in vars(args).items():
        if key == 'preset':
            continue
        if value is not None:
            cfg[key] = value

    if cfg['batch_size'] != 1:
        raise ValueError('当前 collate_fn 只返回 batch[0]，因此 batch-size 必须为 1。')
    if not (0.0 < cfg['train_ratio'] < 1.0):
        raise ValueError('--train-ratio 必须在 (0, 1) 范围内。')
    if cfg['hidden_dim'] <= 0 or cfg['branch_seq_len'] <= 0 or cfg['snn_t'] <= 0:
        raise ValueError('--hidden-dim、--branch-seq-len、--snn-t 必须为正数。')
    return argparse.Namespace(**cfg)

# =========================
# Reproducibility
# =========================
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed(SEED)


# =========================
# SWC utils
# =========================
def load_swc(file_path: str) -> np.ndarray:
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            vals = line.split()
            if len(vals) != 7:
                continue
            data.append([float(x) for x in vals])
    if len(data) == 0:
        return np.zeros((0, 7), dtype=np.float32)
    arr = np.asarray(data, dtype=np.float32)
    # SWC columns: id, type, x, y, z, radius, parent_id
    return arr


# We normalize coordinates/radius for each sample, but also keep meaningful geometry ratios.
def normalize_coords_and_radius(arr: np.ndarray) -> np.ndarray:
    arr = arr.copy()
    coords = arr[:, 2:5]
    center = coords.mean(axis=0, keepdims=True)
    coords = coords - center
    scale = np.linalg.norm(coords, axis=1).max() + 1e-8
    arr[:, 2:5] = coords / scale

    radii = arr[:, 5]
    arr[:, 5] = (radii - radii.mean()) / (radii.std() + 1e-8)
    return arr


def build_tree(arr: np.ndarray):
    node_ids = arr[:, 0].astype(np.int64)
    types = arr[:, 1].astype(np.int64)
    parents = arr[:, 6].astype(np.int64)

    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    children = defaultdict(list)
    roots = []

    for i, (nid, pid) in enumerate(zip(node_ids, parents)):
        if pid == -1 or pid not in id_to_idx:
            roots.append(i)
        else:
            children[id_to_idx[pid]].append(i)

    if not roots:
        roots = [0]
    return node_ids, types, parents, id_to_idx, children, roots


def compute_path_depths(arr: np.ndarray, children: Dict[int, List[int]], roots: List[int]) -> np.ndarray:
    coords = arr[:, 2:5]
    depths = np.zeros(len(arr), dtype=np.float32)
    stack = list(roots)
    visited = set(roots)
    while stack:
        u = stack.pop()
        for v in children.get(u, []):
            depths[v] = depths[u] + np.linalg.norm(coords[v] - coords[u])
            if v not in visited:
                visited.add(v)
                stack.append(v)
    if depths.max() > 0:
        depths /= depths.max()
    return depths


def identify_junctions(arr: np.ndarray, children: Dict[int, List[int]], roots: List[int]) -> Tuple[List[int], Dict[int, str]]:
    types = arr[:, 1].astype(np.int64)
    junction_indices = []
    junction_kind = {}

    for i in range(len(arr)):
        child_num = len(children.get(i, []))
        is_root = i in roots
        is_soma = types[i] == 1
        is_bif = child_num >= 2
        is_terminal = child_num == 0
        if is_root or is_soma or is_bif or is_terminal:
            junction_indices.append(i)
            if is_root or is_soma:
                junction_kind[i] = 'soma'
            elif is_bif:
                junction_kind[i] = 'bifurcation'
            else:
                junction_kind[i] = 'terminal'

    junction_indices = sorted(set(junction_indices))
    return junction_indices, junction_kind


def extract_branches(arr: np.ndarray, children: Dict[int, List[int]], roots: List[int]):
    junction_indices, junction_kind = identify_junctions(arr, children, roots)
    junction_set = set(junction_indices)
    junc_idx_map = {old_idx: new_idx for new_idx, old_idx in enumerate(junction_indices)}

    branches = []
    # branch: dict(path_indices, start_junction_old, end_junction_old)
    for start in junction_indices:
        for child in children.get(start, []):
            path = [start, child]
            cur = child
            while cur not in junction_set:
                nxt_children = children.get(cur, [])
                if len(nxt_children) == 0:
                    break
                cur = nxt_children[0]
                path.append(cur)
            end = path[-1]
            if end == start:
                continue
            branches.append({
                'path_indices': path,
                'start_junction_old': start,
                'end_junction_old': end,
                'start_junction': junc_idx_map[start],
                'end_junction': junc_idx_map[end],
            })

    # Build branch relation maps
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for b_idx, b in enumerate(branches):
        outgoing[b['start_junction_old']].append(b_idx)
        incoming[b['end_junction_old']].append(b_idx)

    parent_child_edges = []
    sibling_edges = []
    for j_old in junction_indices:
        in_branches = incoming.get(j_old, [])
        out_branches = outgoing.get(j_old, [])
        for p in in_branches:
            for c in out_branches:
                parent_child_edges.append((p, c))
        if len(out_branches) >= 2:
            for i in range(len(out_branches)):
                for j in range(len(out_branches)):
                    if i != j:
                        sibling_edges.append((out_branches[i], out_branches[j]))

    return junction_indices, junction_kind, branches, parent_child_edges, sibling_edges


def resample_sequence(feats: np.ndarray, target_len: int) -> np.ndarray:
    if len(feats) == 0:
        return np.zeros((target_len, feats.shape[1]), dtype=np.float32)
    if len(feats) == target_len:
        return feats.astype(np.float32)
    old_x = np.linspace(0.0, 1.0, num=len(feats))
    new_x = np.linspace(0.0, 1.0, num=target_len)
    out = np.stack([np.interp(new_x, old_x, feats[:, c]) for c in range(feats.shape[1])], axis=1)
    return out.astype(np.float32)


def build_branch_point_features(arr: np.ndarray, path_indices: List[int], depth_norm: np.ndarray, branch_order: float) -> np.ndarray:
    path = arr[path_indices]
    coords = path[:, 2:5]
    radii = path[:, 5:6]
    type_ids = path[:, 1:2] / 7.0
    depth_feat = depth_norm[path_indices][:, None]

    dxyz = np.zeros_like(coords)
    if len(coords) > 1:
        dxyz[1:] = coords[1:] - coords[:-1]

    seg_len = np.linalg.norm(dxyz, axis=1, keepdims=True)
    radial_dist = np.linalg.norm(coords, axis=1, keepdims=True)
    path_pos = np.linspace(0.0, 1.0, num=len(path), dtype=np.float32)[:, None]
    branch_order_feat = np.full((len(path), 1), branch_order, dtype=np.float32)

    feat = np.concatenate([
        dxyz, coords, seg_len, radial_dist, radii, type_ids, depth_feat, path_pos, branch_order_feat
    ], axis=1)
    return feat.astype(np.float32)


def compute_branch_orders(branches: List[dict], parent_child_edges: List[Tuple[int, int]]) -> List[float]:
    indeg = defaultdict(int)
    children_map = defaultdict(list)
    for p, c in parent_child_edges:
        indeg[c] += 1
        children_map[p].append(c)
    q = [i for i in range(len(branches)) if indeg[i] == 0]
    order = [0 for _ in range(len(branches))]
    while q:
        u = q.pop(0)
        for v in children_map.get(u, []):
            order[v] = max(order[v], order[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    max_order = max(order) if order else 0
    if max_order > 0:
        return [o / max_order for o in order]
    return [0.0 for _ in order]


def compute_branch_summary(arr: np.ndarray, path_indices: List[int], depth_norm: np.ndarray, branch_order: float) -> np.ndarray:
    path = arr[path_indices]
    coords = path[:, 2:5]
    radii = path[:, 5]
    start = coords[0]
    end = coords[-1]
    diffs = coords[1:] - coords[:-1] if len(coords) > 1 else np.zeros((0, 3), dtype=np.float32)
    seg_lengths = np.linalg.norm(diffs, axis=1) if len(diffs) > 0 else np.zeros((0,), dtype=np.float32)
    total_len = float(seg_lengths.sum())
    straight_len = float(np.linalg.norm(end - start))
    tortuosity = total_len / (straight_len + 1e-6)
    mean_radius = float(radii.mean())
    std_radius = float(radii.std())
    max_radius = float(radii.max())
    mean_depth = float(depth_norm[path_indices].mean())
    end_depth = float(depth_norm[path_indices[-1]])
    n_points = float(len(path_indices))
    direction = end - start
    direction_norm = np.linalg.norm(direction) + 1e-6
    direction = direction / direction_norm
    radial_start = float(np.linalg.norm(start))
    radial_end = float(np.linalg.norm(end))

    summary = np.array([
        total_len,
        straight_len,
        tortuosity,
        mean_radius,
        std_radius,
        max_radius,
        mean_depth,
        end_depth,
        branch_order,
        n_points / 64.0,
        radial_start,
        radial_end,
        direction[0], direction[1], direction[2],
    ], dtype=np.float32)
    return summary


def build_subtrees(num_branches: int,
                   branches: List[dict],
                   parent_child_edges: List[Tuple[int, int]],
                   roots: List[int]) -> Tuple[List[List[int]], List[int], List[Tuple[int, int]]]:
    """
    Define each subtree by one root branch whose start junction is soma/root side.
    Every root branch and all its descendants form a subtree.
    Returns: subtree_members, branch_to_subtree_id, branch_to_subtree_edges
    """
    if num_branches == 0:
        return [], [], []

    children_map = defaultdict(list)
    indeg = np.zeros(num_branches, dtype=np.int64)
    for p, c in parent_child_edges:
        children_map[p].append(c)
        indeg[c] += 1

    root_branches = [i for i in range(num_branches) if indeg[i] == 0]
    # Fallback: treat the whole neuron as one subtree.
    if len(root_branches) == 0:
        root_branches = [0]

    subtree_members = []
    branch_to_subtree = [-1 for _ in range(num_branches)]
    branch_to_subtree_edges = []

    for s_idx, root_b in enumerate(root_branches):
        members = []
        q = deque([root_b])
        while q:
            u = q.popleft()
            if branch_to_subtree[u] != -1:
                continue
            branch_to_subtree[u] = s_idx
            members.append(u)
            for v in children_map.get(u, []):
                if branch_to_subtree[v] == -1:
                    q.append(v)
        subtree_members.append(sorted(members))

    # Any unassigned branch gets its own catch-all subtree or attaches to first root.
    for b in range(num_branches):
        if branch_to_subtree[b] == -1:
            if len(subtree_members) == 0:
                subtree_members.append([b])
                branch_to_subtree[b] = 0
            else:
                branch_to_subtree[b] = 0
                subtree_members[0].append(b)

    for b_idx, s_idx in enumerate(branch_to_subtree):
        branch_to_subtree_edges.append((b_idx, s_idx))

    return subtree_members, branch_to_subtree, branch_to_subtree_edges


def build_subtree_features(subtree_members: List[List[int]],
                           branch_summary: np.ndarray,
                           parent_child_edges: List[Tuple[int, int]]) -> np.ndarray:
    if len(subtree_members) == 0:
        return np.zeros((0, 14), dtype=np.float32)

    child_count = defaultdict(int)
    for p, _ in parent_child_edges:
        child_count[p] += 1

    feats = []
    total_branches = max(branch_summary.shape[0], 1)
    total_length_all = float(branch_summary[:, 0].sum()) + 1e-6

    for members in subtree_members:
        bs = branch_summary[members]
        num_members = len(members)
        mean_summary = bs.mean(axis=0)
        max_order = float(bs[:, 8].max())
        std_order = float(bs[:, 8].std())
        total_length = float(bs[:, 0].sum())
        mean_tortuosity = float(bs[:, 2].mean())
        mean_depth = float(bs[:, 6].mean())
        max_depth = float(bs[:, 7].max())
        branching_intensity = float(np.mean([child_count.get(b, 0) for b in members])) if num_members > 0 else 0.0
        direction_mean = bs[:, 12:15].mean(axis=0)
        direction_spread = float(np.linalg.norm(bs[:, 12:15] - direction_mean[None, :], axis=1).mean()) if num_members > 0 else 0.0
        feat = np.array([
            num_members / total_branches,
            total_length / total_length_all,
            mean_summary[0],
            mean_summary[3],
            mean_tortuosity,
            mean_depth,
            max_depth,
            max_order,
            std_order,
            branching_intensity,
            direction_mean[0], direction_mean[1], direction_mean[2],
            direction_spread,
        ], dtype=np.float32)
        feats.append(feat)

    feats = np.stack(feats, axis=0)
    # per-sample normalize subtree features for stability
    feats_mean = feats.mean(axis=0, keepdims=True)
    feats_std = feats.std(axis=0, keepdims=True) + 1e-6
    feats = (feats - feats_mean) / feats_std
    return feats.astype(np.float32)


def make_sample_graph(arr: np.ndarray, branch_seq_len: int = BRANCH_SEQ_LEN, use_subtree: bool = USE_SUBTREE):
    arr = normalize_coords_and_radius(arr)
    _, _, _, _, children, roots = build_tree(arr)
    depth_norm = compute_path_depths(arr, children, roots)
    junction_indices, junction_kind, branches, parent_child_edges, sibling_edges = extract_branches(arr, children, roots)

    if len(branches) == 0:
        root = roots[0]
        idxs = np.argsort(depth_norm)
        path_indices = idxs.tolist()
        junction_indices = [root, path_indices[-1]] if path_indices[-1] != root else [root]
        junction_kind = {junction_indices[0]: 'soma'}
        if len(junction_indices) > 1:
            junction_kind[junction_indices[1]] = 'terminal'
        branches = [{
            'path_indices': path_indices,
            'start_junction_old': junction_indices[0],
            'end_junction_old': junction_indices[-1],
            'start_junction': 0,
            'end_junction': len(junction_indices) - 1,
        }]
        parent_child_edges = []
        sibling_edges = []

    branch_orders = compute_branch_orders(branches, parent_child_edges)

    # Branch features: raw sequence -> later Conv1d encoder; summary -> MLP encoder
    branch_seq = []
    branch_summary = []
    for b_idx, b in enumerate(branches):
        feat = build_branch_point_features(arr, b['path_indices'], depth_norm, branch_orders[b_idx])
        feat = resample_sequence(feat, branch_seq_len)  # [L, C]
        branch_seq.append(feat.T)  # [C, L]
        branch_summary.append(compute_branch_summary(arr, b['path_indices'], depth_norm, branch_orders[b_idx]))
    branch_seq = np.stack(branch_seq, axis=0)  # [Nb, C, L]
    branch_summary = np.stack(branch_summary, axis=0)  # [Nb, Db]

    # Normalize branch summary per sample
    bs_mean = branch_summary.mean(axis=0, keepdims=True)
    bs_std = branch_summary.std(axis=0, keepdims=True) + 1e-6
    branch_summary = ((branch_summary - bs_mean) / bs_std).astype(np.float32)

    # Junction features for MLP
    junction_feats = []
    for old_idx in junction_indices:
        coord = arr[old_idx, 2:5]
        radius = arr[old_idx, 5]
        depth = depth_norm[old_idx]
        out_degree = len(children.get(old_idx, []))
        kind = junction_kind[old_idx]
        kind_onehot = [1.0 if kind == 'soma' else 0.0,
                       1.0 if kind == 'bifurcation' else 0.0,
                       1.0 if kind == 'terminal' else 0.0]
        junction_feats.append(np.array(kind_onehot + [out_degree / 8.0, coord[0], coord[1], coord[2], radius, depth], dtype=np.float32))
    junction_feats = np.stack(junction_feats, axis=0)  # [Nj, Dj]

    # Edges: branch <-> junction
    branch_to_junction = []
    junction_to_branch = []
    for b_idx, b in enumerate(branches):
        sj = b['start_junction']
        ej = b['end_junction']
        branch_to_junction.append((b_idx, sj))
        branch_to_junction.append((b_idx, ej))
        junction_to_branch.append((sj, b_idx))
        junction_to_branch.append((ej, b_idx))

    # Subtree construction
    if use_subtree:
        subtree_members, branch_to_subtree_map, branch_to_subtree_edges = build_subtrees(
            num_branches=len(branches),
            branches=branches,
            parent_child_edges=parent_child_edges,
            roots=roots,
        )
        subtree_feats = build_subtree_features(subtree_members, branch_summary, parent_child_edges)
        subtree_to_branch_edges = [(s_idx, b_idx) for b_idx, s_idx in branch_to_subtree_edges]
    else:
        subtree_members = []
        branch_to_subtree_edges = []
        subtree_to_branch_edges = []
        subtree_feats = np.zeros((0, 14), dtype=np.float32)

    edge_dict = {
        'branch_to_junction': np.array(branch_to_junction, dtype=np.int64).T if branch_to_junction else np.zeros((2, 0), dtype=np.int64),
        'junction_to_branch': np.array(junction_to_branch, dtype=np.int64).T if junction_to_branch else np.zeros((2, 0), dtype=np.int64),
        'branch_parent_branch': np.array(parent_child_edges, dtype=np.int64).T if parent_child_edges else np.zeros((2, 0), dtype=np.int64),
        'branch_sibling_branch': np.array(sibling_edges, dtype=np.int64).T if sibling_edges else np.zeros((2, 0), dtype=np.int64),
        'branch_to_subtree': np.array(branch_to_subtree_edges, dtype=np.int64).T if branch_to_subtree_edges else np.zeros((2, 0), dtype=np.int64),
        'subtree_to_branch': np.array(subtree_to_branch_edges, dtype=np.int64).T if subtree_to_branch_edges else np.zeros((2, 0), dtype=np.int64),
    }

    meta = {
        'num_points': len(arr),
        'num_branches': len(branches),
        'num_junctions': len(junction_indices),
        'num_subtrees': len(subtree_members),
    }

    return {
        'branch_seq': torch.tensor(branch_seq, dtype=torch.float32),
        'branch_summary_x': torch.tensor(branch_summary, dtype=torch.float32),
        'junction_x': torch.tensor(junction_feats, dtype=torch.float32),
        'subtree_x': torch.tensor(subtree_feats, dtype=torch.float32),
        'edge_index_dict': {k: torch.tensor(v, dtype=torch.long) for k, v in edge_dict.items()},
        'meta': meta,
    }


# =========================
# Dataset
# =========================
class BranchJunctionDataset(Dataset):
    def __init__(self, data_dir: str, branch_seq_len: int = BRANCH_SEQ_LEN, use_subtree: bool = USE_SUBTREE):
        self.data_dir = data_dir
        self.categories = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
        self.branch_seq_len = branch_seq_len
        self.use_subtree = use_subtree
        self.samples = []
        self.source_to_samples = {}
        self._prepare_data()

    def _prepare_data(self):
        sample_id = 0
        for label, category in enumerate(self.categories):
            category_dir = os.path.join(self.data_dir, category)
            for filename in sorted(os.listdir(category_dir)):
                file_path = os.path.join(category_dir, filename)
                swc = load_swc(file_path)
                if len(swc) == 0:
                    continue
                graph_data = make_sample_graph(swc, self.branch_seq_len, self.use_subtree)
                self.samples.append((graph_data, label, sample_id, file_path))
                self.source_to_samples[sample_id] = len(self.samples) - 1
                sample_id += 1
        print(f'Found {len(self.samples)} samples')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        graph_data, label, source_id, file_path = self.samples[idx]
        return graph_data, torch.tensor(label, dtype=torch.long), source_id, file_path


def stratified_split_indices(dataset: BranchJunctionDataset, train_ratio: float = 0.8, seed: int = 42):
    rng = random.Random(seed)
    label_to_indices = defaultdict(list)
    for idx, (_, label, _, _) in enumerate(dataset.samples):
        label_to_indices[label].append(idx)

    train_indices, test_indices = [], []
    for label, indices in label_to_indices.items():
        rng.shuffle(indices)
        split = max(1, int(len(indices) * train_ratio))
        if split >= len(indices):
            split = len(indices) - 1
        train_indices.extend(indices[:split])
        test_indices.extend(indices[split:])

    rng.shuffle(train_indices)
    rng.shuffle(test_indices)
    return train_indices, test_indices


def compute_class_weights_from_subset(dataset: BranchJunctionDataset, subset_indices: List[int]) -> torch.Tensor:
    counts = np.zeros(len(dataset.categories), dtype=np.float32)
    for idx in subset_indices:
        _, label, _, _ = dataset.samples[idx]
        counts[label] += 1.0
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (len(counts) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def collate_fn(batch):
    graph_data, label, source_id, file_path = batch[0]
    return graph_data, label.unsqueeze(0), source_id, file_path


# =========================
# Hetero message passing (plain PyTorch)
# =========================
def mean_aggregate(src_feat: torch.Tensor, edge_index: torch.Tensor, num_dst: int) -> torch.Tensor:
    if edge_index.numel() == 0:
        return src_feat.new_zeros((num_dst, src_feat.size(-1)))
    src, dst = edge_index[0], edge_index[1]
    out = src_feat.new_zeros((num_dst, src_feat.size(-1)))
    cnt = src_feat.new_zeros((num_dst, 1))
    out.index_add_(0, dst, src_feat[src])
    ones = torch.ones((dst.numel(), 1), device=src_feat.device, dtype=src_feat.dtype)
    cnt.index_add_(0, dst, ones)
    return out / cnt.clamp(min=1.0)


class BranchSNNEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_dim: int, T: int = SNN_T, tau: float = SNN_TAU):
        super().__init__()
        self.T = T
        self.hidden_dim = hidden_dim
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, hidden_dim // 2, kernel_size=5, padding=2),
            nn.GroupNorm(8, hidden_dim // 2),
        )
        self.lif1 = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)
        self.conv2 = nn.Sequential(
            nn.Conv1d(hidden_dim // 2, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_dim),
        )
        self.lif2 = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(0) == 0:
            return x.new_zeros((self.T, 0, self.hidden_dim))
        outs = []
        for _ in range(self.T):
            h = self.conv1(x)
            h = self.lif1(h)
            h = self.conv2(h)
            h = self.lif2(h)
            outs.append(h.mean(dim=-1))
        return torch.stack(outs, dim=0)


class SNNTabularEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, T: int = SNN_T, tau: float = SNN_TAU):
        super().__init__()
        self.T = T
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.lif1 = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)
        self.fc2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.lif2 = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x.new_zeros((self.T, 0, self.hidden_dim))
        outs = []
        for _ in range(self.T):
            h = self.fc1(x)
            h = self.lif1(h)
            h = self.fc2(h)
            h = self.lif2(h)
            outs.append(h)
        return torch.stack(outs, dim=0)


class StatsPool(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(0) == 0:
            return x.new_zeros((x.size(-1) * 3,))
        mean_pool = x.mean(dim=0)
        max_pool = x.max(dim=0).values
        score = self.attn(x).squeeze(-1)
        attn = torch.softmax(score, dim=0)
        attn_pool = torch.sum(attn.unsqueeze(-1) * x, dim=0)
        return torch.cat([mean_pool, max_pool, attn_pool], dim=0)


class TypeFusionGate(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, tensors: List[torch.Tensor]) -> torch.Tensor:
        valid = [t for t in tensors if t is not None and t.numel() > 0]
        if len(valid) == 0:
            raise ValueError('TypeFusionGate received no valid tensors.')
        feats = torch.stack([self.proj(t) for t in valid], dim=0)
        scores = self.score(feats).squeeze(-1)
        weights = torch.softmax(scores, dim=0)
        return torch.sum(weights.unsqueeze(-1) * feats, dim=0)


class BranchSelfAttentionBlock(nn.Module):
    """Lightweight pre-readout self-attention over branch tokens only."""
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if hidden_dim % max(num_heads, 1) != 0:
            num_heads = 1
        self.num_heads = num_heads
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N_branch, H]
        if x.numel() == 0 or x.size(0) <= 1:
            return x
        x_in = x.unsqueeze(0)  # [1, N_branch, H]
        attn_out, _ = self.attn(x_in, x_in, x_in, need_weights=False)
        x = self.norm1(x + self.dropout(attn_out.squeeze(0)))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class GraphMetaEncoder(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, meta: Dict[str, float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        num_points = float(meta.get('num_points', 0.0))
        num_branches = float(meta.get('num_branches', 0.0))
        num_junctions = float(meta.get('num_junctions', 0.0))
        num_subtrees = float(meta.get('num_subtrees', 0.0))
        x = torch.tensor([
            np.log1p(num_points) / 8.0,
            np.log1p(num_branches) / 6.0,
            np.log1p(num_junctions) / 6.0,
            np.log1p(num_subtrees) / 4.0,
            num_branches / max(num_junctions, 1.0),
            num_subtrees / max(num_branches, 1.0),
        ], dtype=dtype, device=device)
        return self.net(x)


def mean_aggregate_seq(src_feat: torch.Tensor, edge_index: torch.Tensor, num_dst: int) -> torch.Tensor:
    # src_feat: [T, N_src, H]
    if edge_index.numel() == 0:
        return src_feat.new_zeros((src_feat.size(0), num_dst, src_feat.size(-1)))
    src, dst = edge_index[0], edge_index[1]
    T, _, H = src_feat.shape
    out = src_feat.new_zeros((T, num_dst, H))
    cnt = src_feat.new_zeros((num_dst, 1))
    ones = torch.ones((dst.numel(), 1), device=src_feat.device, dtype=src_feat.dtype)
    cnt.index_add_(0, dst, ones)
    for t in range(T):
        out[t].index_add_(0, dst, src_feat[t, src])
    return out / cnt.clamp(min=1.0).unsqueeze(0)


def apply_module_over_time(module: nn.Module, x_seq: torch.Tensor) -> torch.Tensor:
    """Apply an ANN module to [T, ...] by looping over time."""
    if x_seq.size(0) == 0:
        return x_seq
    return torch.stack([module(x_seq[t]) for t in range(x_seq.size(0))], dim=0)


def apply_lif_over_time(node: nn.Module, x_seq: torch.Tensor) -> torch.Tensor:
    """Apply a single-step spiking neuron to [T, ...] sequentially."""
    if x_seq.size(0) == 0:
        return x_seq
    outs = []
    for t in range(x_seq.size(0)):
        outs.append(node(x_seq[t]))
    return torch.stack(outs, dim=0)


class SimpleHeteroSNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, tau: float = SNN_TAU, use_subtree: bool = True):
        super().__init__()
        self.use_subtree = use_subtree
        self.b_self = nn.Linear(hidden_dim, hidden_dim)
        self.j_self = nn.Linear(hidden_dim, hidden_dim)
        self.s_self = nn.Linear(hidden_dim, hidden_dim)

        self.b2j = nn.Linear(hidden_dim, hidden_dim)
        self.j2b = nn.Linear(hidden_dim, hidden_dim)
        self.p2b = nn.Linear(hidden_dim, hidden_dim)
        self.sib2b = nn.Linear(hidden_dim, hidden_dim)
        self.b2s = nn.Linear(hidden_dim, hidden_dim)
        self.s2b = nn.Linear(hidden_dim, hidden_dim)

        self.b_lif = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)
        self.j_lif = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)
        self.s_lif = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)

    def forward(self, branch_x: torch.Tensor, junction_x: torch.Tensor, subtree_x: torch.Tensor,
                edge_index_dict: Dict[str, torch.Tensor]):
        num_b = branch_x.size(1)
        num_j = junction_x.size(1)
        num_s = subtree_x.size(1)

        b_msg_from_j = mean_aggregate_seq(apply_module_over_time(self.j2b, junction_x), edge_index_dict['junction_to_branch'], num_b)
        b_msg_from_p = mean_aggregate_seq(apply_module_over_time(self.p2b, branch_x), edge_index_dict['branch_parent_branch'], num_b)
        b_msg_from_sib = mean_aggregate_seq(apply_module_over_time(self.sib2b, branch_x), edge_index_dict['branch_sibling_branch'], num_b)
        if self.use_subtree and num_s > 0:
            b_msg_from_s = mean_aggregate_seq(apply_module_over_time(self.s2b, subtree_x), edge_index_dict['subtree_to_branch'], num_b)
        else:
            b_msg_from_s = branch_x.new_zeros((branch_x.size(0), num_b, branch_x.size(-1)))

        j_msg_from_b = mean_aggregate_seq(apply_module_over_time(self.b2j, branch_x), edge_index_dict['branch_to_junction'], num_j)

        new_branch = apply_lif_over_time(self.b_lif, apply_module_over_time(self.b_self, branch_x) + b_msg_from_j + b_msg_from_p + b_msg_from_sib + b_msg_from_s + branch_x)
        new_junction = apply_lif_over_time(self.j_lif, apply_module_over_time(self.j_self, junction_x) + j_msg_from_b + junction_x)

        if self.use_subtree and num_s > 0:
            s_msg_from_b = mean_aggregate_seq(apply_module_over_time(self.b2s, branch_x), edge_index_dict['branch_to_subtree'], num_s)
            new_subtree = apply_lif_over_time(self.s_lif, apply_module_over_time(self.s_self, subtree_x) + s_msg_from_b + subtree_x)
        else:
            new_subtree = subtree_x

        return new_branch, new_junction, new_subtree


class SNNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, T: int = SNN_T, tau: float = SNN_TAU):
        super().__init__()
        self.T = T
        self.fc1 = nn.Linear(in_dim, hidden_dim * 2)
        self.lif1 = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)
        self.fc2 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.lif2 = neuron.LIFNode(tau=tau, v_threshold=1.0, detach_reset=True)
        self.fc3 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        outs = []
        for _ in range(self.T):
            h = self.fc1(x)
            h = self.lif1(h)
            h = self.fc2(h)
            h = self.lif2(h)
            h = self.fc3(h)
            outs.append(h)
        return torch.stack(outs, dim=0).mean(0).unsqueeze(0)


class SubtreeLocalBranchMixer(nn.Module):
    """Apply branch self-attention independently inside each subtree."""
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.block = BranchSelfAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout)

    def forward(self, x: torch.Tensor, branch_to_subtree: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0 or x.size(0) <= 1 or branch_to_subtree.numel() == 0:
            return x
        branch_idx = branch_to_subtree[0]
        subtree_idx = branch_to_subtree[1]
        if branch_idx.numel() == 0:
            return x

        out = x.clone()
        unique_subtrees = torch.unique(subtree_idx)
        for sid in unique_subtrees.tolist():
            members = branch_idx[subtree_idx == sid]
            members = torch.unique(members)
            if members.numel() <= 1:
                continue
            mixed = self.block(x.index_select(0, members))
            out.index_copy_(0, members, mixed)
        return out


class CompressedGlobalBranchMixer(nn.Module):
    """
    Compress branch tokens to subtree tokens, run global attention across subtree tokens,
    and broadcast the mixed global context back to each branch.
    """
    def __init__(self, hidden_dim: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.block = BranchSelfAttentionBlock(hidden_dim, num_heads=num_heads, dropout=dropout)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, branch_to_subtree: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0 or x.size(0) <= 1:
            return x
        if branch_to_subtree.numel() == 0:
            return self.block(x)

        branch_idx = branch_to_subtree[0]
        subtree_idx = branch_to_subtree[1]
        if branch_idx.numel() == 0:
            return self.block(x)

        num_subtrees = int(subtree_idx.max().item()) + 1
        hidden_dim = x.size(-1)

        subtree_feat = x.new_zeros((num_subtrees, hidden_dim))
        counts = x.new_zeros((num_subtrees, 1))
        subtree_feat.index_add_(0, subtree_idx, x.index_select(0, branch_idx))
        counts.index_add_(0, subtree_idx, torch.ones((branch_idx.numel(), 1), device=x.device, dtype=x.dtype))
        subtree_feat = subtree_feat / counts.clamp(min=1.0)

        mixed_subtree = self.block(subtree_feat)

        branch_to_subtree_map = torch.full((x.size(0),), -1, device=x.device, dtype=torch.long)
        branch_to_subtree_map[branch_idx] = subtree_idx
        valid = branch_to_subtree_map >= 0
        if not valid.any():
            return x

        context = self.out_proj(mixed_subtree.index_select(0, branch_to_subtree_map[valid]))
        out = x.clone()
        out_valid = self.out_norm(x[valid] + self.dropout(context))
        out[valid] = out_valid
        return out


class ScaleAwareDualPathGate(nn.Module):
    """Use graph-scale metadata to adaptively balance raw/local/global paths."""
    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, meta: Dict[str, float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        num_points = float(meta.get('num_points', 0.0))
        num_branches = float(meta.get('num_branches', 0.0))
        num_junctions = float(meta.get('num_junctions', 0.0))
        num_subtrees = float(meta.get('num_subtrees', 0.0))
        x = torch.tensor([
            np.log1p(num_points) / 8.0,
            np.log1p(num_branches) / 6.0,
            np.log1p(num_junctions) / 6.0,
            np.log1p(num_subtrees) / 4.0,
            num_branches / max(num_junctions, 1.0),
            num_subtrees / max(num_branches, 1.0),
        ], dtype=dtype, device=device)
        return torch.softmax(self.net(x), dim=-1)


class BranchJunctionSNN(nn.Module):
    def __init__(self,
                 branch_in_channels: int,
                 branch_summary_in_dim: int,
                 junction_in_dim: int,
                 subtree_in_dim: int,
                 hidden_dim: int,
                 num_classes: int,
                 dropout: float = 0.2,
                 use_subtree: bool = True,
                 attn_heads: int = 4,
                 snn_t: int = SNN_T,
                 snn_tau: float = SNN_TAU):
        super().__init__()
        self.use_subtree = use_subtree
        self.hidden_dim = hidden_dim
        self.snn_t = snn_t
        self.branch_seq_encoder = BranchSNNEncoder(branch_in_channels, hidden_dim, T=snn_t, tau=snn_tau)
        self.branch_summary_encoder = SNNTabularEncoder(branch_summary_in_dim, hidden_dim, T=snn_t, tau=snn_tau)
        self.junction_encoder = SNNTabularEncoder(junction_in_dim, hidden_dim, T=snn_t, tau=snn_tau)
        self.subtree_encoder = SNNTabularEncoder(subtree_in_dim, hidden_dim, T=snn_t, tau=snn_tau)

        self.layers = nn.ModuleList([
            SimpleHeteroSNNLayer(hidden_dim, tau=snn_tau, use_subtree=use_subtree),
            SimpleHeteroSNNLayer(hidden_dim, tau=snn_tau, use_subtree=use_subtree),
        ])

        # Scheme A: local-global dual-path mixer
        self.local_branch_mixer = SubtreeLocalBranchMixer(
            hidden_dim=hidden_dim,
            num_heads=attn_heads,
            dropout=min(dropout, 0.1),
        )
        self.global_branch_mixer = CompressedGlobalBranchMixer(
            hidden_dim=hidden_dim,
            num_heads=attn_heads,
            dropout=min(dropout, 0.1),
        )
        self.dualpath_gate = ScaleAwareDualPathGate(
            hidden_dim=hidden_dim,
            dropout=min(dropout, 0.15),
        )
        self.post_branch_norm = nn.LayerNorm(hidden_dim)

        self.branch_pool = StatsPool(hidden_dim)
        self.junction_pool = StatsPool(hidden_dim)
        self.subtree_pool = StatsPool(hidden_dim)
        self.type_fusion = TypeFusionGate(hidden_dim * 3, hidden_dim)
        self.meta_encoder = GraphMetaEncoder(hidden_dim, dropout=min(dropout, 0.15))
        self.dropout = nn.Dropout(dropout)

        feat_dim = hidden_dim * 11 if use_subtree else hidden_dim * 8
        self.classifier = SNNClassifier(feat_dim, hidden_dim, num_classes, T=snn_t, tau=snn_tau)

    def forward(self, graph_data: Dict[str, torch.Tensor]) -> torch.Tensor:
        branch_seq = graph_data['branch_seq']
        branch_summary_x = graph_data['branch_summary_x']
        junction_x = graph_data['junction_x']
        subtree_x = graph_data['subtree_x']
        edge_index_dict = graph_data['edge_index_dict']

        branch_x = self.branch_seq_encoder(branch_seq) + self.branch_summary_encoder(branch_summary_x)
        junction_x = self.junction_encoder(junction_x)
        if self.use_subtree and subtree_x.size(0) > 0:
            subtree_x = self.subtree_encoder(subtree_x)
        else:
            subtree_x = branch_x.new_zeros((self.snn_t, 0, branch_x.size(-1)))

        for layer in self.layers:
            branch_x, junction_x, subtree_x = layer(branch_x, junction_x, subtree_x, edge_index_dict)

        branch_x_stat_raw = branch_x.mean(0)
        branch_to_subtree = edge_index_dict['branch_to_subtree']
        branch_x_stat_local = self.local_branch_mixer(branch_x_stat_raw, branch_to_subtree)
        branch_x_stat_global = self.global_branch_mixer(branch_x_stat_raw, branch_to_subtree)
        mix_w = self.dualpath_gate(graph_data['meta'], device=branch_x_stat_raw.device, dtype=branch_x_stat_raw.dtype)
        branch_x_stat = self.post_branch_norm(
            mix_w[0] * branch_x_stat_raw +
            mix_w[1] * branch_x_stat_local +
            mix_w[2] * branch_x_stat_global
        )

        junction_x_stat = junction_x.mean(0)
        subtree_x_stat = subtree_x.mean(0) if subtree_x.size(1) > 0 else branch_x_stat.new_zeros((0, branch_x_stat.size(-1)))

        g_branch = self.dropout(self.branch_pool(branch_x_stat))
        g_junction = self.dropout(self.junction_pool(junction_x_stat))
        fused_inputs = [g_branch, g_junction]
        if self.use_subtree and subtree_x_stat.size(0) > 0:
            g_subtree = self.dropout(self.subtree_pool(subtree_x_stat))
            fused_inputs.append(g_subtree)
        else:
            g_subtree = branch_x_stat.new_zeros((self.hidden_dim * 3,))
        fused = self.dropout(self.type_fusion(fused_inputs))

        g_meta = self.dropout(self.meta_encoder(graph_data['meta'], device=g_branch.device, dtype=g_branch.dtype))
        feats = [g_branch, g_junction, fused, g_meta]
        if self.use_subtree:
            feats.insert(2, g_subtree)
        g = self.dropout(torch.cat(feats, dim=0))
        logits = self.classifier(g)
        return logits


# =========================
# Training / evaluation
# =========================
def initialize_weights(model):
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)


def clone_graph(graph_data: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {
        'branch_seq': graph_data['branch_seq'].clone(),
        'branch_summary_x': graph_data['branch_summary_x'].clone(),
        'junction_x': graph_data['junction_x'].clone(),
        'subtree_x': graph_data['subtree_x'].clone(),
        'edge_index_dict': {k: v.clone() for k, v in graph_data['edge_index_dict'].items()},
        'meta': dict(graph_data['meta']),
    }


def augment_graph(graph_data: Dict[str, torch.Tensor], p: float = AUGMENT_PROB, scale: float = AUGMENT_SCALE) -> Dict[str, torch.Tensor]:
    g = clone_graph(graph_data)
    if random.random() < p:
        # Light coordinate-style jitter on dxyz/coords/summary only.
        noise = torch.randn_like(g['branch_seq'][:, 0:6, :]) * scale
        g['branch_seq'][:, 0:6, :] += noise
        g['branch_seq'][:, 6:9, :] += torch.randn_like(g['branch_seq'][:, 6:9, :]) * (scale * 0.5)
        g['branch_summary_x'] += torch.randn_like(g['branch_summary_x']) * scale
        if g['junction_x'].numel() > 0:
            # coord, radius, depth region after one-hot+outdegree
            g['junction_x'][:, 4:] += torch.randn_like(g['junction_x'][:, 4:]) * scale
        if g['subtree_x'].numel() > 0:
            g['subtree_x'] += torch.randn_like(g['subtree_x']) * scale
    return g


def move_graph_to_device(graph_data: Dict[str, torch.Tensor], device: torch.device):
    graph_data = {
        'branch_seq': graph_data['branch_seq'].to(device),
        'branch_summary_x': graph_data['branch_summary_x'].to(device),
        'junction_x': graph_data['junction_x'].to(device),
        'subtree_x': graph_data['subtree_x'].to(device),
        'edge_index_dict': {k: v.to(device) for k, v in graph_data['edge_index_dict'].items()},
        'meta': graph_data['meta'],
    }
    return graph_data


def log_to_file(log_file: str, message: str):
    print(message)
    with open(log_file, 'a') as f:
        f.write(message + '\n')


def train_model(model, loader, optimizer, epoch, device, log_file, class_weights=None,
                label_smoothing: float = LABEL_SMOOTHING,
                augment_prob: float = AUGMENT_PROB,
                augment_scale: float = AUGMENT_SCALE):
    model.train()
    loss_fn = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    total_loss, correct, total = 0.0, 0, 0

    pbar = tqdm(loader, desc=f'Epoch {epoch} [Train]')
    for graph_data, y, _, _ in pbar:
        functional.reset_net(model)
        graph_data = augment_graph(graph_data, p=augment_prob, scale=augment_scale) if model.training else clone_graph(graph_data)
        graph_data = move_graph_to_device(graph_data, device)
        y = y.to(device)

        output = model(graph_data)
        loss = loss_fn(output, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        functional.reset_net(model)

        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

        pbar.set_postfix({
            'loss': f'{loss.item():.3f}',
            'acc': f'{100.0 * correct / total:.1f}%',
            'B': graph_data['meta']['num_branches'],
            'J': graph_data['meta']['num_junctions'],
            'S': graph_data['meta']['num_subtrees'],
        })

    avg_loss = total_loss / max(len(loader), 1)
    acc = 100.0 * correct / max(total, 1)
    log_to_file(log_file, f'Epoch {epoch} Train Loss: {avg_loss:.4f}, Acc: {acc:.2f}%')
    return avg_loss, acc


def test_model(model, loader, epoch, device, log_file, best_result):
    model.eval()
    all_preds, all_labels = [], []
    branch_stats = []
    junction_stats = []
    subtree_stats = []

    with torch.no_grad():
        pbar = tqdm(loader, desc=f'Epoch {epoch} [Test]')
        for graph_data, y, _, _ in pbar:
            functional.reset_net(model)
            graph_data = clone_graph(graph_data)
            graph_data = move_graph_to_device(graph_data, device)
            y = y.to(device)
            output = model(graph_data)
            functional.reset_net(model)
            pred = output.argmax(dim=1)
            all_preds.append(pred.item())
            all_labels.append(y.item())
            branch_stats.append(graph_data['meta']['num_branches'])
            junction_stats.append(graph_data['meta']['num_junctions'])
            subtree_stats.append(graph_data['meta']['num_subtrees'])

    all_preds = np.asarray(all_preds)
    all_labels = np.asarray(all_labels)
    acc = 100.0 * np.mean(all_preds == all_labels)
    f1 = f1_score(all_labels, all_preds, average='macro')

    log_to_file(
        log_file,
        f'Epoch {epoch} Test | Samples: {len(all_preds)} Acc: {acc:.2f}%, F1: {f1:.4f}, '
        f'AvgBranches: {np.mean(branch_stats):.2f}, AvgJunctions: {np.mean(junction_stats):.2f}, AvgSubtrees: {np.mean(subtree_stats):.2f}'
    )

    if (acc > best_result['acc'] + 1e-12) or (abs(acc - best_result['acc']) <= 1e-12 and f1 > best_result['f1']):
        best_result['acc'] = acc
        best_result['f1'] = f1
        best_result['epoch'] = epoch
        best_result['confusion'] = confusion_matrix(all_labels, all_preds)
        best_result['preds'] = all_preds
        best_result['labels'] = all_labels

    return 0.0, acc, f1


def plot_confusion_matrix(cm, classes, save_dir):
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix (Branch-Junction SNN + Dual-Path Mixer)')
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)
    thresh = cm.max() / 2.0 if cm is not None and cm.size > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'), ha='center',
                     color='white' if cm[i, j] > thresh else 'black')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    path = os.path.join(save_dir, 'confusion_matrix_branch_junction_snn_branch_attn.png')
    plt.savefig(path)
    print(f'Saved confusion matrix to {path}')


# =========================
# Main
# =========================
def main():
    cfg = parse_args()
    set_seed(cfg.seed)
    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(cfg.model_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    print(f'Preset: {cfg.preset}')
    print(f'Loading dataset from {cfg.data_path}...')
    print(f'USE_SUBTREE = {cfg.use_subtree}')
    print(f'SNN_T = {cfg.snn_t}, SNN_TAU = {cfg.snn_tau} (direct current input, no encoder)')

    dataset = BranchJunctionDataset(cfg.data_path, branch_seq_len=cfg.branch_seq_len, use_subtree=cfg.use_subtree)

    train_indices, test_indices = stratified_split_indices(dataset, train_ratio=cfg.train_ratio, seed=cfg.seed)

    train_set = Subset(dataset, train_indices)
    test_set = Subset(dataset, test_indices)
    print(f'Train samples: {len(train_set)}')
    print(f'Test samples: {len(test_set)}')

    train_loader = DataLoader(train_set, batch_size=cfg.batch_size, shuffle=True,
                              collate_fn=collate_fn, num_workers=cfg.num_workers)
    test_loader = DataLoader(test_set, batch_size=cfg.batch_size, shuffle=False,
                             collate_fn=collate_fn, num_workers=cfg.num_workers)

    # Infer dimensions from first sample
    first_graph, _, _, _ = dataset[0]
    branch_in_channels = first_graph['branch_seq'].size(1)
    branch_summary_in_dim = first_graph['branch_summary_x'].size(1)
    junction_in_dim = first_graph['junction_x'].size(1)
    subtree_in_dim = first_graph['subtree_x'].size(1) if first_graph['subtree_x'].size(0) > 0 else 14

    model = BranchJunctionSNN(
        branch_in_channels=branch_in_channels,
        branch_summary_in_dim=branch_summary_in_dim,
        junction_in_dim=junction_in_dim,
        subtree_in_dim=subtree_in_dim,
        hidden_dim=cfg.hidden_dim,
        num_classes=(len(dataset.categories) if cfg.num_classes is None else cfg.num_classes),
        dropout=cfg.dropout,
        use_subtree=cfg.use_subtree,
        attn_heads=cfg.attn_heads,
        snn_t=cfg.snn_t,
        snn_tau=cfg.snn_tau,
    ).to(device)
    initialize_weights(model)

    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=cfg.scheduler_factor,
        patience=cfg.scheduler_patience, min_lr=cfg.min_lr
    )
    class_weights = compute_class_weights_from_subset(dataset, train_indices).to(device)
    print(f'Class weights: {class_weights.detach().cpu().numpy().round(3).tolist()}')

    early_stopping_counter = 0
    best_score = -1.0

    log_file = os.path.join(cfg.log_dir, 'training_log_branch_junction_snn_dualpath_mixer.txt')
    with open(log_file, 'w') as f:
        f.write('=== Branch-Junction SNN Training Start ===\n')
        f.write(f'Preset: {cfg.preset}\n')
        f.write(f'Train samples: {len(train_set)}, Test samples: {len(test_set)}\n')
        for key, value in sorted(vars(cfg).items()):
            f.write(f'{key}: {value}\n')

    best_result = {'acc': 0.0, 'f1': 0.0, 'confusion': None, 'epoch': 0}

    for epoch in range(cfg.epochs):
        train_loss, train_acc = train_model(
            model, train_loader, optimizer, epoch, device, log_file,
            class_weights=class_weights,
            label_smoothing=cfg.label_smoothing,
            augment_prob=cfg.augment_prob,
            augment_scale=cfg.augment_scale,
        )
        test_loss, test_acc, test_f1 = test_model(
            model, test_loader, epoch, device, log_file, best_result
        )

        # 学习率调度也按 ACC 来
        scheduler.step(test_acc)

        cur_score = test_acc
        if cur_score > best_score + 1e-12:
            best_score = cur_score
            early_stopping_counter = 0
            model_path = os.path.join(cfg.model_dir, 'best_model_branch_junction_snn_dualpath_mixer.pth')
            torch.save(model.state_dict(), model_path)
            print(f'Saved best model at epoch {epoch} with test Acc: {test_acc:.2f}%, F1: {test_f1:.4f}')
        else:
            early_stopping_counter += 1

        if cfg.enable_early_stopping and early_stopping_counter >= cfg.early_stopping_patience:
            print(f'Early stopping at epoch {epoch}')
            break

        if epoch % 10 == 0:
            print(f'Epoch {epoch}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%, '
                  f'Test F1: {test_f1:.4f}, LR: {optimizer.param_groups[0]["lr"]:.6f}')

    print(f'\n✅ Best Test Accuracy: {best_result["acc"]:.2f}% (Epoch {best_result["epoch"]})')
    print(f'📊 Best F1 Score: {best_result["f1"]:.4f}')
    print('📈 Best Confusion Matrix:')
    print(best_result['confusion'])

    final_model_path = os.path.join(cfg.model_dir, 'final_model_branch_junction_snn_dualpath_mixer.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f'Saved final model to {final_model_path}')

    if best_result['confusion'] is not None:
        plot_confusion_matrix(best_result['confusion'], dataset.categories, cfg.log_dir)


# Unified command-line version
if __name__ == '__main__':
    main()