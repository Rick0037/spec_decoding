"""EAGLE3 自回归 draft 建树：携带 KV cache，并沿树路径递归更新 hidden。"""

from __future__ import annotations

from collections import deque
from typing import List, Tuple

import torch

from .config import Eagle3SglConfig
from .tree_verify_mask import TreeLayout


def _expand_draft_tree_bfs_ar(
    cfg: Eagle3SglConfig,
    draft_model,
    root_logits: torch.Tensor,
    root_hidden: torch.Tensor,
    root_kv,
    draft_kv_length: int,
    *,
    device: torch.device,
    rope_delta: int = 0,
) -> TreeLayout:
    """按 BFS 顺序构造 top-k 树，每个分支独立延续自己的 hidden 和 KV。"""
    topk = cfg.topk
    if topk < 1 or cfg.max_tree_nodes < 1:
        raise ValueError("invalid topk/max_tree_nodes")

    token_ids: List[int] = []
    parent: List[int] = []
    root_topk_ids, _ = draft_model.convert_to_target_topk_token_ids(root_logits, topk)
    root_tokens = [int(token) for token in root_topk_ids[0, :topk].tolist()]

    queue = deque()
    for token_id in root_tokens:
        if len(token_ids) >= cfg.max_tree_nodes:
            break
        node_index = len(token_ids)
        token_ids.append(token_id)
        parent.append(-1)
        queue.append((node_index, 1, token_id, root_hidden, root_kv))

    while queue and len(token_ids) < cfg.max_tree_nodes:
        (
            parent_index,
            node_depth,
            parent_token_id,
            parent_hidden,
            parent_kv,
        ) = queue.popleft()
        if node_depth >= cfg.num_steps:
            continue

        draft_input_ids = torch.tensor(
            [[parent_token_id]], device=device, dtype=torch.long
        )
        child_logits, child_hidden, child_kv = draft_model.step(
            draft_input_ids,
            parent_hidden,
            parent_kv,
            # *`node_depth` 从 1 开始, 要转成从 0 开始的偏移.
            draft_kv_length + node_depth - 1 + rope_delta,
        )
        child_topk_ids, _ = draft_model.convert_to_target_topk_token_ids(
            child_logits, topk
        )
        for child_token_id in [
            int(token) for token in child_topk_ids[0, :topk].tolist()
        ]:
            if len(token_ids) >= cfg.max_tree_nodes:
                break
            child_index = len(token_ids)
            token_ids.append(child_token_id)
            parent.append(parent_index)
            queue.append(
                (
                    child_index,
                    node_depth + 1,
                    child_token_id,
                    child_hidden,
                    child_kv,
                )
            )

    return TreeLayout(token_ids=token_ids, parent=parent)


def _topk_target_log_probs(
    draft_model, logits: torch.Tensor, topk: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """返回 target token id 和完整 draft 词表归一化后的 topk log 概率."""
    topk_ids, topk_scores = draft_model.convert_to_target_topk_token_ids(logits, topk)
    log_normalizer = torch.logsumexp(logits.float(), dim=-1, keepdim=True)
    topk_log_probabilities = topk_scores.float() - log_normalizer
    return topk_ids, topk_log_probabilities


def _compact_tree_by_score(
    token_ids: List[int],
    parent: List[int],
    cumulative_log_probabilities: List[float],
    max_nodes: int,
) -> TreeLayout:
    """按累计分保留节点和祖先, 并保证最终节点数不超过 max_nodes."""
    if len(token_ids) <= max_nodes:
        return TreeLayout(token_ids=token_ids, parent=parent)

    ranked_node_indices = sorted(
        range(len(token_ids)),
        key=lambda node_index: cumulative_log_probabilities[node_index],
        reverse=True,
    )
    kept_node_indices: set[int] = set()

    for node_index in ranked_node_indices:
        # 一个高分节点必须连同全部祖先一起保留, 否则 parent 链会断.
        missing_ancestors = []
        ancestor_index = node_index
        while ancestor_index >= 0 and ancestor_index not in kept_node_indices:
            missing_ancestors.append(ancestor_index)
            ancestor_index = parent[ancestor_index]

        # 预算放不下整条缺失祖先链时跳过该候选, 继续尝试其他高分节点.
        if len(kept_node_indices) + len(missing_ancestors) <= max_nodes:
            kept_node_indices.update(missing_ancestors)
        if len(kept_node_indices) >= max_nodes:
            break

    ordered_old_indices = sorted(kept_node_indices)
    old_to_new_index = {
        old_index: new_index for new_index, old_index in enumerate(ordered_old_indices)
    }
    compacted_token_ids = [token_ids[old_index] for old_index in ordered_old_indices]
    compacted_parent = [
        old_to_new_index[parent[old_index]] if parent[old_index] >= 0 else -1
        for old_index in ordered_old_indices
    ]
    return TreeLayout(token_ids=compacted_token_ids, parent=compacted_parent)


def _expand_draft_tree_eagle2_batch_ar(
    cfg: Eagle3SglConfig,
    draft_model,
    root_logits: torch.Tensor,
    root_hidden: torch.Tensor,
    root_kv,
    draft_kv_length: int,
    *,
    device: torch.device,
    rope_delta: int = 0,
) -> TreeLayout:
    """按层 batch 展开 EAGLE2 frontier, 每层只做一次 draft forward.

    候选 token, parent 和累计分数在 GPU 上逐层保存, 最后统一取回做树剪枝.
    """
    topk = cfg.topk
    if topk < 1 or cfg.max_tree_nodes < 1:
        raise ValueError("invalid topk/max_tree_nodes")
    # * beam_width = 每层 frontier 行数上限, 也是每层全局 topk 的 k;topk=8, max_tree_nodes=64 -> 8
    beam_width = min(topk, cfg.max_tree_nodes)

    root_topk_ids, root_topk_log_probabilities = _topk_target_log_probs(
        draft_model, root_logits, beam_width
    )
    root_token_ids = root_topk_ids[0]
    root_log_probabilities = root_topk_log_probabilities[0]
    root_count = int(root_token_ids.shape[0])

    # * cumulative_score = 根到该节点路径上 log_prob 之和, 是最终剪枝的唯一依据
    token_id_chunks = [root_token_ids]
    parent_chunks = [
        torch.full((root_count,), -1, dtype=torch.long, device=device)
    ]
    cumulative_score_chunks = [root_log_probabilities]

    # frontier 的每一行是一条活跃路径, batch 内路径互不影响.
    frontier_tokens = root_token_ids.view(root_count, 1)
    frontier_hidden = root_hidden.expand(root_count, -1).contiguous()
    root_key, root_value = root_kv
    # * 8 条路径各自带一份前缀 KV, 之后每层按父节点行 index_select 分叉
    frontier_key = root_key.expand(root_count, *root_key.shape[1:]).contiguous()
    frontier_value = root_value.expand(root_count, *root_value.shape[1:]).contiguous()
    # * frontier_scores[i] = 第 i 条路径的累计 log_prob;根层只走一步, 等于根候选自己的 log_prob
    frontier_scores = root_log_probabilities
    # * frontier_global_indices[i] = 第 i 条路径末节点在全树节点数组里的下标;根层就是 0..7
    frontier_global_indices = torch.arange(root_count, device=device)

    # * total_candidates = 已写进 chunks 的节点数(全树下标计数器);topk=8, num_steps=8 -> 8+7*64=456,
    # * 最后由 _compact_tree_by_score 压到 max_tree_nodes=64
    total_candidates = root_count
    node_depth = 1

    for _ in range(1, cfg.num_steps):
        frontier_size = int(frontier_tokens.shape[0])
        if frontier_size == 0:
            break

        # 当前层所有活跃路径只做一次 draft forward.
        child_logits, child_hidden, child_kv = draft_model.step(
            frontier_tokens,
            frontier_hidden,
            (frontier_key, frontier_value),
            draft_kv_length + node_depth - 1 + rope_delta,
        )
        child_topk_ids, child_topk_log_probabilities = _topk_target_log_probs(
            draft_model, child_logits, beam_width
        )
        candidate_width = int(child_topk_ids.shape[1])
        # * 本层候选总数 N*K;稳态 N=8, K=8 -> candidate_count=64
        candidate_count = frontier_size * candidate_width

        # [N,K] 按父节点优先展平, 与串行版的候选创建顺序一致.
        # * 展平顺序决定了下面 // candidate_width 能还原父行号
        # * 例:N=2,K=2, frontier_scores=[-0.1,-0.2], child_log_probs=[[-1,-2],[-3,-4]]
        # *   -> flat_candidate_scores=[-1.1,-2.1,-3.2,-4.2](前 2 个属父 0, 后 2 个属父 1)
        flat_candidate_scores = (
            frontier_scores.unsqueeze(1) + child_topk_log_probabilities
        ).reshape(-1)
        flat_candidate_token_ids = child_topk_ids.reshape(-1)
        flat_parent_global_indices = frontier_global_indices.repeat_interleave(
            candidate_width
        )

        # 所有候选都留给最终按分数剪枝, 不只保留进入下一层的 beam.
        # * 所以下面的 topk 只决定"谁继续展开", 不会把节点从树里删掉
        token_id_chunks.append(flat_candidate_token_ids)
        parent_chunks.append(flat_parent_global_indices)
        cumulative_score_chunks.append(flat_candidate_scores)

        # 在整个 frontier 的 N*K 个候选中选下一层 beam, 不再逐父节点保留.
        # * 跨父节点全局竞争:高分父节点可独占多个名额, 低分父节点可能一个都选不到
        selected_count = min(beam_width, candidate_count)
        selected_scores, selected_flat_indices = torch.topk(
            flat_candidate_scores, k=selected_count, dim=-1
        )
        # * 展平下标 // K 还原父节点在 frontier 的行号;例:flat 下标 5, K=8 -> 行 0
        selected_parent_rows = selected_flat_indices // candidate_width

        # * token 取候选本身, hidden/KV 取其父节点那一行(父节点 step 的产物)
        frontier_tokens = flat_candidate_token_ids.index_select(
            0, selected_flat_indices
        ).view(selected_count, 1)
        frontier_hidden = child_hidden.index_select(0, selected_parent_rows)
        frontier_key = child_kv[0].index_select(0, selected_parent_rows)
        frontier_value = child_kv[1].index_select(0, selected_parent_rows)
        # * 选中者成为新路径的累计分;全树下标 = 本层起始下标 + 展平下标
        frontier_scores = selected_scores
        frontier_global_indices = total_candidates + selected_flat_indices

        total_candidates += candidate_count
        node_depth += 1

    # 只在整棵树展开结束后取回数据, 不做逐节点 D2H.
    token_ids = torch.cat(token_id_chunks).tolist()
    parent = torch.cat(parent_chunks).tolist()
    cumulative_log_probabilities = torch.cat(cumulative_score_chunks).tolist()
    return _compact_tree_by_score(
        token_ids,
        parent,
        cumulative_log_probabilities,
        cfg.max_tree_nodes,
    )


def expand_draft_tree_ar(
    cfg: Eagle3SglConfig,
    draft_model,
    root_logits: torch.Tensor,
    root_hidden: torch.Tensor,
    root_kv,
    draft_kv_length: int,
    *,
    device: torch.device,
    rope_delta: int = 0,
) -> TreeLayout:
    """按配置选择 EAGLE2 累计分数树(batch)或原 BFS 树."""
    if cfg.draft_tree_mode == "eagle2_batch":
        return _expand_draft_tree_eagle2_batch_ar(
            cfg,
            draft_model,
            root_logits,
            root_hidden,
            root_kv,
            draft_kv_length,
            device=device,
            rope_delta=rope_delta,
        )
    return _expand_draft_tree_bfs_ar(
        cfg,
        draft_model,
        root_logits,
        root_hidden,
        root_kv,
        draft_kv_length,
        device=device,
        rope_delta=rope_delta,
    )
