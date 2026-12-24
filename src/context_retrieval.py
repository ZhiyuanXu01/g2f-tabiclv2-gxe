"""Leak-free agro-climatic Mega-Environment & genetic dual context retrieval."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return mat / norms


def sample_global_context(
    train_df: pd.DataFrame,
    max_context: int,
    seed: int = 42,
) -> np.ndarray:
    """Stratified uniform sampling across unique training environments."""
    n_total = len(train_df)
    if n_total <= max_context:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    env_groups = train_df.groupby("Env", sort=True).indices
    n_envs = len(env_groups)
    base_per_env = max(1, max_context // n_envs)

    selected: list[int] = []
    leftover_pool: list[int] = []
    for env in sorted(env_groups.keys()):
        idx = np.asarray(env_groups[env], dtype=np.int64)
        if len(idx) <= base_per_env:
            selected.extend(idx.tolist())
        else:
            chosen = rng.choice(idx, size=base_per_env, replace=False)
            selected.extend(chosen.tolist())
            mask = np.isin(idx, chosen, invert=True)
            leftover_pool.extend(idx[mask].tolist())

    if len(selected) < max_context and leftover_pool:
        need = min(max_context - len(selected), len(leftover_pool))
        extra = rng.choice(np.asarray(leftover_pool, dtype=np.int64), size=need, replace=False)
        selected.extend(extra.tolist())
    elif len(selected) > max_context:
        selected = rng.choice(np.asarray(selected, dtype=np.int64), size=max_context, replace=False).tolist()

    return np.sort(np.unique(np.asarray(selected, dtype=np.int64)))


def sample_global_context_nested(
    train_df: pd.DataFrame,
    max_context: int,
    seed: int = 42,
) -> np.ndarray:
    """Deterministic stratified round-robin ordering guaranteeing K1 < K2 => S(K1) subset S(K2)."""
    n_total = len(train_df)
    if max_context <= 0 or n_total <= max_context:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    env_groups = train_df.groupby("Env", sort=True).indices
    sorted_envs = sorted(env_groups.keys())
    perm_by_env = {env: rng.permutation(np.asarray(env_groups[env], dtype=np.int64)) for env in sorted_envs}
    max_len = max(len(v) for v in perm_by_env.values())

    ordered: list[int] = []
    for r in range(max_len):
        round_items = [int(perm_by_env[env][r]) for env in sorted_envs if len(perm_by_env[env]) > r]
        if len(round_items) > 1:
            round_arr = np.asarray(round_items, dtype=np.int64)
            ordered.extend(round_arr[rng.permutation(len(round_arr))].tolist())
        else:
            ordered.extend(round_items)
        if len(ordered) >= max_context:
            break

    return np.sort(np.asarray(ordered[:max_context], dtype=np.int64))


def retrieve_climate_cluster_indices(
    train_df: pd.DataFrame,
    target_envs: list[str],
    env_vec_by_env: dict[str, np.ndarray],
    max_context: int,
    seed: int = 42,
) -> np.ndarray:
    """Strictly environmental-covariate retrieval ordered by cosine similarity to target cluster centroid."""
    n_total = len(train_df)
    if max_context <= 0 or n_total <= max_context:
        return np.arange(n_total, dtype=np.int64)

    rng = np.random.default_rng(seed)
    te_mat = _l2_normalize(np.vstack([env_vec_by_env[str(e)] for e in sorted(set(target_envs))]).astype(np.float64))
    te_centroid = _l2_normalize(te_mat.mean(axis=0, keepdims=True)).ravel()

    env_groups = train_df.groupby("Env", sort=True).indices
    tr_envs = sorted(env_groups.keys())
    tr_mat = _l2_normalize(np.vstack([env_vec_by_env[e] for e in tr_envs]).astype(np.float64))
    sims = tr_mat @ te_centroid
    ranked_envs = [env for _, env in sorted(zip((-sims).tolist(), tr_envs))]

    ordered: list[int] = []
    for env in ranked_envs:
        idx = rng.permutation(np.asarray(env_groups[env], dtype=np.int64))
        ordered.extend(idx.tolist())
        if len(ordered) >= max_context:
            break

    return np.sort(np.asarray(ordered[:max_context], dtype=np.int64))


class MegaEnvDualRetriever:
    """Clusters target environments into Mega-Environments and retrieves dual G+E context."""

    @staticmethod
    def cluster_target_envs(
        test_df: pd.DataFrame,
        env_vec_by_env: dict[str, np.ndarray],
        n_mega_envs: int = 4,
        seed: int = 42,
    ) -> dict[int, list[str]]:
        uniq_envs = sorted(test_df["Env"].astype(str).unique().tolist())
        k = min(int(n_mega_envs), len(uniq_envs))
        if k <= 1:
            return {0: uniq_envs}

        mat = np.vstack([env_vec_by_env[e] for e in uniq_envs]).astype(np.float64)
        mat_norm = _l2_normalize(mat)
        km = KMeans(n_clusters=k, n_init=10, random_state=int(seed))
        labels = km.fit_predict(mat_norm)

        clusters: dict[int, list[str]] = {}
        for env, cid in zip(uniq_envs, labels):
            clusters.setdefault(int(cid), []).append(env)
        return {cid: sorted(envs) for cid, envs in sorted(clusters.items())}

    @staticmethod
    def retrieve_context_indices(
        train_df: pd.DataFrame,
        test_cluster_df: pd.DataFrame,
        env_vec_by_env: dict[str, np.ndarray],
        hybrid_vec_by_hybrid: dict[str, np.ndarray],
        max_context: int,
        top_k_train_envs: int = 30,
        global_anchor_frac: float = 0.25,
        env_sim_weight: float = 0.65,
        geno_sim_weight: float = 0.35,
        seed: int = 42,
    ) -> np.ndarray:
        n_train = len(train_df)
        if n_train <= max_context:
            return np.arange(n_train, dtype=np.int64)

        rng = np.random.default_rng(seed)

        # 1. Target Mega-Environment centroid in L2-normalized Env space
        te_envs = sorted(test_cluster_df["Env"].astype(str).unique().tolist())
        te_env_mat = _l2_normalize(np.vstack([env_vec_by_env[e] for e in te_envs]).astype(np.float64))
        te_env_centroid = te_env_mat.mean(axis=0, keepdims=True)
        te_env_centroid = _l2_normalize(te_env_centroid).ravel()

        tr_envs = sorted(train_df["Env"].astype(str).unique().tolist())
        tr_env_mat = _l2_normalize(np.vstack([env_vec_by_env[e] for e in tr_envs]).astype(np.float64))
        env_sims = tr_env_mat @ te_env_centroid
        env_sim_map = {e: float(s) for e, s in zip(tr_envs, env_sims)}

        # 2. Target genetic centroid in L2-normalized Genotype PCA space
        te_hybs = [h for h in test_cluster_df["Hybrid"].astype(str).unique().tolist() if h in hybrid_vec_by_hybrid]
        if te_hybs:
            te_g_mat = _l2_normalize(np.vstack([hybrid_vec_by_hybrid[h] for h in te_hybs]).astype(np.float64))
            te_g_centroid = _l2_normalize(te_g_mat.mean(axis=0, keepdims=True)).ravel()
        else:
            te_g_centroid = None

        tr_hybs = sorted(train_df["Hybrid"].astype(str).unique().tolist())
        geno_sim_map: dict[str, float] = {}
        if te_g_centroid is not None:
            valid_tr_hybs = [h for h in tr_hybs if h in hybrid_vec_by_hybrid]
            if valid_tr_hybs:
                tr_g_mat = _l2_normalize(
                    np.vstack([hybrid_vec_by_hybrid[h] for h in valid_tr_hybs]).astype(np.float64)
                )
                g_sims = tr_g_mat @ te_g_centroid
                geno_sim_map = {h: float(s) for h, s in zip(valid_tr_hybs, g_sims)}

        # 3. Top-K agro-climatically similar training environments
        k_env = min(int(top_k_train_envs), len(tr_envs))
        top_envs = sorted(tr_envs, key=lambda e: env_sim_map[e], reverse=True)[:k_env]
        top_env_set = set(top_envs)

        n_local_target = int(round(max_context * (1.0 - float(global_anchor_frac))))
        n_local_target = max(1, min(n_local_target, max_context))

        tr_env_arr = train_df["Env"].astype(str).to_numpy()
        tr_hyb_arr = train_df["Hybrid"].astype(str).to_numpy()
        local_mask = np.array([e in top_env_set for e in tr_env_arr], dtype=bool)
        local_positions = np.where(local_mask)[0]

        local_scores = np.array(
            [
                env_sim_weight * env_sim_map[tr_env_arr[i]]
                + geno_sim_weight * geno_sim_map.get(tr_hyb_arr[i], 0.0)
                for i in local_positions
            ],
            dtype=np.float64,
        )

        # Cap per-Env rows so one huge historical trial does not monopolize the local context
        per_env_cap = max(30, int(np.ceil(n_local_target / max(1, min(k_env, 12)))))
        capped_indices: list[int] = []
        capped_scores: list[float] = []
        by_env: dict[str, list[tuple[int, float]]] = {}
        for pos, sc in zip(local_positions.tolist(), local_scores.tolist()):
            by_env.setdefault(tr_env_arr[pos], []).append((pos, sc))

        for env_name, pairs in by_env.items():
            pairs.sort(key=lambda x: x[1], reverse=True)
            for pos, sc in pairs[:per_env_cap]:
                capped_indices.append(pos)
                capped_scores.append(sc)

        if len(capped_indices) <= n_local_target:
            local_selected = np.asarray(capped_indices, dtype=np.int64)
        else:
            order = np.argsort(np.asarray(capped_scores))[::-1][:n_local_target]
            local_selected = np.asarray([capped_indices[j] for j in order], dtype=np.int64)

        # 4. Global anchor stratified across remaining training rows
        n_anchor_target = max_context - len(local_selected)
        if n_anchor_target > 0:
            selected_mask = np.zeros(n_train, dtype=bool)
            selected_mask[local_selected] = True
            rem_positions = np.where(~selected_mask)[0]
            if len(rem_positions) <= n_anchor_target:
                anchor_selected = rem_positions
            else:
                rem_df = train_df.iloc[rem_positions]
                rem_rel_idx = sample_global_context(rem_df, n_anchor_target, seed=seed + 101)
                anchor_selected = rem_positions[rem_rel_idx]
            combined = np.concatenate([local_selected, anchor_selected])
        else:
            combined = local_selected

        return np.sort(np.unique(combined)).astype(np.int64)
