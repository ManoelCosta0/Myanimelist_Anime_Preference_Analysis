"""Etapas 1 a 4 da metodologia: seleção, tratamento, integração e agregação por usuário."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .config import MAL_STATUS_MAP, PipelineConfig


@dataclass
class PreparedUsers:
    usernames: np.ndarray
    genders: np.ndarray
    gender_labels: List[str]
    gender_idx: np.ndarray
    username_to_idx: Dict[str, int]
    stats: Dict[str, int]


@dataclass
class PreparedAnimes:
    anime_ids: np.ndarray
    genre_names: List[str]
    anime_genre_matrix: np.ndarray  # shape (n_animes, n_genres), uint8
    anime_id_to_idx: Dict[int, int]
    stats: Dict[str, int]


def prepare_users(users_path: Path, valid_genders: List[str]) -> PreparedUsers:
    """Carrega users_filtered.csv, trata duplicatas e filtra usuários com gênero válido."""
    df = pd.read_csv(users_path, usecols=["username", "user_id", "gender"], low_memory=False)
    total_raw = len(df)

    df["username"] = df["username"].astype("string").str.strip()
    df["gender"] = df["gender"].astype("string").str.strip()

    missing_username = int(df["username"].isna().sum() + (df["username"] == "").sum())
    df = df[df["username"].notna() & (df["username"] != "")]

    dup_username = int(df["username"].duplicated(keep="first").sum())
    df = df.drop_duplicates(subset=["username"], keep="first")

    missing_gender = int(df["gender"].isna().sum() + (df["gender"] == "").sum())
    df = df[df["gender"].notna() & (df["gender"] != "")]

    if valid_genders:
        allowed_set = set(valid_genders)
        invalid_gender_count = int((~df["gender"].isin(allowed_set)).sum())
        df = df[df["gender"].isin(allowed_set)]
        gender_labels = [g for g in valid_genders if g in set(df["gender"].unique())]
    else:
        invalid_gender_count = 0
        gender_labels = sorted(df["gender"].unique().tolist())

    df = df.reset_index(drop=True)
    gender_to_idx = {g: i for i, g in enumerate(gender_labels)}

    usernames = df["username"].to_numpy(dtype=object)
    genders = df["gender"].to_numpy(dtype=object)
    gender_idx = np.array([gender_to_idx[g] for g in genders], dtype=np.int16)
    username_to_idx = {u: i for i, u in enumerate(usernames)}

    stats = {
        "usuarios_brutos": int(total_raw),
        "removidos_username_ausente": missing_username,
        "removidos_username_duplicado": dup_username,
        "removidos_gender_ausente": missing_gender,
        "removidos_gender_fora_escopo": invalid_gender_count,
        "usuarios_elegiveis": int(len(df)),
    }

    return PreparedUsers(
        usernames=usernames,
        genders=genders,
        gender_labels=gender_labels,
        gender_idx=gender_idx,
        username_to_idx=username_to_idx,
        stats=stats,
    )


def prepare_animes(anime_path: Path) -> PreparedAnimes:
    """Carrega anime_filtered.csv, limpa duplicatas e codifica a matriz binária anime x gênero narrativo."""
    df = pd.read_csv(anime_path, usecols=["anime_id", "title", "genre"], low_memory=False)
    total_raw = len(df)

    df["anime_id"] = pd.to_numeric(df["anime_id"], errors="coerce")
    invalid_id = int(df["anime_id"].isna().sum())
    df = df[df["anime_id"].notna()].copy()
    df["anime_id"] = df["anime_id"].astype(np.int64)

    dup_id = int(df["anime_id"].duplicated(keep="first").sum())
    df = df.drop_duplicates(subset=["anime_id"], keep="first")

    df["genre"] = df["genre"].fillna("").astype(str)
    parsed_genres: List[List[str]] = []
    has_genre_mask = []
    unique_genres = set()

    for raw_g in df["genre"]:
        tokens = [tok.strip() for tok in raw_g.split(",") if tok.strip()]
        # Remove eventuais gêneros repetidos no mesmo anime
        dedup_tokens = list(dict.fromkeys(tokens))
        parsed_genres.append(dedup_tokens)
        has_genre_mask.append(len(dedup_tokens) > 0)
        unique_genres.update(dedup_tokens)

    has_genre_arr = np.array(has_genre_mask, dtype=bool)
    no_genre_count = int((~has_genre_arr).sum())

    df = df[has_genre_arr].reset_index(drop=True)
    parsed_genres = [g for g, keep in zip(parsed_genres, has_genre_arr) if keep]

    genre_names = sorted(unique_genres)
    genre_to_idx = {g: i for i, g in enumerate(genre_names)}

    n_animes = len(df)
    n_genres = len(genre_names)
    anime_genre_matrix = np.zeros((n_animes, n_genres), dtype=np.uint8)
    for row_i, g_list in enumerate(parsed_genres):
        for g_name in g_list:
            anime_genre_matrix[row_i, genre_to_idx[g_name]] = 1

    anime_ids = df["anime_id"].to_numpy(dtype=np.int64)
    anime_id_to_idx = {int(aid): i for i, aid in enumerate(anime_ids)}

    stats = {
        "animes_brutos": int(total_raw),
        "removidos_id_invalido": invalid_id,
        "removidos_id_duplicado": dup_id,
        "removidos_sem_genero_narrativo": no_genre_count,
        "animes_elegiveis": int(n_animes),
        "total_generos_narrativos": int(n_genres),
    }

    return PreparedAnimes(
        anime_ids=anime_ids,
        genre_names=genre_names,
        anime_genre_matrix=anime_genre_matrix,
        anime_id_to_idx=anime_id_to_idx,
        stats=stats,
    )


def run_processing(files: Dict[str, Path], config: PipelineConfig) -> Dict[str, Any]:
    """Processa animelists_filtered.csv em blocos e gera matrizes agregadas por usuário."""
    users = prepare_users(files["users"], config.valid_genders)
    animes = prepare_animes(files["anime"])

    n_users = len(users.usernames)
    n_animes = len(animes.anime_ids)
    n_genres = len(animes.genre_names)
    n_genders = len(users.gender_labels)

    if n_users == 0 or n_animes == 0 or n_genres == 0:
        raise ValueError("Nenhum usuário ou anime elegível encontrado após a filtragem inicial.")

    status_codes = sorted(MAL_STATUS_MAP.keys())
    status_to_idx = {code: i for i, code in enumerate(status_codes)}
    n_statuses = len(status_codes)

    # Matrizes agregadas por usuário (uso de memória muito reduzido: ~20 MB para 116k x 43)
    completed_genre_counts = np.zeros((n_users, n_genres), dtype=np.int32)
    completed_total_animes = np.zeros(n_users, dtype=np.int32)

    rated_genre_sum = np.zeros((n_users, n_genres), dtype=np.float64)
    rated_genre_count = np.zeros((n_users, n_genres), dtype=np.int32)
    rated_total_animes = np.zeros(n_users, dtype=np.int32)
    rated_total_score_sum = np.zeros(n_users, dtype=np.float64)

    rated_completed_genre_sum = np.zeros((n_users, n_genres), dtype=np.float64)
    rated_completed_genre_count = np.zeros((n_users, n_genres), dtype=np.int32)

    status_by_gender = np.zeros((n_genders, n_statuses), dtype=np.int64)

    funnel = {
        "registros_brutos_animelists": 0,
        "removidos_campos_chave_ausentes": 0,
        "removidos_usuario_sem_genero_valido": 0,
        "removidos_anime_inexistente_ou_sem_genero": 0,
        "removidos_duplicata_no_bloco": 0,
        "removidos_status_invalido": 0,
        "registros_validos_integrados": 0,
        "registros_concluidos_status_2": 0,
        "registros_com_nota_valida_1_a_10": 0,
        "registros_concluidos_com_nota": 0,
    }

    usecols = ["username", "anime_id", "my_score", "my_status"]
    reader = pd.read_csv(
        files["animelists"],
        usecols=usecols,
        chunksize=config.chunksize,
        low_memory=False,
    )

    anime_genre_dense = animes.anime_genre_matrix.astype(np.int32)

    for chunk in reader:
        funnel["registros_brutos_animelists"] += len(chunk)

        chunk["username"] = chunk["username"].astype("string").str.strip()
        chunk["anime_id"] = pd.to_numeric(chunk["anime_id"], errors="coerce")
        chunk["my_status"] = pd.to_numeric(chunk["my_status"], errors="coerce")
        chunk["my_score"] = pd.to_numeric(chunk["my_score"], errors="coerce")

        valid_key_mask = chunk["username"].notna() & (chunk["username"] != "") & chunk["anime_id"].notna()
        funnel["removidos_campos_chave_ausentes"] += int((~valid_key_mask).sum())
        chunk = chunk[valid_key_mask]
        if chunk.empty:
            continue

        # Mapeamento de usuário
        u_idx_series = chunk["username"].map(users.username_to_idx)
        valid_user_mask = u_idx_series.notna()
        funnel["removidos_usuario_sem_genero_valido"] += int((~valid_user_mask).sum())
        chunk = chunk[valid_user_mask].copy()
        if chunk.empty:
            continue
        chunk["u_idx"] = u_idx_series[valid_user_mask].astype(np.int32)

        # Mapeamento de anime
        a_idx_series = chunk["anime_id"].astype(np.int64).map(animes.anime_id_to_idx)
        valid_anime_mask = a_idx_series.notna()
        funnel["removidos_anime_inexistente_ou_sem_genero"] += int((~valid_anime_mask).sum())
        chunk = chunk[valid_anime_mask].copy()
        if chunk.empty:
            continue
        chunk["a_idx"] = a_idx_series[valid_anime_mask].astype(np.int32)

        # Deduplicação por (u_idx, a_idx) dentro do bloco
        before_dedup = len(chunk)
        chunk = chunk.drop_duplicates(subset=["u_idx", "a_idx"], keep="first")
        funnel["removidos_duplicata_no_bloco"] += int(before_dedup - len(chunk))

        # Status válidos do MyAnimeList (1, 2, 3, 4, 6)
        s_idx_series = chunk["my_status"].map(status_to_idx)
        valid_status_mask = s_idx_series.notna()
        funnel["removidos_status_invalido"] += int((~valid_status_mask).sum())
        chunk = chunk[valid_status_mask].copy()
        if chunk.empty:
            continue
        chunk["s_idx"] = s_idx_series[valid_status_mask].astype(np.int16)

        n_valid = len(chunk)
        funnel["registros_validos_integrados"] += n_valid

        u_arr = chunk["u_idx"].to_numpy(dtype=np.int32)
        a_arr = chunk["a_idx"].to_numpy(dtype=np.int32)
        s_arr = chunk["s_idx"].to_numpy(dtype=np.int16)
        g_arr = users.gender_idx[u_arr]

        # Distribuição de status por gênero do usuário
        flat_gs = g_arr.astype(np.int64) * n_statuses + s_arr.astype(np.int64)
        status_counts = np.bincount(flat_gs, minlength=n_genders * n_statuses)
        status_by_gender += status_counts.reshape(n_genders, n_statuses)

        # 1) Consumo principal: animes concluídos (my_status == 2)
        comp_mask = chunk["my_status"].to_numpy() == 2
        if np.any(comp_mask):
            u_comp = u_arr[comp_mask]
            a_comp = a_arr[comp_mask]
            funnel["registros_concluidos_status_2"] += int(len(u_comp))

            completed_total_animes += np.bincount(u_comp, minlength=n_users).astype(np.int32)
            mat_comp = csr_matrix(
                (np.ones(len(u_comp), dtype=np.int32), (u_comp, a_comp)),
                shape=(n_users, n_animes),
            )
            completed_genre_counts += mat_comp @ anime_genre_dense

        # 2) Avaliações separadas: notas válidas entre 1 e 10 (0 significa não avaliado)
        scores_arr = chunk["my_score"].to_numpy(dtype=np.float64)
        rated_mask = np.isfinite(scores_arr) & (scores_arr >= 1.0) & (scores_arr <= 10.0)
        if np.any(rated_mask):
            u_rat = u_arr[rated_mask]
            a_rat = a_arr[rated_mask]
            sc_rat = scores_arr[rated_mask]
            funnel["registros_com_nota_valida_1_a_10"] += int(len(u_rat))

            rated_total_animes += np.bincount(u_rat, minlength=n_users).astype(np.int32)
            rated_total_score_sum += np.bincount(u_rat, weights=sc_rat, minlength=n_users)

            mat_rat_cnt = csr_matrix(
                (np.ones(len(u_rat), dtype=np.int32), (u_rat, a_rat)),
                shape=(n_users, n_animes),
            )
            mat_rat_sum = csr_matrix(
                (sc_rat, (u_rat, a_rat)),
                shape=(n_users, n_animes),
            )
            rated_genre_count += mat_rat_cnt @ anime_genre_dense
            rated_genre_sum += mat_rat_sum @ anime_genre_dense

        # 3) Avaliações apenas em animes concluídos (para análise de sensibilidade)
        rated_comp_mask = comp_mask & rated_mask
        if np.any(rated_comp_mask):
            u_rc = u_arr[rated_comp_mask]
            a_rc = a_arr[rated_comp_mask]
            sc_rc = scores_arr[rated_comp_mask]
            funnel["registros_concluidos_com_nota"] += int(len(u_rc))

            mat_rc_cnt = csr_matrix(
                (np.ones(len(u_rc), dtype=np.int32), (u_rc, a_rc)),
                shape=(n_users, n_animes),
            )
            mat_rc_sum = csr_matrix(
                (sc_rc, (u_rc, a_rc)),
                shape=(n_users, n_animes),
            )
            rated_completed_genre_count += mat_rc_cnt @ anime_genre_dense
            rated_completed_genre_sum += mat_rc_sum @ anime_genre_dense

    # Filtro final de usuários com mínimo de animes concluídos
    eligible_mask = completed_total_animes >= config.min_completed_animes
    excluded_below_min = int((~eligible_mask).sum())

    funnel_summary = {
        "usuarios": users.stats,
        "animes": animes.stats,
        "animelists": funnel,
        "usuarios_excluidos_abaixo_min_concluidos": excluded_below_min,
        "usuarios_finais_analise": int(eligible_mask.sum()),
        "min_completed_animes": int(config.min_completed_animes),
    }

    # Salva funil de seleção e tratamento
    with (config.output_dir / "relatorio_processamento.json").open("w", encoding="utf-8") as f:
        json.dump(funnel_summary, f, indent=2, ensure_ascii=False)

    funnel_rows = []
    for section, metrics in [("usuarios", users.stats), ("animes", animes.stats), ("animelists", funnel)]:
        for k, v in metrics.items():
            funnel_rows.append({"tabela": section, "metrica": k, "quantidade": v})
    funnel_rows.append(
        {"tabela": "amostra_final", "metrica": "usuarios_excluidos_abaixo_min_concluidos", "quantidade": excluded_below_min}
    )
    funnel_rows.append(
        {"tabela": "amostra_final", "metrica": "usuarios_finais_analise", "quantidade": int(eligible_mask.sum())}
    )
    pd.DataFrame(funnel_rows).to_csv(config.tables_dir / "funnel_limpeza.csv", index=False)

    # Salva distribuição de status por gênero
    status_rows = []
    for g_i, g_label in enumerate(users.gender_labels):
        total_g = int(status_by_gender[g_i].sum())
        for s_i, s_code in enumerate(status_codes):
            cnt = int(status_by_gender[g_i, s_i])
            status_rows.append(
                {
                    "gender": g_label,
                    "status_code": s_code,
                    "status_label": MAL_STATUS_MAP[s_code],
                    "registros": cnt,
                    "proporcao_no_genero": (cnt / total_g) if total_g > 0 else 0.0,
                }
            )
    pd.DataFrame(status_rows).to_csv(config.tables_dir / "status_por_genero.csv", index=False)

    # Filtra vetores e matrizes para usuários elegíveis e salva artefato compacto
    np.savez_compressed(
        config.output_dir / "processed_aggregates.npz",
        gender_idx=users.gender_idx[eligible_mask],
        completed_total_animes=completed_total_animes[eligible_mask],
        completed_genre_counts=completed_genre_counts[eligible_mask],
        rated_total_animes=rated_total_animes[eligible_mask],
        rated_total_score_sum=rated_total_score_sum[eligible_mask],
        rated_genre_sum=rated_genre_sum[eligible_mask],
        rated_genre_count=rated_genre_count[eligible_mask],
        rated_completed_genre_sum=rated_completed_genre_sum[eligible_mask],
        rated_completed_genre_count=rated_completed_genre_count[eligible_mask],
    )

    with (config.output_dir / "processed_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "gender_labels": users.gender_labels,
                "genre_names": animes.genre_names,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    return funnel_summary
