"""Etapa 1 da metodologia: inspeção estrutural e diagnóstico de qualidade dos CSVs."""

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict

import pandas as pd


def _inspect_small_table(path: Path, key_col: str, name: str) -> Dict[str, Any]:
    """Inspeciona tabelas que cabem em memória (users_filtered e anime_filtered)."""
    df = pd.read_csv(path, low_memory=False)
    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    info: Dict[str, Any] = {
        "arquivo": str(path.name),
        "total_registros": int(len(df)),
        "total_colunas": int(len(df.columns)),
        "colunas_e_tipos": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "valores_ausentes": missing_counts,
        "duplicatas_linha_completa": int(df.duplicated().sum()),
        f"duplicatas_{key_col}": int(df[key_col].duplicated().sum()) if key_col in df.columns else None,
    }

    if name == "users" and "gender" in df.columns:
        gender_dist = df["gender"].fillna("<AUSENTE>").astype(str).value_counts().to_dict()
        info["distribuicao_gender"] = {str(k): int(v) for k, v in gender_dist.items()}
        if "username" in df.columns:
            info["duplicatas_username"] = int(df["username"].duplicated().sum())

    if name == "anime" and "genre" in df.columns:
        empty_genre = int(df["genre"].isna().sum() + (df["genre"].fillna("").astype(str).str.strip() == "").sum())
        info["animes_sem_genero"] = empty_genre
        if "type" in df.columns:
            type_dist = df["type"].fillna("<AUSENTE>").astype(str).value_counts().to_dict()
            info["distribuicao_type"] = {str(k): int(v) for k, v in type_dist.items()}

    return info


def _inspect_animelists_chunked(path: Path, chunksize: int) -> Dict[str, Any]:
    """Inspeciona animelists_filtered.csv em blocos para suportar ~35M+ linhas sem estourar RAM."""
    total_rows = 0
    missing_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    score_counts: Counter[str] = Counter()
    invalid_scores = 0
    negative_watched = 0
    dtypes_dict: Dict[str, str] = {}
    columns = []

    reader = pd.read_csv(
        path,
        chunksize=chunksize,
        low_memory=False,
    )

    for idx, chunk in enumerate(reader):
        if idx == 0:
            columns = list(chunk.columns)
            dtypes_dict = {col: str(dtype) for col, dtype in chunk.dtypes.items()}

        total_rows += len(chunk)
        for col, cnt in chunk.isna().sum().items():
            if cnt > 0:
                missing_counts[col] += int(cnt)

        if "my_status" in chunk.columns:
            vc = chunk["my_status"].fillna(-1).astype(str).value_counts()
            for k, v in vc.items():
                status_counts[str(k)] += int(v)

        if "my_score" in chunk.columns:
            scores = pd.to_numeric(chunk["my_score"], errors="coerce")
            invalid_mask = scores.isna() | (scores < 0) | (scores > 10)
            invalid_scores += int(invalid_mask.sum())
            vc_score = scores.fillna(-1).astype(int).astype(str).value_counts()
            for k, v in vc_score.items():
                score_counts[str(k)] += int(v)

        if "my_watched_episodes" in chunk.columns:
            watched = pd.to_numeric(chunk["my_watched_episodes"], errors="coerce")
            negative_watched += int((watched < 0).sum())

    return {
        "arquivo": str(path.name),
        "total_registros": int(total_rows),
        "total_colunas": len(columns),
        "colunas_e_tipos": dtypes_dict,
        "valores_ausentes": dict(missing_counts),
        "distribuicao_my_status": dict(sorted(status_counts.items())),
        "distribuicao_my_score": dict(sorted(score_counts.items(), key=lambda kv: int(kv[0]) if kv[0].lstrip("-").isdigit() else 999)),
        "notas_fora_intervalo_0_10": int(invalid_scores),
        "episodios_assistidos_negativos": int(negative_watched),
    }


def run_inspection(files: Dict[str, Path], output_dir: Path, chunksize: int = 500_000) -> Dict[str, Any]:
    """Executa a inspeção dos três arquivos e salva o relatório em JSON e texto legível."""
    report = {
        "users": _inspect_small_table(files["users"], key_col="user_id", name="users"),
        "anime": _inspect_small_table(files["anime"], key_col="anime_id", name="anime"),
        "animelists": _inspect_animelists_chunked(files["animelists"], chunksize=chunksize),
    }

    json_path = output_dir / "relatorio_inspecao.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    txt_path = output_dir / "relatorio_inspecao.txt"
    with txt_path.open("w", encoding="utf-8") as f:
        for section, data in report.items():
            f.write(f"=== {section.upper()} ({data['arquivo']}) ===\n")
            f.write(f"Total de registros: {data['total_registros']:,}\n")
            f.write(f"Total de colunas: {data['total_colunas']}\n")
            f.write(f"Valores ausentes: {data['valores_ausentes']}\n")
            if "distribuicao_gender" in data:
                f.write(f"Distribuição de gênero: {data['distribuicao_gender']}\n")
            if "animes_sem_genero" in data:
                f.write(f"Animes sem gênero narrativo: {data['animes_sem_genero']}\n")
            if "distribuicao_my_status" in data:
                f.write(f"Distribuição de my_status: {data['distribuicao_my_status']}\n")
                f.write(f"Notas fora de [0, 10]: {data['notas_fora_intervalo_0_10']}\n")
            f.write("\n")

    return report
