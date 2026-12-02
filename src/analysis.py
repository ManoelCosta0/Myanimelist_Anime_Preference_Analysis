"""Etapa 5 da metodologia: análise comparativa, testes estatísticos e visualização."""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from .config import PipelineConfig


def _benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Ajuste de p-valores para múltiplos testes pelo método Benjamini-Hochberg (FDR)."""
    p = np.asarray(p_values, dtype=np.float64)
    out = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not np.any(valid):
        return out

    pv = p[valid]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    # Garante monotonicidade de trás para frente
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)

    restored = np.empty_like(adj)
    restored[order] = adj
    out[valid] = restored
    return out


def _kruskal_with_epsilon2(groups: List[np.ndarray]) -> Tuple[float, float, float]:
    """Executa Kruskal-Wallis e calcula tamanho de efeito epsilon-quadrado."""
    valid_groups = [g for g in groups if len(g) > 0]
    if len(valid_groups) < 2:
        return np.nan, np.nan, np.nan
    # Verifica se há variação nos dados combinados
    combined = np.concatenate(valid_groups)
    if np.all(combined == combined[0]):
        return 0.0, 1.0, 0.0
    h_stat, p_val = stats.kruskal(*valid_groups)
    n_total = len(combined)
    k = len(valid_groups)
    eps2 = max(0.0, (h_stat - k + 1) / (n_total - k)) if n_total > k else np.nan
    return float(h_stat), float(p_val), float(eps2)


def _mannwhitney_with_r(group_a: np.ndarray, group_b: np.ndarray) -> Tuple[float, float, float]:
    """Executa Mann-Whitney U (group_a vs group_b) e retorna U, p-valor e correlação rank-biserial.

    r_rb > 0 indica valores maiores em group_a (ex.: Female > Male).
    """
    n_a, n_b = len(group_a), len(group_b)
    if n_a == 0 or n_b == 0:
        return np.nan, np.nan, np.nan
    if np.all(group_a == group_a[0]) and np.all(group_b == group_b[0]) and group_a[0] == group_b[0]:
        return float(n_a * n_b / 2.0), 1.0, 0.0
    u_stat, p_val = stats.mannwhitneyu(group_a, group_b, alternative="two-sided")
    # u_stat corresponde a group_a; r_rb = (2*U)/(n_a*n_b) - 1 é positivo quando group_a > group_b
    r_rb = (2.0 * u_stat) / (n_a * n_b) - 1.0
    return float(u_stat), float(p_val), float(r_rb)


def _chi2_presence_test(counts_positive: List[int], counts_total: List[int]) -> Tuple[float, float, float]:
    """Teste qui-quadrado de independência na presença (>=1 anime do gênero) entre grupos e V de Cramér."""
    table = []
    for pos, tot in zip(counts_positive, counts_total):
        if tot > 0:
            table.append([pos, tot - pos])
    if len(table) < 2:
        return np.nan, np.nan, np.nan
    arr = np.asarray(table, dtype=np.int64)
    if np.any(arr.sum(axis=0) == 0):
        return 0.0, 1.0, 0.0
    chi2, p_val, _, _ = stats.chi2_contingency(arr)
    n_total = arr.sum()
    min_dim = min(arr.shape) - 1
    cramers_v = np.sqrt(chi2 / (n_total * min_dim)) if n_total > 0 and min_dim > 0 else np.nan
    return float(chi2), float(p_val), float(cramers_v)


def _compute_user_summary(
    gender_idx: np.ndarray,
    gender_labels: List[str],
    completed_total: np.ndarray,
    rated_total: np.ndarray,
    rated_score_sum: np.ndarray,
) -> pd.DataFrame:
    """Gera tabela resumo dos usuários elegíveis agrupados por gênero autodeclarado."""
    total_users = len(gender_idx)
    rows = []
    for g_i, g_label in enumerate(gender_labels):
        mask = gender_idx == g_i
        n_u = int(mask.sum())
        if n_u == 0:
            continue
        comp = completed_total[mask]
        rat = rated_total[mask]
        rsum = rated_score_sum[mask]
        rat_valid = rat > 0
        user_means = rsum[rat_valid] / rat[rat_valid] if np.any(rat_valid) else np.array([])

        q25, q75 = np.percentile(comp, [25, 75])
        rows.append(
            {
                "gender": g_label,
                "n_usuarios": n_u,
                "pct_usuarios": n_u / total_users if total_users > 0 else 0.0,
                "total_animes_concluidos": int(comp.sum()),
                "media_concluidos_por_usuario": float(np.mean(comp)),
                "dp_concluidos_por_usuario": float(np.std(comp, ddof=1)) if n_u > 1 else 0.0,
                "mediana_concluidos_por_usuario": float(np.median(comp)),
                "iqr_concluidos_por_usuario": float(q75 - q25),
                "total_animes_avaliados": int(rat.sum()),
                "usuarios_com_avaliacoes": int(rat_valid.sum()),
                "media_nota_global_usuario": float(np.mean(user_means)) if len(user_means) > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _analyze_consumption(
    gender_idx: np.ndarray,
    gender_labels: List[str],
    genre_names: List[str],
    completed_total: np.ndarray,
    completed_genre_counts: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calcula proporções de consumo por usuário e testes estatísticos para cada gênero narrativo."""
    # Proporção de animes concluídos do usuário que pertencem a cada gênero narrativo
    user_prop = completed_genre_counts / completed_total[:, None]
    # Participação relativa dentro do total de tags de gêneros do usuário
    user_tag_totals = completed_genre_counts.sum(axis=1)
    safe_tag_totals = np.where(user_tag_totals > 0, user_tag_totals, 1)
    user_share = completed_genre_counts / safe_tag_totals[:, None]

    gender_masks = {g_i: (gender_idx == g_i) for g_i in range(len(gender_labels))}
    female_idx = gender_labels.index("Female") if "Female" in gender_labels else None
    male_idx = gender_labels.index("Male") if "Male" in gender_labels else None

    long_rows = []
    test_rows = []

    for j, genre in enumerate(genre_names):
        col_prop = user_prop[:, j]
        col_share = user_share[:, j]
        col_cnt = completed_genre_counts[:, j]

        groups_prop = []
        pos_counts = []
        tot_counts = []

        for g_i, g_label in enumerate(gender_labels):
            mask = gender_masks[g_i]
            n_u = int(mask.sum())
            if n_u == 0:
                continue
            vals = col_prop[mask]
            shares = col_share[mask]
            cnts = col_cnt[mask]
            n_pos = int((cnts > 0).sum())

            groups_prop.append(vals)
            pos_counts.append(n_pos)
            tot_counts.append(n_u)

            long_rows.append(
                {
                    "narrative_genre": genre,
                    "gender": g_label,
                    "n_usuarios": n_u,
                    "registros_concluidos": int(cnts.sum()),
                    "usuarios_com_ao_menos_1": n_pos,
                    "pct_usuarios_que_consumiram": n_pos / n_u,
                    "media_proporcao_usuario": float(np.mean(vals)),
                    "dp_proporcao_usuario": float(np.std(vals, ddof=1)) if n_u > 1 else 0.0,
                    "mediana_proporcao_usuario": float(np.median(vals)),
                    "media_participacao_tags": float(np.mean(shares)),
                }
            )

        h_stat, p_kw, eps2 = _kruskal_with_epsilon2(groups_prop)
        chi2_stat, p_chi2, cramers_v = _chi2_presence_test(pos_counts, tot_counts)

        row_test = {
            "narrative_genre": genre,
            "kruskal_H": h_stat,
            "kruskal_p": p_kw,
            "epsilon_quadrado": eps2,
            "chi2_presenca": chi2_stat,
            "chi2_p": p_chi2,
            "cramers_v": cramers_v,
        }

        if female_idx is not None and male_idx is not None:
            f_vals = col_prop[gender_masks[female_idx]]
            m_vals = col_prop[gender_masks[male_idx]]
            mean_f = float(np.mean(f_vals)) if len(f_vals) > 0 else np.nan
            mean_m = float(np.mean(m_vals)) if len(m_vals) > 0 else np.nan
            u_stat, p_mw, r_rb = _mannwhitney_with_r(f_vals, m_vals)
            row_test.update(
                {
                    "media_Female": mean_f,
                    "media_Male": mean_m,
                    "diff_pp_Female_minus_Male": (mean_f - mean_m) * 100.0,
                    "razao_Female_sobre_Male": (mean_f / mean_m) if mean_m and mean_m > 0 else np.nan,
                    "mannwhitney_U": u_stat,
                    "mannwhitney_p": p_mw,
                    "rank_biserial_r": r_rb,
                }
            )

        test_rows.append(row_test)

    df_long = pd.DataFrame(long_rows)
    df_tests = pd.DataFrame(test_rows)

    if not df_tests.empty:
        df_tests["kruskal_p_fdr"] = _benjamini_hochberg(df_tests["kruskal_p"].to_numpy())
        df_tests["chi2_p_fdr"] = _benjamini_hochberg(df_tests["chi2_p"].to_numpy())
        if "mannwhitney_p" in df_tests.columns:
            df_tests["mannwhitney_p_fdr"] = _benjamini_hochberg(df_tests["mannwhitney_p"].to_numpy())
            df_tests = df_tests.sort_values(by="diff_pp_Female_minus_Male", key=np.abs, ascending=False)

    return df_long, df_tests


def _analyze_ratings(
    gender_idx: np.ndarray,
    gender_labels: List[str],
    genre_names: List[str],
    rated_genre_sum: np.ndarray,
    rated_genre_count: np.ndarray,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Analisa separadamente as notas atribuídas (my_score 1..10) por gênero narrativo e gênero do usuário."""
    gender_masks = {g_i: (gender_idx == g_i) for g_i in range(len(gender_labels))}
    female_idx = gender_labels.index("Female") if "Female" in gender_labels else None
    male_idx = gender_labels.index("Male") if "Male" in gender_labels else None

    long_rows = []
    test_rows = []

    for j, genre in enumerate(genre_names):
        cnt_col = rated_genre_count[:, j]
        sum_col = rated_genre_sum[:, j]
        has_rating = cnt_col > 0

        groups_scores = []
        for g_i, g_label in enumerate(gender_labels):
            mask = gender_masks[g_i] & has_rating
            n_raters = int(mask.sum())
            if n_raters == 0:
                long_rows.append(
                    {
                        "narrative_genre": genre,
                        "gender": g_label,
                        "n_usuarios_avaliadores": 0,
                        "total_avaliacoes": 0,
                        "media_nota_por_usuario": np.nan,
                        "dp_nota_por_usuario": np.nan,
                        "mediana_nota_por_usuario": np.nan,
                        "media_nota_ponderada_registros": np.nan,
                    }
                )
                continue

            user_means = sum_col[mask] / cnt_col[mask]
            groups_scores.append(user_means)
            tot_cnt = int(cnt_col[mask].sum())
            tot_sum = float(sum_col[mask].sum())

            long_rows.append(
                {
                    "narrative_genre": genre,
                    "gender": g_label,
                    "n_usuarios_avaliadores": n_raters,
                    "total_avaliacoes": tot_cnt,
                    "media_nota_por_usuario": float(np.mean(user_means)),
                    "dp_nota_por_usuario": float(np.std(user_means, ddof=1)) if n_raters > 1 else 0.0,
                    "mediana_nota_por_usuario": float(np.median(user_means)),
                    "media_nota_ponderada_registros": tot_sum / tot_cnt if tot_cnt > 0 else np.nan,
                }
            )

        h_stat, p_kw, eps2 = _kruskal_with_epsilon2(groups_scores)
        row_test = {
            "narrative_genre": genre,
            "kruskal_H": h_stat,
            "kruskal_p": p_kw,
            "epsilon_quadrado": eps2,
        }

        if female_idx is not None and male_idx is not None:
            f_mask = gender_masks[female_idx] & has_rating
            m_mask = gender_masks[male_idx] & has_rating
            f_scores = sum_col[f_mask] / cnt_col[f_mask] if np.any(f_mask) else np.array([])
            m_scores = sum_col[m_mask] / cnt_col[m_mask] if np.any(m_mask) else np.array([])
            mean_f = float(np.mean(f_scores)) if len(f_scores) > 0 else np.nan
            mean_m = float(np.mean(m_scores)) if len(m_scores) > 0 else np.nan
            u_stat, p_mw, r_rb = _mannwhitney_with_r(f_scores, m_scores)
            row_test.update(
                {
                    "n_avaliadores_Female": int(len(f_scores)),
                    "n_avaliadores_Male": int(len(m_scores)),
                    "media_nota_Female": mean_f,
                    "media_nota_Male": mean_m,
                    "diff_nota_Female_minus_Male": mean_f - mean_m if np.isfinite(mean_f) and np.isfinite(mean_m) else np.nan,
                    "mannwhitney_U": u_stat,
                    "mannwhitney_p": p_mw,
                    "rank_biserial_r": r_rb,
                }
            )

        test_rows.append(row_test)

    df_long = pd.DataFrame(long_rows)
    df_tests = pd.DataFrame(test_rows)

    if not df_tests.empty:
        df_tests["kruskal_p_fdr"] = _benjamini_hochberg(df_tests["kruskal_p"].to_numpy())
        if "mannwhitney_p" in df_tests.columns:
            df_tests["mannwhitney_p_fdr"] = _benjamini_hochberg(df_tests["mannwhitney_p"].to_numpy())
            df_tests = df_tests.sort_values(
                by="diff_nota_Female_minus_Male",
                key=lambda s: s.abs(),
                ascending=False,
            )

    return df_long, df_tests


def _generate_figures(
    config: PipelineConfig,
    df_users_summary: pd.DataFrame,
    df_status: pd.DataFrame,
    df_comp: pd.DataFrame,
    df_comp_tests: pd.DataFrame,
    df_rate_tests: pd.DataFrame,
) -> None:
    """Gera gráficos comparativos para o relatório da pesquisa."""
    sns.set_theme(style="whitegrid", context="notebook")
    palette = {"Female": "#d95f02", "Male": "#1b9e77", "Non-Binary": "#7570b3"}

    # Figura 1: Distribuição de usuários e status de acompanhamento por gênero
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(
        data=df_users_summary,
        x="gender",
        y="n_usuarios",
        hue="gender",
        palette=palette,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Usuários Elegíveis por Gênero Autodeclarado")
    axes[0].set_xlabel("Gênero autodeclarado")
    axes[0].set_ylabel("Número de usuários")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="{:,.0f}", padding=3)

    if not df_status.empty:
        piv_status = df_status.pivot(index="gender", columns="status_label", values="proporcao_no_genero").fillna(0)
        piv_status.plot(kind="barh", stacked=True, ax=axes[1], colormap="Set2")
        axes[1].set_title("Distribuição de Status das Listas por Gênero")
        axes[1].set_xlabel("Proporção de registros")
        axes[1].set_ylabel("Gênero autodeclarado")
        axes[1].legend(title="Status", bbox_to_anchor=(1.02, 1), loc="upper left")

    plt.tight_layout()
    plt.savefig(config.figures_dir / "01_distribuicao_usuarios_e_status.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figura 2: Top N gêneros narrativos por proporção média de consumo por usuário
    if not df_comp.empty:
        top_genres = (
            df_comp.groupby("narrative_genre")["media_proporcao_usuario"]
            .mean()
            .sort_values(ascending=False)
            .head(config.top_n_genres_plot)
            .index.tolist()
        )
        df_top = df_comp[df_comp["narrative_genre"].isin(top_genres)].copy()
        df_top["pct_consumo"] = df_top["media_proporcao_usuario"] * 100.0
        df_top["narrative_genre"] = pd.Categorical(df_top["narrative_genre"], categories=top_genres, ordered=True)

        fig, ax = plt.subplots(figsize=(11, max(6, len(top_genres) * 0.38)))
        sns.barplot(
            data=df_top,
            y="narrative_genre",
            x="pct_consumo",
            hue="gender",
            palette=palette,
            ax=ax,
        )
        ax.set_title(f"Top {len(top_genres)} Gêneros Narrativos por Proporção Média de Consumo por Usuário")
        ax.set_xlabel("Proporção média nos animes concluídos (%)")
        ax.set_ylabel("Gênero narrativo")
        ax.legend(title="Gênero do usuário")
        plt.tight_layout()
        plt.savefig(config.figures_dir / "02_top_generos_consumo_por_genero.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figura 3: Maiores diferenças Female - Male no consumo (pontos percentuais)
    if "diff_pp_Female_minus_Male" in df_comp_tests.columns and not df_comp_tests.empty:
        df_div = df_comp_tests.dropna(subset=["diff_pp_Female_minus_Male"]).copy()
        top_pos = df_div.nlargest(10, "diff_pp_Female_minus_Male")
        top_neg = df_div.nsmallest(10, "diff_pp_Female_minus_Male")
        df_plot = pd.concat([top_pos, top_neg]).drop_duplicates(subset=["narrative_genre"])
        df_plot = df_plot.sort_values("diff_pp_Female_minus_Male")

        colors = ["#d95f02" if v > 0 else "#1b9e77" for v in df_plot["diff_pp_Female_minus_Male"]]
        fig, ax = plt.subplots(figsize=(10, max(5, len(df_plot) * 0.35)))
        ax.barh(df_plot["narrative_genre"], df_plot["diff_pp_Female_minus_Male"], color=colors)
        ax.axvline(0, color="black", linewidth=0.9)
        ax.set_title("Diferença na Proporção Média de Consumo (Female − Male)")
        ax.set_xlabel("Diferença em pontos percentuais (p.p.)  [← Maior em Male | Maior em Female →]")
        ax.set_ylabel("Gênero narrativo")
        plt.tight_layout()
        plt.savefig(config.figures_dir / "03_diferenca_consumo_feminino_masculino.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

    # Figura 4: Maiores diferenças Female - Male nas notas atribuídas
    if "diff_nota_Female_minus_Male" in df_rate_tests.columns and not df_rate_tests.empty:
        df_rdiv = df_rate_tests.dropna(subset=["diff_nota_Female_minus_Male"]).copy()
        if not df_rdiv.empty:
            top_pos = df_rdiv.nlargest(10, "diff_nota_Female_minus_Male")
            top_neg = df_rdiv.nsmallest(10, "diff_nota_Female_minus_Male")
            df_rplot = pd.concat([top_pos, top_neg]).drop_duplicates(subset=["narrative_genre"])
            df_rplot = df_rplot.sort_values("diff_nota_Female_minus_Male")

            colors = ["#d95f02" if v > 0 else "#1b9e77" for v in df_rplot["diff_nota_Female_minus_Male"]]
            fig, ax = plt.subplots(figsize=(10, max(5, len(df_rplot) * 0.35)))
            ax.barh(df_rplot["narrative_genre"], df_rplot["diff_nota_Female_minus_Male"], color=colors)
            ax.axvline(0, color="black", linewidth=0.9)
            ax.set_title("Diferença na Nota Média por Usuário (Female − Male)")
            ax.set_xlabel("Diferença na nota (escala 1–10)  [← Maior em Male | Maior em Female →]")
            ax.set_ylabel("Gênero narrativo")
            plt.tight_layout()
            plt.savefig(config.figures_dir / "04_diferenca_notas_feminino_masculino.png", dpi=200, bbox_inches="tight")
            plt.close(fig)

    # Figura 5: Heatmap comparando todos os gêneros autodeclarados nos Top N gêneros narrativos
    if not df_comp.empty:
        top_genres = (
            df_comp.groupby("narrative_genre")["media_proporcao_usuario"]
            .mean()
            .sort_values(ascending=False)
            .head(config.top_n_genres_plot)
            .index.tolist()
        )
        piv_heat = (
            df_comp[df_comp["narrative_genre"].isin(top_genres)]
            .pivot(index="narrative_genre", columns="gender", values="media_proporcao_usuario")
            .loc[top_genres]
            * 100.0
        )
        fig, ax = plt.subplots(figsize=(8, max(6, len(top_genres) * 0.35)))
        sns.heatmap(piv_heat, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "Proporção média (%)"})
        ax.set_title(f"Mapa de Calor: Proporção Média (%) nos Top {len(top_genres)} Gêneros Narrativos")
        ax.set_xlabel("Gênero autodeclarado")
        ax.set_ylabel("Gênero narrativo")
        plt.tight_layout()
        plt.savefig(config.figures_dir / "05_heatmap_preferencias_generos.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def _write_text_summary(
    output_dir: Path,
    df_users_summary: pd.DataFrame,
    df_comp_tests: pd.DataFrame,
    df_rate_tests: pd.DataFrame,
) -> None:
    """Escreve um resumo executivo dos resultados encontrados."""
    lines = ["=== RESUMO DOS RESULTADOS DA ANÁLISE COMPARATIVA ===\n"]
    lines.append("1) Amostra final por gênero autodeclarado:")
    for _, r in df_users_summary.iterrows():
        lines.append(
            f"   - {r['gender']}: {int(r['n_usuarios']):,} usuários ({r['pct_usuarios']*100:.1f}%), "
            f"{int(r['total_animes_concluidos']):,} animes concluídos "
            f"(mediana={r['mediana_concluidos_por_usuario']:.1f}, média={r['media_concluidos_por_usuario']:.1f}), "
            f"nota média global={r['media_nota_global_usuario']:.2f}"
        )

    if "kruskal_p_fdr" in df_comp_tests.columns:
        sig_kw = int((df_comp_tests["kruskal_p_fdr"] < 0.05).sum())
        lines.append(
            f"\n2) Gêneros narrativos com diferença significativa no consumo (Kruskal-Wallis FDR < 0,05): "
            f"{sig_kw} de {len(df_comp_tests)}."
        )

    if "diff_pp_Female_minus_Male" in df_comp_tests.columns:
        valid_div = df_comp_tests.dropna(subset=["diff_pp_Female_minus_Male"])
        lines.append("\n3) Maiores diferenças de consumo (Female > Male, em pontos percentuais):")
        for _, r in valid_div.nlargest(5, "diff_pp_Female_minus_Male").iterrows():
            lines.append(
                f"   + {r['narrative_genre']}: +{r['diff_pp_Female_minus_Male']:.2f} p.p. "
                f"(Female={r['media_Female']*100:.2f}%, Male={r['media_Male']*100:.2f}%, "
                f"r_rb={r['rank_biserial_r']:.3f}, p_FDR={r['mannwhitney_p_fdr']:.2e})"
            )

        lines.append("\n4) Maiores diferenças de consumo (Male > Female, em pontos percentuais):")
        for _, r in valid_div.nsmallest(5, "diff_pp_Female_minus_Male").iterrows():
            lines.append(
                f"   - {r['narrative_genre']}: {r['diff_pp_Female_minus_Male']:.2f} p.p. "
                f"(Female={r['media_Female']*100:.2f}%, Male={r['media_Male']*100:.2f}%, "
                f"r_rb={r['rank_biserial_r']:.3f}, p_FDR={r['mannwhitney_p_fdr']:.2e})"
            )

    if "diff_nota_Female_minus_Male" in df_rate_tests.columns:
        valid_rdiv = df_rate_tests.dropna(subset=["diff_nota_Female_minus_Male"])
        lines.append("\n5) Maiores diferenças nas notas médias por usuário (Female vs Male):")
        for _, r in valid_rdiv.iloc[:5].iterrows():
            lines.append(
                f"   * {r['narrative_genre']}: diff={r['diff_nota_Female_minus_Male']:+.3f} "
                f"(Female={r['media_nota_Female']:.2f}, Male={r['media_nota_Male']:.2f}, "
                f"p_FDR={r['mannwhitney_p_fdr']:.2e})"
            )

    with (output_dir / "resumo_resultados.txt").open("w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_analysis(config: PipelineConfig) -> Dict[str, Path]:
    """Carrega os agregados processados e executa estatísticas comparativas e gráficos."""
    npz_path = config.output_dir / "processed_aggregates.npz"
    meta_path = config.output_dir / "processed_metadata.json"

    if not npz_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            "Arquivos processados não encontrados. Execute o pipeline completo antes de rodar apenas a análise."
        )

    data = np.load(npz_path)
    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    gender_labels: List[str] = meta["gender_labels"]
    genre_names: List[str] = meta["genre_names"]

    gender_idx = data["gender_idx"]
    completed_total = data["completed_total_animes"]
    completed_genre_counts = data["completed_genre_counts"]
    rated_total = data["rated_total_animes"]
    rated_score_sum = data["rated_total_score_sum"]
    rated_genre_sum = data["rated_genre_sum"]
    rated_genre_count = data["rated_genre_count"]
    rated_comp_sum = data["rated_completed_genre_sum"]
    rated_comp_count = data["rated_completed_genre_count"]

    df_users_summary = _compute_user_summary(
        gender_idx, gender_labels, completed_total, rated_total, rated_score_sum
    )
    df_users_summary.to_csv(config.tables_dir / "resumo_usuarios_por_genero.csv", index=False)

    df_comp, df_comp_tests = _analyze_consumption(
        gender_idx, gender_labels, genre_names, completed_total, completed_genre_counts
    )
    df_comp.to_csv(config.tables_dir / "comparativo_consumo_por_genero.csv", index=False)
    df_comp_tests.to_csv(config.tables_dir / "testes_estatisticos_consumo.csv", index=False)

    df_rate, df_rate_tests = _analyze_ratings(
        gender_idx, gender_labels, genre_names, rated_genre_sum, rated_genre_count
    )
    df_rate.to_csv(config.tables_dir / "comparativo_notas_por_genero.csv", index=False)
    df_rate_tests.to_csv(config.tables_dir / "testes_estatisticos_notas.csv", index=False)

    # Análise de sensibilidade: notas apenas em animes concluídos (my_status == 2)
    df_rate_comp, df_rate_comp_tests = _analyze_ratings(
        gender_idx, gender_labels, genre_names, rated_comp_sum, rated_comp_count
    )
    df_rate_comp.to_csv(config.tables_dir / "comparativo_notas_concluidos_por_genero.csv", index=False)
    df_rate_comp_tests.to_csv(config.tables_dir / "testes_estatisticos_notas_concluidos.csv", index=False)

    status_path = config.tables_dir / "status_por_genero.csv"
    df_status = pd.read_csv(status_path) if status_path.is_file() else pd.DataFrame()

    _generate_figures(
        config=config,
        df_users_summary=df_users_summary,
        df_status=df_status,
        df_comp=df_comp,
        df_comp_tests=df_comp_tests,
        df_rate_tests=df_rate_tests,
    )

    _write_text_summary(config.output_dir, df_users_summary, df_comp_tests, df_rate_tests)

    return {
        "tables_dir": config.tables_dir,
        "figures_dir": config.figures_dir,
        "summary_txt": config.output_dir / "resumo_resultados.txt",
    }
