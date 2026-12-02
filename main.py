"""Script principal para coleta, tratamento e análise de preferências de animes por gênero."""

import argparse
import time
from pathlib import Path

from src.analysis import run_analysis
from src.config import DEFAULT_VALID_GENDERS, PipelineConfig, resolve_input_files
from src.inspection import run_inspection
from src.processing import run_processing


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pipeline de análise das diferenças nas preferências de consumo de animes "
            "entre gêneros autodeclarados no MyAnimeList."
        )
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data"),
        help="Pasta contendo users_filtered.csv, anime_filtered.csv e animelists_filtered.csv (padrão: ./data).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Pasta de saída para relatórios, tabelas e gráficos (padrão: ./outputs).",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=500_000,
        help="Tamanho do bloco de leitura para animelists_filtered.csv (padrão: 500000).",
    )
    parser.add_argument(
        "--min-completed",
        type=int,
        default=1,
        help="Mínimo de animes concluídos (my_status=2) para incluir um usuário na análise (padrão: 1).",
    )
    parser.add_argument(
        "--genders",
        nargs="*",
        default=DEFAULT_VALID_GENDERS,
        help="Gêneros autodeclarados considerados (padrão: Male Female Non-Binary). Passe vazio para aceitar todos.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=20,
        help="Quantidade de gêneros narrativos nos gráficos principais (padrão: 20).",
    )
    parser.add_argument(
        "--skip-inspection",
        action="store_true",
        help="Pula a etapa inicial de inspeção bruta dos CSVs.",
    )
    parser.add_argument(
        "--only-analysis",
        action="store_true",
        help="Executa apenas a etapa de estatísticas e gráficos usando agregados já salvos em --output-dir.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()

    config = PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        chunksize=args.chunksize,
        min_completed_animes=args.min_completed,
        valid_genders=args.genders,
        top_n_genres_plot=args.top_n,
        run_inspection=not args.skip_inspection,
    )
    config.ensure_dirs()

    if not args.only_analysis:
        files = resolve_input_files(config.data_dir)
        print("Arquivos localizados:")
        for k, v in files.items():
            print(f"  - {k}: {v}")

        if config.run_inspection:
            print("\n[1/3] Inspecionando arquivos de entrada...")
            run_inspection(files, config.output_dir, chunksize=config.chunksize)
            print("  -> Relatório salvo em relatorio_inspecao.json / .txt")

        print("\n[2/3] Selecionando, limpando e agregando registros por usuário (em blocos)...")
        summary = run_processing(files, config)
        print(
            f"  -> Usuários finais na amostra: {summary['usuarios_finais_analise']:,} | "
            f"Concluídos processados: {summary['animelists']['registros_concluidos_status_2']:,}"
        )

    print("\n[3/3] Executando testes estatísticos e gerando tabelas e gráficos...")
    artifacts = run_analysis(config)
    elapsed = time.perf_counter() - t0

    print("\nPipeline concluído com sucesso!")
    print(f"  - Tabelas: {artifacts['tables_dir']}")
    print(f"  - Gráficos: {artifacts['figures_dir']}")
    print(f"  - Resumo:  {artifacts['summary_txt']}")
    print(f"  - Tempo total: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
