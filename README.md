# Análise de Preferências de Consumo de Animes entre Gêneros (MyAnimeList)

Pipeline em Python estruturado para executar todas as etapas metodológicas do trabalho **Diferenças nas Preferências de Consumo de Animes entre Gêneros: Uma Análise de Dados do MyAnimeList** (UFV - Técnicas para Análise de Mídias Sociais), utilizando os arquivos `users_filtered.csv`, `anime_filtered.csv` e `animelists_filtered.csv`.

## Por que em blocos (chunks) e matrizes esparsas?

O arquivo `animelists_filtered.csv` possui cerca de **35,8 milhões de registros**. Fazer um `pd.merge()` tradicional em memória consumiria dezenas de gigabytes de RAM. Este projeto lê `animelists_filtered.csv` em blocos (`--chunksize 500000`) e utiliza indexação inteira + multiplicação de matrizes esparsas (`scipy.sparse.csr_matrix`), mantendo o consumo de memória baixo e o processamento rápido.

## Instalação

```bash
pip install -r requirements.txt
```

Coloque os três CSVs na pasta `data/` (aceita variações de nome como `users-filtered.csv` ou `animelist_filtered.csv`).

## Execução

```bash
python main.py --data-dir ./data --output-dir ./outputs
```

Opções úteis:
- `--skip-inspection`: pula a varredura inicial de inspeção bruta caso já tenha sido feita.
- `--only-analysis`: recalcula estatísticas e gráficos a partir de `outputs/processed_aggregates.npz` sem reler os CSVs.
- `--min-completed 5`: exige pelo menos 5 animes concluídos por usuário na amostra final.
- `--chunksize 1000000`: ajusta o tamanho do bloco conforme a RAM disponível.

## Mapeamento com a Metodologia do Trabalho

1. **Inspeção dos arquivos** (`src/inspection.py`): gera `outputs/relatorio_inspecao.json` e `.txt` com tipos, contagens, valores ausentes, duplicatas e distribuição de `gender`, `my_status` e `my_score`.
2. **Seleção, tratamento e classificação** (`src/processing.py`):
   - Filtra usuários com gênero autodeclarado válido e animes com ao menos um gênero narrativo.
   - Registra todo o funil de inclusão/exclusão em `outputs/tables/funnel_limpeza.csv`.
   - Separa os status do MyAnimeList (`1=Watching`, `2=Completed`, `3=On-Hold`, `4=Dropped`, `6=Plan to Watch`) em `outputs/tables/status_por_genero.csv`.
   - Considera **animes concluídos (`my_status == 2`)** como métrica principal de consumo e analisa **avaliações (`my_score` de 1 a 10)** separadamente.
3. **Caracterização por usuário e análise comparativa** (`src/analysis.py`):
   - Calcula, por usuário, a proporção de animes concluídos de cada gênero narrativo (evitando viés pelo tamanho do grupo ou por usuários muito ativos).
   - Aplica testes **Kruskal-Wallis H** (com $\varepsilon^2$), **Qui-quadrado de presença** (com V de Cramér), **Mann-Whitney U** (Female vs Male, com correlação rank-biserial $r_{rb}$) e correção de múltiplos testes **Benjamini-Hochberg (FDR)**.
   - Gera tabelas em `outputs/tables/`, resumo em `outputs/resumo_resultados.txt` e 5 gráficos em `outputs/figures/`.
