"""Configurações e constantes da análise de preferências no MyAnimeList."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


MAL_STATUS_MAP: Dict[int, str] = {
    1: "Watching",
    2: "Completed",
    3: "On-Hold",
    4: "Dropped",
    6: "Plan to Watch",
}

DEFAULT_VALID_GENDERS: List[str] = ["Male", "Female", "Non-Binary"]


@dataclass
class PipelineConfig:
    """Parâmetros de execução do pipeline de coleta, tratamento e análise."""

    data_dir: Path
    output_dir: Path = Path("outputs")
    chunksize: int = 500_000
    min_completed_animes: int = 1
    valid_genders: List[str] = field(default_factory=lambda: list(DEFAULT_VALID_GENDERS))
    top_n_genres_plot: int = 20
    run_inspection: bool = True

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def tables_dir(self) -> Path:
        return self.output_dir / "tables"

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)


def resolve_input_files(data_dir: Path) -> Dict[str, Path]:
    """Localiza os três CSVs aceitando variações comuns de nome (hífen/sublinhado)."""
    candidates = {
        "users": ["users_filtered.csv", "users-filtered.csv", "users_cleaned.csv"],
        "anime": ["anime_filtered.csv", "anime-filtered.csv", "anime_cleaned.csv"],
        "animelists": [
            "animelists_filtered.csv",
            "animelist_filtered.csv",
            "animelists-filtered.csv",
            "animelists_cleaned.csv",
        ],
    }

    resolved: Dict[str, Path] = {}
    for key, names in candidates.items():
        found = None
        for name in names:
            path = data_dir / name
            if path.is_file():
                found = path
                break
        if found is None:
            expected = ", ".join(names)
            raise FileNotFoundError(
                f"Arquivo de '{key}' não encontrado em '{data_dir}'. "
                f"Nomes aceitos: {expected}"
            )
        resolved[key] = found
    return resolved
