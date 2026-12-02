"""Testes unitários e de integração com amostra sintética no esquema exato dos CSVs."""

import csv
import tempfile
import unittest
from pathlib import Path

try:
    import matplotlib  # noqa: F401
    import numpy  # noqa: F401
    import pandas  # noqa: F401
    import scipy  # noqa: F401
    import seaborn  # noqa: F401

    HAS_DATA_DEPS = True
except ImportError:
    HAS_DATA_DEPS = False


class TestSyntaxAndStructure(unittest.TestCase):
    def test_files_exist(self) -> None:
        root = Path(__file__).resolve().parent.parent
        for rel in [
            "main.py",
            "requirements.txt",
            "README.md",
            "src/__init__.py",
            "src/config.py",
            "src/inspection.py",
            "src/processing.py",
            "src/analysis.py",
        ]:
            self.assertTrue((root / rel).is_file(), f"Arquivo ausente: {rel}")


@unittest.skipUnless(HAS_DATA_DEPS, "Dependências de ciência de dados não instaladas neste ambiente.")
class TestEndToEndPipeline(unittest.TestCase):
    def test_full_pipeline_synthetic(self) -> None:
        from src.analysis import run_analysis
        from src.config import PipelineConfig, resolve_input_files
        from src.inspection import run_inspection
        from src.processing import run_processing

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            out_dir = tmp_path / "outputs"
            data_dir.mkdir()

            with (data_dir / "users-filtered.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["username", "user_id", "gender", "location", "birth_date"])
                w.writerow(["karthiga", 2255153, "Female", "Chennai, India", "1990-04-29"])
                w.writerow(["RedvelvetDaisuki", 1897606, "Female", "Manila", "1995-01-01"])
                w.writerow(["bskai", 1001, "Male", "Tokyo", "1992-05-10"])
                w.writerow(["xinil", 1002, "Male", "NYC", "1991-08-12"])
                w.writerow(["nb_user", 1003, "Non-Binary", "Berlin", "1996-03-03"])

            with (data_dir / "anime_filtered.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["anime_id", "title", "type", "genre"])
                w.writerow([11013, "Inu x Boku SS", "TV", "Comedy, Supernatural, Romance, Shounen"])
                w.writerow([21, "One Piece", "TV", "Action, Adventure, Comedy, Fantasy"])
                w.writerow([999, "Slice Show", "TV", "Slice of Life, Drama"])

            with (data_dir / "animelists_filtered.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["username", "anime_id", "my_watched_episodes", "my_start_date", "my_finish_date", "my_score", "my_status"])
                w.writerow(["karthiga", 11013, 12, "0000-00-00", "0000-00-00", 9, 2])
                w.writerow(["karthiga", 999, 12, "0000-00-00", "0000-00-00", 8, 2])
                w.writerow(["RedvelvetDaisuki", 11013, 12, "0000-00-00", "0000-00-00", 8, 2])
                w.writerow(["RedvelvetDaisuki", 21, 0, "0000-00-00", "0000-00-00", 0, 3])
                w.writerow(["bskai", 21, 500, "0000-00-00", "0000-00-00", 9, 2])
                w.writerow(["xinil", 21, 600, "0000-00-00", "0000-00-00", 10, 2])
                w.writerow(["nb_user", 999, 12, "0000-00-00", "0000-00-00", 7, 2])

            cfg = PipelineConfig(data_dir=data_dir, output_dir=out_dir, chunksize=3)
            cfg.ensure_dirs()
            files = resolve_input_files(data_dir)

            insp = run_inspection(files, out_dir, chunksize=3)
            self.assertEqual(insp["animelists"]["total_registros"], 7)

            proc = run_processing(files, cfg)
            self.assertEqual(proc["usuarios_finais_analise"], 5)

            artifacts = run_analysis(cfg)
            self.assertTrue((artifacts["tables_dir"] / "testes_estatisticos_consumo.csv").is_file())
            self.assertTrue((artifacts["tables_dir"] / "testes_estatisticos_notas.csv").is_file())
            self.assertTrue((artifacts["figures_dir"] / "02_top_generos_consumo_por_genero.png").is_file())


if __name__ == "__main__":
    unittest.main()
