from pathlib import Path
import json
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATASET = "ghfjkhukki/FreshRetailNet-50K"


def download_dataset() -> dict:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name in ("train.parquet", "eval.parquet"):
        paths[name] = hf_hub_download(
            repo_id=DATASET,
            repo_type="dataset",
            filename=f"data/{name}",
            local_dir=str(RAW_DIR),
        )

    report = {"source": f"https://huggingface.co/datasets/{DATASET}", "files": {}}
    for name, path in paths.items():
        parquet = pq.ParquetFile(path)
        report["files"][name] = {
            "path": str(path),
            "rows": parquet.metadata.num_rows,
            "columns": pq.read_schema(path).names,
            "size_bytes": Path(path).stat().st_size,
        }
    report["total_rows"] = sum(v["rows"] for v in report["files"].values())
    with open(PROJECT_ROOT / "data" / "dataset_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    print(json.dumps(download_dataset(), indent=2))
