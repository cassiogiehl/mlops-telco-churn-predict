from jobs.api_to_raw import api_to_raw
from jobs.config import load_config
from jobs.raw_to_curated import raw_to_curated


class DataPipeline:
    def __init__(self, config_path: str = "config.yaml") -> None:
        self.config = load_config(config_path)

    def api_to_raw(self) -> str:
        api_cfg = self.config["jobs"]["api_to_raw"]
        return str(api_to_raw(url=api_cfg["url"], raw_dir=api_cfg["raw_path"]))

    def raw_to_curated(self, raw_csv: str) -> str:
        curated_cfg = self.config["jobs"]["raw_to_curated"]
        return str(raw_to_curated(raw_csv=raw_csv, curated_dir=curated_cfg["curated_path"]))

