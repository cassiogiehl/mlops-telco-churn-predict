from .data_pipeline import DataPipeline
from .trainer import train_model


if __name__ == "__main__":
    pipeline = DataPipeline()
    curated_csv = pipeline.raw_to_curated(pipeline.api_to_raw())
    train_model(curated_csv, n_estimators=100, max_depth=10)
