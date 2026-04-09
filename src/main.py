from .data_pipeline import DataPipeline
from .trainer import train_model


if __name__ == "__main__":
    pipeline = DataPipeline()
    curated_csv = pipeline.raw_to_curated(pipeline.api_to_raw())

    for n_est, m_depth in [(50, 5), (100, 10), (200, 20), (150, 8)]:
        train_model(curated_csv, n_estimators=n_est, max_depth=m_depth)
