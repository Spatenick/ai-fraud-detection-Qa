from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AFQ_", env_file=".env", extra="ignore")

    schema_path: str = "configs/schema.yaml"
    thresholds_path: str = "configs/thresholds.yaml"
    artifacts_dir: str = "artifacts"
    reference_data_path: str = "data/reference/reference.csv"

settings = Settings()
