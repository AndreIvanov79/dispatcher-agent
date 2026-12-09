"""Process settings (environment variables with the DISPATCH_ prefix, or .env)."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DISPATCH_", env_file=".env", extra="ignore")

    tenant_config: Path = Path("config/tenant.yaml")
    checkpointer_url: str = "sqlite:///data/checkpoints.sqlite"
    # Technical database: processed emails, idempotency, assignment, approvals.
    system_db_url: str = "sqlite:///data/system.sqlite"
    # Load sheets and email attachments kept with each load.
    documents_dir: str = "data/documents"
    # Worker: how often to look for new mail.
    mail_poll_seconds: float = 30.0
    log_level: str = "INFO"

    def resolved_tenant_config(self) -> Path:
        if self.tenant_config.exists():
            return self.tenant_config
        example = Path("config/tenant.example.yaml")
        if example.exists():
            return example
        raise FileNotFoundError(f"tenant config not found: {self.tenant_config}")
