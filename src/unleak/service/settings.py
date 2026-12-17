"""Service configuration, read from environment variables (UNLEAK_*)."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(f"UNLEAK_{name}", default)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(default_factory=lambda: _env("DATABASE_URL", "sqlite:///./unleak.db"))
    redis_url: str = field(default_factory=lambda: _env("REDIS_URL", "redis://localhost:6379/0"))
    # "inline" runs stages in-process (development, tests, CLI server);
    # "streams" dispatches them to worker pools over Redis Streams.
    execution: str = field(default_factory=lambda: _env("EXECUTION", "inline"))
    scratch_root: str = field(default_factory=lambda: _env("SCRATCH_ROOT", "./scratch"))
    # Wraps each job's scratch-file key (64 hex characters). The API and every worker must
    # share it; required unless everything runs in one process (execution=inline).
    scratch_secret: str = field(default_factory=lambda: _env("SCRATCH_SECRET", ""))
    # Signing key for download links. Random per process unless set, which is
    # fine for one gateway; set it explicitly when several gateways share links.
    token_key: str = field(default_factory=lambda: _env("TOKEN_KEY", secrets.token_hex(32)))
    rate_salt: str = field(default_factory=lambda: _env("RATE_SALT", secrets.token_hex(16)))
    max_upload_mb: int = field(default_factory=lambda: int(_env("MAX_UPLOAD_MB", "100")))
    fast_budget_s: float = field(default_factory=lambda: float(_env("FAST_BUDGET_S", "1.5")))
    ready_ttl_s: int = field(default_factory=lambda: int(_env("READY_TTL_S", "900")))
    review_ttl_s: int = field(default_factory=lambda: int(_env("REVIEW_TTL_S", "1800")))
    requests_per_minute: int = field(default_factory=lambda: int(_env("RATE_PER_MINUTE", "30")))
    max_attempts: int = field(default_factory=lambda: int(_env("MAX_ATTEMPTS", "3")))
    # How workers isolate each stage: "process" (a child with resource limits) or "nsjail"
    # (also no network, a read-only system, only the job's own folder visible).
    sandbox: str = field(default_factory=lambda: _env("SANDBOX", "process"))
    # Memory limits below are on address space (RLIMIT_AS), which runs well above the memory
    # actually used: ONNX Runtime and PyTorch reserve space for every thread. Measured: images
    # need 4 GB of address space for about 0.8 GB in use; video with speech 6 GB for about 1.8 GB.
    sandbox_memory_mb: int = field(default_factory=lambda: int(_env("SANDBOX_MEMORY_MB", "4096")))
    sandbox_cpu_s: int = field(default_factory=lambda: int(_env("SANDBOX_CPU_S", "120")))
    # Each page or picture read with OCR beyond the first few adds this much to the detect and
    # apply stages' CPU limit (measured: about 4 s per scanned page for the apply stage, which
    # reads every page twice, on one x86 core; ARM is slower).
    sandbox_cpu_per_page_s: int = field(default_factory=lambda: int(_env("SANDBOX_CPU_PER_PAGE_S", "12")))
    # Jobs that look for names (GLiNER with PyTorch loaded): measured 5.7 GB of address space
    # for about 1.4 GB in use on a document, 6.8 GB for 2.5 GB on audio with speech.
    names_memory_mb: int = field(default_factory=lambda: int(_env("NAMES_MEMORY_MB", "8192")))
    # Trace master secret (hex, 32+ bytes) and retired ones, comma-separated. Without
    # one, the service makes a temporary key and marks stop decoding after a restart.
    trace_secret: str = field(default_factory=lambda: _env("TRACE_SECRET", ""))
    trace_previous: str = field(default_factory=lambda: _env("TRACE_PREVIOUS_SECRETS", ""))
    # Shield runs as its own stage, with more time, memory and threads than the others
    # (PyTorch maps a lot of address space; one step at 384 px takes about 3 to 6 s on
    # two cores). Defaults keep a run to a few minutes on a 2-core host.
    shield_steps: int = field(default_factory=lambda: int(_env("SHIELD_STEPS", "20")))
    shield_work_size: int = field(default_factory=lambda: int(_env("SHIELD_WORK_SIZE", "384")))
    shield_threads: int = field(default_factory=lambda: int(_env("SHIELD_THREADS", "2")))
    shield_memory_mb: int = field(default_factory=lambda: int(_env("SHIELD_MEMORY_MB", "6144")))
    shield_cpu_s: int = field(default_factory=lambda: int(_env("SHIELD_CPU_S", "1200")))
    # Video and audio jobs. Video reads every frame: about 3 s per second of 1080p30 on
    # 4 vCPUs, all stages together; the defaults fit the 10-minute cap
    # (UNLEAK_VIDEO_MAX_SECONDS). The speech model needs about 1.5 GB of memory.
    video_memory_mb: int = field(default_factory=lambda: int(_env("VIDEO_MEMORY_MB", "8192")))
    video_cpu_s: int = field(default_factory=lambda: int(_env("VIDEO_CPU_S", "3600")))
    video_threads: int = field(default_factory=lambda: int(_env("VIDEO_THREADS", "2")))
    # Integrations (docs/integrations.md): each is off until its settings are given.
    # The address people reach this server at, e.g. https://unleak.example.org. Add-ins and
    # links handed to other services use it; without it, it is read from each request's Host.
    public_url: str = field(default_factory=lambda: _env("PUBLIC_URL", ""))
    whatsapp_token: str = field(default_factory=lambda: _env("WHATSAPP_TOKEN", ""))
    whatsapp_phone_id: str = field(default_factory=lambda: _env("WHATSAPP_PHONE_ID", ""))
    whatsapp_verify_token: str = field(default_factory=lambda: _env("WHATSAPP_VERIFY_TOKEN", ""))
    whatsapp_app_secret: str = field(default_factory=lambda: _env("WHATSAPP_APP_SECRET", ""))
    whatsapp_graph_version: str = field(default_factory=lambda: _env("WHATSAPP_GRAPH_VERSION", "v23.0"))
    # Slack: a bot token (xoxb-...) and the app's signing secret; watch: check files shared in
    # channels the app is in, and tell the person privately.
    slack_bot_token: str = field(default_factory=lambda: _env("SLACK_BOT_TOKEN", ""))
    slack_signing_secret: str = field(default_factory=lambda: _env("SLACK_SIGNING_SECRET", ""))
    slack_watch: bool = field(default_factory=lambda: _env("SLACK_WATCH", "").lower() in ("1", "true", "yes"))
    slack_api: str = field(default_factory=lambda: _env("SLACK_API", "https://slack.com/api"))
    # Microsoft Teams: the bot's Microsoft app ID and secret (Azure Bot), and its tenant for a
    # single-tenant bot. The two addresses change only for tests or sovereign clouds.
    teams_app_id: str = field(default_factory=lambda: _env("TEAMS_APP_ID", ""))
    teams_app_password: str = field(default_factory=lambda: _env("TEAMS_APP_PASSWORD", ""))
    teams_tenant: str = field(default_factory=lambda: _env("TEAMS_TENANT", ""))
    teams_openid: str = field(default_factory=lambda: _env(
        "TEAMS_OPENID", "https://login.botframework.com/v1/.well-known/openidconfiguration"))
    teams_login: str = field(default_factory=lambda: _env("TEAMS_LOGIN", "https://login.microsoftonline.com"))
    # DigiLocker, as a registered Requester partner (see docs/integrations.md).
    digilocker_client_id: str = field(default_factory=lambda: _env("DIGILOCKER_CLIENT_ID", ""))
    digilocker_client_secret: str = field(default_factory=lambda: _env("DIGILOCKER_CLIENT_SECRET", ""))
    digilocker_redirect_uri: str = field(default_factory=lambda: _env("DIGILOCKER_REDIRECT_URI", ""))
    digilocker_base: str = field(default_factory=lambda: _env(
        "DIGILOCKER_BASE", "https://digilocker.meripehchaan.gov.in/public"))
    digilocker_scope: str = field(default_factory=lambda: _env("DIGILOCKER_SCOPE", ""))
