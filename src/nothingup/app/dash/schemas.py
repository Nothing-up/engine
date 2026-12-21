"""The dashboard API's contract: pydantic models for the routes the frontend reads (17 November,
policy `dash_api`).

These are documentation, not validation at runtime: the ASGI app answers through the stdlib
handlers and returns their dicts unchanged, and FastAPI only puts these models in the OpenAPI
schema. The frontend's types are generated from that schema, and the contract test re-reads every
modelled route and validates the real payload against its model, so a model that drifts from the
handler fails the suite rather than the page.

A model with `extra="allow"` is one whose payload is wider than the page needs (a run row grows a
column now and then); a model without it is one where an extra key is a change worth seeing.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class OrgMembership(BaseModel):
    """One organisation membership linked to a signed-in account."""

    id: str
    slug: str
    name: str
    kind: Literal["datacentre", "startup", "university", "operator"]
    role: Literal["admin", "ops", "viewer"]
    provider_id: str | None = None


class LoginStatus(BaseModel):
    """GET /api/login: who is logged in, their email, role, org memberships, and passkey state."""

    logged_in: bool
    username: str | None
    email: str | None = None
    configured: bool
    has_passkey: bool = False
    role: str | None = None
    role_label: str | None = None
    monthly_credit_usd: float = 0.0
    orgs: list[OrgMembership] = []
    active_org_id: str | None = None
    needs_passkey_prompt: bool | None = None


class SponsorPoolBadge(BaseModel):
    """Australian Data Centre / Sovereign Compute Partner badge backing a Founder's training quota."""

    pool_id: str
    partner_name: str
    operator: str
    facility: str
    city: str
    state: str
    country: str
    cooling: str
    pue: float | None = None
    cohort_label: str
    badge_tagline: str
    website_url: str
    pool_aud: float
    per_founder_monthly_aud: float
    active: bool = True
    is_default_founder_pool: bool = False


class TrainingQuotaCategory(BaseModel):
    """Spend summary for one training category (`experiments`, `pretraining`, or `posttraining`)."""

    spent_usd: float
    spent_aud: float = 0.0
    hires: int
    hours: float


class TrainingQuotaSizeRow(BaseModel):
    """Monthly spend broken down by category for a single model size."""

    size_key: str
    label: str
    experiments_usd: float
    pretraining_usd: float
    posttraining_usd: float
    total_usd: float
    experiments_aud: float = 0.0
    pretraining_aud: float = 0.0
    posttraining_aud: float = 0.0
    total_aud: float = 0.0
    hires: int
    hours: float


class TrainingQuotaRun(BaseModel):
    """One GPU hire contributing to the selected month's quota."""

    name: str
    instance: int
    gpu: str
    provider: str = "vast"
    size_key: str
    category: str
    cost_usd: float
    cost_aud: float = 0.0
    hours: float
    status: str
    started: str


class TrainingQuotaReport(BaseModel):
    """GET /api/settings/training_quota: user's role, monthly credit (AUD + USD), DC sponsor badge, and spend breakdown."""

    username: str | None
    role: str
    role_label: str
    month: str
    month_label: str
    available_months: list[str]
    currency: str = "AUD"
    usd_to_aud: float = 1.55
    quota_usd: float
    spent_usd: float
    remaining_usd: float
    utilization_pct: float
    quota_aud: float = 0.0
    spent_aud: float = 0.0
    remaining_aud: float = 0.0
    utilization_aud_pct: float = 0.0
    sponsor: SponsorPoolBadge | None = None
    by_category: dict[str, TrainingQuotaCategory]
    by_size: list[TrainingQuotaSizeRow]
    runs: list[TrainingQuotaRun]


class LoginResult(BaseModel):
    """POST /api/login, /api/logout, email OTP verify, and passkey verify routes."""

    logged_in: bool
    username: str | None = None
    email: str | None = None
    configured: bool | None = None
    has_passkey: bool | None = None
    role: str | None = None
    role_label: str | None = None
    monthly_credit_usd: float | None = None
    orgs: list[OrgMembership] = []
    active_org_id: str | None = None
    needs_passkey_prompt: bool | None = None


class InvitePreview(BaseModel):
    """GET /api/login/invite: preview of a pending organisation invite."""

    valid: bool
    email: str | None = None
    org_name: str
    org_id: str
    role: Literal["admin", "ops", "viewer"]


class EmailCodeInviteSummary(BaseModel):
    """Invite context returned alongside POST /api/login/email/request."""

    org_name: str
    org_id: str
    role: Literal["admin", "ops", "viewer"]


class EmailCodeRequestResponse(BaseModel):
    """POST /api/login/email/request: confirmation that a 6-digit verification code was sent."""

    sent: bool
    expires_in: int = 600
    is_new: bool = False
    invite: EmailCodeInviteSummary | None = None


class ApiKeyInfo(BaseModel):
    """Metadata for one active scoped API key (secret is never returned again)."""

    id: str
    label: str
    prefix: str
    scope: Literal["full", "inference", "training"]
    created_at: str | None = None
    last_used_at: str | None = None


class ApiKeyList(BaseModel):
    """GET /api/settings/api-keys: active API keys for the signed-in user."""

    keys: list[ApiKeyInfo]


class ApiKeyCreateResponse(BaseModel):
    """POST /api/settings/api-keys: newly minted API key (full secret shown once) and metadata."""

    key: str
    info: ApiKeyInfo


class BillingProfile(BaseModel):
    """GET/POST /api/settings/billing-profile: deferred tax country and optional ABN/VAT number."""

    country: str
    tax_id: str = ""


class PartnerNode(BaseModel):
    """One attached GPU host or Slurm scavenger cluster reporting to the Nothing Up scheduler."""

    id: str
    name: str
    facility: str
    gpu_model: str
    gpus_total: int
    gpus_active: int
    status: Literal["online", "draining", "offline"]
    pue: float | None = None
    active_job: str | None = None
    scheduler: Literal["ssh", "slurm"] = "ssh"
    integration_mode: str | None = None
    partition: str | None = None
    gpus_idle: int | None = None
    heartbeat_fresh: bool | None = None


class PartnerOverview(BaseModel):
    """GET /api/partner/overview: live GPU utilisation, active workloads, credits, and nodes."""

    org: OrgMembership
    utilisation_pct: float
    gpus_total: int
    gpus_active: int
    gpu_hours_month: float
    training_jobs_active: int
    inference_jobs_active: int
    verified_tokens: int
    credits_earned: int
    credits_balance: int
    nodes: list[PartnerNode]
    updated_at: str | None = None


class OrgMemberInfo(BaseModel):
    """One active member or pending invite in a Data Centre partner organisation."""

    id: str
    email: str
    username: str | None = None
    role: Literal["admin", "ops", "viewer"]
    status: Literal["active", "invited"]
    created_at: str | None = None


class OrgMemberList(BaseModel):
    """GET /api/partner/orgs/{org_id}/members: active members and pending invites."""

    members: list[OrgMemberInfo]


class OrgInviteResponse(BaseModel):
    """POST /api/partner/orgs/{org_id}/invites: newly created invite member entry."""

    member: OrgMemberInfo


class PasskeyInfo(BaseModel):
    """One registered passkey for the logged-in user."""

    id: str
    label: str
    created_at: str | None
    last_used_at: str | None
    backup_eligible: bool
    backup_state: bool
    transports: list[str]


class PasskeyList(BaseModel):
    """GET /api/login/passkeys: the logged-in user's registered passkeys."""

    passkeys: list[PasskeyInfo]


class DecisionEntry(BaseModel):
    """One section of the decision book (metasystem.s5_decisions)."""

    ordinal: int
    slug: str
    title: str
    body: str
    # the policy it backs (18 November): a decision may name one of metasystem.s5_policies, and the page shows the pair
    policy_key: str | None = None


class DecisionBook(BaseModel):
    """The book's singleton row: its title, intro and when it was last imported."""

    title: str
    intro: str
    updated_at: str | None


class DecisionPage(BaseModel):
    """GET /api/decisions: the book, how many sections match, and one page of them."""

    book: DecisionBook
    count: int
    entries: list[DecisionEntry]


class StoreStatus(BaseModel):
    """GET /api/store: whether the one store answers, and why not when it does not."""

    up: bool
    why: str | None


class LadderRung(BaseModel):
    """One size on the goal ladder (GET /api/ladder): its preset and what it is for. The page also reads
    the rung's readings; they are extra keys, not modelled yet."""

    model_config = ConfigDict(extra="allow")

    preset: str
    name: str | None = None
    role: str | None = None


class LadderRun(BaseModel):
    """One run on the ladder: the fields the ship and size pages resolve a run by."""

    model_config = ConfigDict(extra="allow")

    run_id: str | None = None
    name: str | None = None
    ship_key: str | None = None
    preset: str | None = None


class LadderQueueLine(BaseModel):
    """One line of the standing queue, as the ladder shows it."""

    model_config = ConfigDict(extra="allow")

    name: str
    status: str | None = None


class LadderLab(BaseModel):
    """One outside lab on the ladder's field."""

    model_config = ConfigDict(extra="allow")

    key: str
    name: str | None = None
    flag: str | None = None


class LadderResponse(BaseModel):
    """GET /api/ladder: the rungs, the runs, the queue and the field, in one read."""

    model_config = ConfigDict(extra="allow")

    rungs: list[LadderRung]
    runs: list[LadderRun]
    queue: list[LadderQueueLine]
    external: list[dict]
    foreign: list[dict]
    labs: list[LadderLab]


class ChatCheckpoint(BaseModel):
    """One checkpoint a talking ship kept, and its reading."""

    step: int
    bpb: float | None = None
    stopped: int | None = None


class ChatFacts(BaseModel):
    """What a ship's own facts say: its context, tuning, template, thinking mode and tool format."""

    model_config = ConfigDict(extra="allow")

    context: int | None = None
    tuning: str | None = None
    chat_template: bool | None = None


class ChatModel(BaseModel):
    """One row of GET /api/chat/models: one of our ships (kind "Ned Kelly", "chat and tools" or a test
    run) or an outside model with cached weights (kind "foreign"). The console also reads `available`,
    `talks`, `testable` and `facts`; the row's kind is a string, not a two-value enum."""

    model_config = ConfigDict(extra="allow")

    kind: str | None = None
    model: str | None = None
    name: str | None = None
    ship_key: str | None = None
    label: str | None = None
    params: int | None = None
    lab: str | None = None
    lab_name: str | None = None
    flag: str | None = None
    flag_name: str | None = None
    harbour: str | None = None
    read: bool | None = None
    chained: bool | None = None
    pinned: str | bool | None = None
    available: bool | None = None
    talks: bool | None = None
    testable: bool | None = None
    checkpoints: list[ChatCheckpoint] | None = None
    facts: ChatFacts | None = None
    run: dict | None = None


class ChatModels(BaseModel):
    """GET /api/chat/models: the chat terminal's list."""

    models: list[ChatModel]


class RunRow(BaseModel):
    """One run's own ledger record (GET /api/run's `run`): the columns api_run reads."""

    model_config = ConfigDict(extra="allow")

    run_id: str


class EvalRow(BaseModel):
    """One held-out score (GET /api/evals): a set's book at a step, in nats and bits per byte."""

    model_config = ConfigDict(extra="allow")

    run_id: str
    step: int
    set: str
    book_id: str
    ce_nats: float | None = None
    bpb: float | None = None
    tokens: int | None = None
    bytes: int | None = None


class RunDetail(BaseModel):
    """GET /api/run: a run's headline numbers and the panels that can be built from its record. A fresh
    run has nulls in most of them (no samples, no probes yet); the keys are the model."""

    model_config = ConfigDict(extra="allow")

    run: RunRow
    spec: dict
    sets: list[str]
    n_params_total: int | None = None
    n_params_embedding: int | None = None
    n_params_non_embedding: int | None = None
    tokens_planned: int | None = None
    tokens_seen: int | None = None
    unique_tokens: int | None = None
    tokens_per_s: float | None = None
    eta_minutes: float | None = None
    hole_bpb_latest: float | None = None
    hole_bpb_previous: float | None = None
    hole_ce_mean_en: float | None = None
    samples: list[dict] | None = None
    top10: list[dict] | None = None
    recipe: list[dict] | None = None
    eval_sets: list[dict] | None = None
    probes: list[dict] | None = None
    curiosity: dict | None = None
    stages: list[dict] | None = None
    probes_all: list[dict] = []
    traits: dict = {}


class SettingsPart(BaseModel):
    """One row of the storage table: a folder under data/, or the ships, or the Hugging Face cache."""

    key: str
    name: str
    about: str
    path: str
    bytes: int | None


class SettingsTopCheckpoint(BaseModel):
    model_config = ConfigDict(extra="allow")

    run_id: str
    bytes: int
    name: str | None = None
    ship: str | None = None
    status: str | None = None
    steps: int | None = None


class SettingsTopModel(BaseModel):
    model: str
    bytes: int


class SettingsCheckpoints(BaseModel):
    count: int
    top: list[SettingsTopCheckpoint]


class SettingsModels(BaseModel):
    count: int
    top: list[SettingsTopModel]


class SettingsDisk(BaseModel):
    """The volume data/ is on (absent only when the disk could not be read)."""

    total: int
    used: int
    free: int
    at: str


class SettingsStorage(BaseModel):
    """The Storage tab: the disk, what this project keeps on it, and what it was measured from."""

    model_config = ConfigDict(extra="allow")

    error: str | None = None
    disk: SettingsDisk | None = None
    ours: int
    parts: list[SettingsPart] = []
    checkpoints: SettingsCheckpoints
    models: SettingsModels
    measured: float


class SettingsHolds(BaseModel):
    ledger: bool
    library: bool
    queue: bool


class SettingsTable(BaseModel):
    name: str
    bytes: int
    rows: int


class SettingsStore(BaseModel):
    """The store's own row: whether Postgres answers, its size and its tables."""

    model_config = ConfigDict(extra="allow")

    error: str | None = None
    url: str | None = None
    ok: bool | None = None
    version: str | None = None
    bytes: int | None = None
    table_count: int | None = None
    mode: str | None = None
    locked: bool | None = None
    config_path: str | None = None
    holds: SettingsHolds | None = None
    tables: list[SettingsTable] | None = None


class SettingsServer(BaseModel):
    """This process and the machine it runs on (the git fields are read from the checkout)."""

    model_config = ConfigDict(extra="allow")

    error: str | None = None
    mode: str | None = None
    version: str | None = None
    branch: str | None = None
    commit: str | None = None
    commit_subject: str | None = None
    commit_at: str | None = None
    uncommitted: int | None = None
    python: str | None = None
    frameworks: dict[str, str | None] | None = None
    platform: str | None = None
    chip: str | None = None
    cores: int | None = None
    gpu_cores: int | None = None
    memory: int | None = None
    pid: int
    started: float
    uptime: float
    built: float | None = None
    executable: str | None = None


class SettingsPath(BaseModel):
    name: str
    path: str
    about: str
    exists: bool


class SettingsError(BaseModel):
    error: str


class SettingsSwitch(BaseModel):
    name: str
    value: str | None = None
    about: str


class SettingsKey(BaseModel):
    name: str
    set: bool
    about: str


class SettingsEnvironment(BaseModel):
    model_config = ConfigDict(extra="allow")

    error: str | None = None
    switches: list[SettingsSwitch] = []
    keys: list[SettingsKey] = []


class SettingsLane(BaseModel):
    lane: str
    seats: int
    out: str | None = None


class SettingsLanes(BaseModel):
    model_config = ConfigDict(extra="allow")

    error: str | None = None
    lanes: list[SettingsLane] = []


class VastWeek(BaseModel):
    spent: float
    budget: float


class VastTotals(BaseModel):
    reads: int
    hires: int
    hours: float
    spent: float


class VastChip(BaseModel):
    """One GPU class on the Vast market: its quote, what it cost, and the rate we would sail at."""

    gpu: str
    ceiling: float | None = None
    reads: int = 0
    last_read: str | None = None
    price: float | None = None
    reliability: float | None = None
    min: float | None = None
    median: float | None = None
    max: float | None = None
    hires: int = 0
    out: int = 0
    hours: float = 0.0
    spent: float = 0.0
    rate: float | None = None
    rate_preset: str | None = None
    rate_at: str | None = None
    guess: float | None = None


class SettingsVast(BaseModel):
    """The hired GPUs: the week's spend against the budget, and each class's quote and history."""

    model_config = ConfigDict(extra="allow")

    error: str | None = None
    at: str | None = None
    key: bool = False
    seats: int = 0
    week: VastWeek | None = None
    voyage_budget: float | None = None
    out: int = 0
    chips: list[VastChip] = []
    totals: VastTotals | None = None


class Charter(BaseModel):
    """One hire on the Vast box: its quote, its phases and what they took."""

    model_config = ConfigDict(extra="allow")

    name: str
    instance: int
    gpu: str
    dph: float
    quote_hours: float
    quote_cost: float
    started: str
    status: str
    total_s: float
    cost: float
    rate: float | None = None
    phases: dict[str, float | None] = {}
    open: str | None = None
    note: str | None = None
    detail: str | None = None


class SettingsCharters(BaseModel):
    """The hires' timings: each phase of a charter's setup, training and return, in seconds."""

    model_config = ConfigDict(extra="allow")

    error: str | None = None
    at: str | None = None
    charters: list[Charter] = []


class SettingsResponse(BaseModel):
    """GET /api/settings: the eight parts of the settings page, each with its own error shape when it fails."""

    storage: SettingsStorage
    store: SettingsStore
    server: SettingsServer
    paths: list[SettingsPath] | SettingsError
    environment: SettingsEnvironment
    lanes: SettingsLanes
    vast: SettingsVast
    charters: SettingsCharters


class RunSummary(BaseModel):
    """One row of GET /api/runs: a run's headline, its spec's preset and seed, and its first
    evaluation's hole-card bpb. The batched Postgres reader may add columns; the page reads these."""

    model_config = ConfigDict(extra="allow")

    run_id: str
    status: str
    name: str | None = None
    ship: str | None = None
    started: str | None = None
    finished: str | None = None
    tokens_seen: int | None = None
    wall_minutes: float | None = None
    commit: str | None = None
    hardware: str | None = None
    preset: str | None = None
    seed: int | None = None
    hole_bpb_mean: float | None = None


class FleetBenchmark(BaseModel):
    """Canonical benchmark entry from `fleet.benchmarks`."""

    key: str
    name: str
    publisher: str
    category: str
    primary_metric: str
    better: str
    version: str = ""
    description: str = ""
    is_industry_standard: bool = True
    scored_models: int = 0
    leader_model: str | None = None
    leader_org: str | None = None
    leader_kind: str | None = None
    leader_value: float | None = None


class FleetModelVariant(BaseModel):
    """One `(base, tuning)` variant of a tracked model from `fleet.model_variants`."""

    variant_key: str
    base: str = ""
    tuning: str = "base"
    params_m: float | None = None
    run_id: str | None = None
    hf_repo: str | None = None


class FleetModel(BaseModel):
    """One canonical tracked model from `fleet.models` (`kind='ship'` or `'outside'`)."""

    model_key: str
    kind: str
    name: str
    org: str
    params_m: float | None = None
    variants: list[FleetModelVariant] = []
    benchmarks_scored: int = 0
    industry_scored: int = 0


class FleetLeaderboardEntry(BaseModel):
    """One ranked primary-metric reading from `fleet.leaderboard`."""

    benchmark_key: str
    rank: int
    model_key: str
    variant_key: str
    kind: str
    model_name: str
    org: str
    params_m: float | None = None
    base: str = ""
    tuning: str = ""
    hf_repo: str | None = None
    step: int | None = None
    value: float
    se: float | None = None
    n: int | None = None
    clean: str = ""
    read_at: str | None = None


class FleetLeaderboardSummary(BaseModel):
    """Aggregate counts across `fleet.benchmarks`, `fleet.models`, and `fleet.leaderboard`."""

    total_benchmarks: int
    industry_benchmarks: int
    house_benchmarks: int
    total_models: int
    ship_models: int
    outside_models: int
    sub_300m_models: int
    total_scores: int
    updated_at: str | None = None


class FleetStandardCheck(BaseModel):
    """One check of the MCP tool-calling standard, with the release gate's bar."""

    key: str
    name: str
    about: str
    target: float
    benchmark_key: str
    metric: str


class FleetStandardReading(BaseModel):
    """One model variant's latest reading on one check of the standard."""

    check: str
    model_key: str
    variant_key: str
    value: float
    se: float | None = None
    n: int | None = None
    read_at: str | None = None


class FleetLeaderboardResponse(BaseModel):
    """GET /api/fleet/leaderboard: the board's tests, the outside models and Ned Kelly 100M, and ranked readings."""

    summary: FleetLeaderboardSummary
    benchmarks: list[FleetBenchmark]
    models: list[FleetModel]
    scores: list[FleetLeaderboardEntry]
    standard: list[FleetStandardCheck] = []
    standard_readings: list[FleetStandardReading] = []


# ---- Auth / Settings / Partner Route Models ----


class EmailCodeRequest(BaseModel):
    """POST /api/login/email/request body."""

    email: str = ""
    invite_token: str | None = None


class EmailCodeVerifyRequest(BaseModel):
    """POST /api/login/email/verify body."""

    email: str = ""
    code: str = ""
    username: str | None = None
    invite_token: str | None = None


class PasskeyOptionsRequest(BaseModel):
    """POST /api/login/passkey/options body."""

    username: str | None = None


class PasskeyVerifyRequest(BaseModel):
    """POST /api/login/passkey/verify body."""

    credential: dict[str, Any]


class PasskeyRegisterVerifyRequest(BaseModel):
    """POST /api/login/passkey/register/verify body."""

    credential: dict[str, Any]
    label: str = ""


class PasskeyRegisterVerifyResponse(BaseModel):
    """POST /api/login/passkey/register/verify response."""

    passkey: dict[str, Any]


class PasskeyDeleteRequest(BaseModel):
    """POST /api/login/passkey/delete body."""

    id: str


class PasskeyDeleteResponse(BaseModel):
    """POST /api/login/passkey/delete response."""

    deleted: bool


class PasskeySetupOptionsRequest(BaseModel):
    """POST /api/login/passkey/setup/options body."""

    username: str = "justin"


class PasskeySetupVerifyRequest(BaseModel):
    """POST /api/login/passkey/setup/verify body."""

    credential: dict[str, Any]
    username: str = "justin"
    label: str = ""


class PasskeySignupOptionsRequest(BaseModel):
    """POST /api/login/passkey/signup/options body."""

    username: str


class PasskeySignupVerifyRequest(BaseModel):
    """POST /api/login/passkey/signup/verify body."""

    credential: dict[str, Any]
    username: str
    label: str = ""


class PasskeyEnrollOptionsRequest(BaseModel):
    """POST /api/login/passkey/enroll/options body."""

    token: str


class PasskeyEnrollVerifyRequest(BaseModel):
    """POST /api/login/passkey/enroll/verify body."""

    token: str
    credential: dict[str, Any]
    label: str = ""


class PasskeyChallengeResponse(BaseModel):
    """WebAuthn registration/authentication options payload."""

    model_config = ConfigDict(extra="allow")


class ApiKeyCreateRequest(BaseModel):
    """POST /api/settings/api-keys body."""

    label: str = ""
    scope: str = "full"


class ApiKeyRevokeRequest(BaseModel):
    """POST /api/settings/api-keys/revoke body."""

    id: str


class ApiKeyRevokeResponse(BaseModel):
    """POST /api/settings/api-keys/revoke response."""

    ok: bool = True


class BillingProfileUpdateRequest(BaseModel):
    """POST /api/settings/billing-profile body."""

    country: str = ""
    tax_id: str = ""


class OrgInviteCreateRequest(BaseModel):
    """POST /api/partner/orgs/{org_id}/invites body."""

    email: str
    role: str = "ops"


class OrgMemberRoleRequest(BaseModel):
    """POST /api/partner/orgs/{org_id}/members/role body."""

    member_id: str
    role: str


class OrgMemberRemoveRequest(BaseModel):
    """POST /api/partner/orgs/{org_id}/members/remove body."""

    member_id: str


# ---- Slurm Route Models ----


class SlurmConfigPreviewRequest(BaseModel):
    """POST /api/factory/slurm/config-preview body."""

    operator: str = "Australian Compute Partner"
    cluster_id: str = "au-dc-slurm-01"
    facility: str = "Sovereign AI Hall"
    city: str = "Melbourne"
    state: str = "VIC"
    node_range: str = "gpu-[001-032]"
    production_partition: str = "production"
    idle_partition: str = "nothingup-idle"
    slurm_account: str = "nothingup"
    gpu_model: str = "H100 SXM"
    gpu_count: int = 8
    grace_time_s: int = 90
    container_runtime: str = "pyxis"
    nem_region: str = "VIC1"
    api_url: str = "https://nothingup.org"


class SlurmConfigPreviewResponse(BaseModel):
    """POST /api/factory/slurm/config-preview response."""

    model_config = ConfigDict(extra="allow")

    ok: bool = True


class SlurmClusterCreate(BaseModel):
    """POST /api/factory/slurm/clusters body."""

    cluster_id: str = ""
    operator: str = ""
    facility: str = ""
    gpu_model: str = ""
    gpu_count: int = 8
    mode: str = "mode_b_bridge"
    provider_id: str = "au-dc"
    org_id: str | None = None
    city: str = "Melbourne"
    state: str = "VIC"
    country: str = "AU"
    login_host: str | None = None
    ssh_port: int = 22
    ssh_user: str = "nothingup"
    ssh_key_path: str | None = None
    rest_url: str | None = None
    rest_api_version: str | None = None
    rest_token_env: str | None = None
    slurm_user: str = "nothingup"
    partition: str = "nothingup-idle"
    account: str = "nothingup"
    qos: str | None = None
    container_runtime: str = "pyxis"
    container_image: str | None = None
    vram_gb: int = 80
    grace_time_s: int = 90
    max_walltime_hours: float = 12.0
    dph_aud: float = 0.0
    dph_usd: float = 0.0
    cooling: str = "direct_liquid"
    pue: float | None = None
    object_store_uri: str | None = None
    nem_region: str | None = None
    status: str = "online"


class SlurmClusterResponse(BaseModel):
    """POST /api/factory/slurm/clusters and bridge heartbeat response."""

    ok: bool = True
    cluster: dict[str, Any]


class SlurmClusterListResponse(BaseModel):
    """GET /api/factory/slurm/clusters response."""

    ok: bool = True
    clusters: list[dict[str, Any]] = []


class SlurmProbeResponse(BaseModel):
    """POST /api/factory/slurm/clusters/{cluster_id}/probe response."""

    ok: bool = True
    probe: dict[str, Any]


class SlurmEnqueueRequest(BaseModel):
    """POST /api/factory/slurm/enqueue body."""

    spec: dict[str, Any]
    cluster_id: str | None = None
    owner: str | None = None
    requested_gpus: int | None = None
    gpu_model_filter: str | None = None


class SlurmLeaseResponse(BaseModel):
    """POST /api/factory/slurm/enqueue response."""

    ok: bool = True
    lease: dict[str, Any] | None = None


class SlurmLeaseListResponse(BaseModel):
    """GET /api/factory/slurm/leases response."""

    ok: bool = True
    leases: list[dict[str, Any]] = []


class SlurmBridgeHeartbeatRequest(BaseModel):
    """POST /api/factory/slurm/bridge/heartbeat body."""

    cluster_id: str
    gpus_idle: int = 0
    gpus_active: int = 0
    gpu_count: int | None = None
    bridge_version: str | None = None
    status: str | None = None


class SlurmBridgeLeaseRequest(BaseModel):
    """POST /api/factory/slurm/bridge/lease body."""

    cluster_id: str
    gpus_idle: int = 0
    gpus_active: int = 0
    gpu_count: int | None = None
    bridge_version: str | None = None
    work_root: str = "/scratch/nothingup"


class SlurmBridgeLeaseResponse(BaseModel):
    """POST /api/factory/slurm/bridge/lease response."""

    model_config = ConfigDict(extra="allow")

    ok: bool = True
    lease: dict[str, Any] | None = None


class SlurmBridgeReportRequest(BaseModel):
    """POST /api/factory/slurm/bridge/report body."""

    cluster_id: str
    lease_id: str
    status: str = ""
    slurm_job_id: str | None = None
    progress: dict[str, Any] | None = None
    elapsed_seconds: float | None = None
    gpu_hours: float | None = None
    consumed_energy_joules: float | None = None
    exit_code: int | str | None = None
    error: str | None = None
    requeue_on_preempt: bool = True


class SlurmBridgeReportResponse(BaseModel):
    """POST /api/factory/slurm/bridge/report response."""

    model_config = ConfigDict(extra="allow")

    ok: bool = True


# ---- Marketplace Route Models ----


class MarketplaceOfferRequest(BaseModel):
    """POST /api/marketplace/offer body."""

    name: str = ""
    contact: str = ""
    hardware: str = ""
    gpus: int | str | None = 1
    availability: str = ""
    location: str = ""
    notes: str = ""


class MarketplaceOfferResponse(BaseModel):
    """POST /api/marketplace/offer response."""

    ok: bool = True
    id: int | str
    offer: dict[str, Any]
    notified: bool = False
    notify_transport: str | None = None
    receipt_sent: bool = False


class MarketplaceOfferListResponse(BaseModel):
    """GET /api/marketplace/offers response."""

    ok: bool = True
    offers: list[dict[str, Any]] = []


class MarketplaceOfferStatusRequest(BaseModel):
    """POST /api/marketplace/offers/status body."""

    id: int | str
    status: str


class MarketplaceOfferStatusResponse(BaseModel):
    """POST /api/marketplace/offers/status response."""

    ok: bool = True
    offer: dict[str, Any]
