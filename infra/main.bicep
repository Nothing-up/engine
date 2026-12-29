// Nothing Up — the internet-facing deployment (25 November 2026).
//
// docs/specs/internet-local-architecture-2026-11-25.md: the internet deployment is the committed, static site
// (`PUBLIC_EDITION=1 pnpm --dir frontend build`) plus `thorp dash` and one Postgres for the member identity and the
// internet VSM. The local deployment is the operator's own machine and is not described here.
//
// Bicep, not Terraform: Azure-only, no state file to host, and the subscription/tenant (Demiton's, or Nothing Up's own)
// is still an open decision — so it is a parameter, not baked in. `az bicep build` validates it in CI. The Postgres
// terms follow docs/postgres-operations.md; the app host is a Container App running `thorp dash`, scaled to zero.

targetScope = 'resourceGroup'

@description('Azure region for every resource.')
param location string = resourceGroup().location

@description('The existing Postgres Flexible Server (made by hand, 27 November: psql-nothingup-ause, Australia Southeast, the Demiton R&D (Credits) subscription), which this template references and does not create.')
param pgName string = 'psql-nothingup-ause'

@description('The Postgres administrator login (Alembic & backups only).')
param pgAdminUser string = 'thorp'

@secure()
@description('The Postgres administrator password, typed at the deploy prompt (never committed, never in a file): used only if pgAppPassword is empty.')
param pgAdminPassword string

@description('The least-privilege Postgres role for the internet API (created via backend/scripts/setup_postgres_roles.sh: DML only, no DDL).')
param pgAppUser string = 'thorp_app'

@secure()
@description('Required password for least-privilege pgAppUser (must be non-empty; never falls back to pgAdminUser).')
param pgAppPassword string

@description('Explicitly allow all Azure services (0.0.0.0) on Postgres firewall. Defaults to false; prefer private VNet/endpoint integration.')
param allowAzureServices bool = false

@description('TLS verification mode for Azure Postgres (verify-full verifies both certificate chain and hostname).')
param pgSslMode string = 'verify-full'

@description('The internet API host name.')
param appName string = 'thorp-dash'

@description('The API container\'s vCPU (a string: Bicep has no decimals). 2.0 with 4Gi: the API peaks at 3.2 GB in its first 30 s of warm-ups, then holds 1 to 1.5 GB (28 November: 1Gi and 2Gi were killed at start-up, exit 137).')
param apiCpu string = '2.0'

@description('The API container\'s memory: 2Gi per vCPU on the consumption plan.')
param apiMemory string = '4Gi'

@description('Minimum API replicas (0 = scale-to-zero idle; set to 1 during launch week to avoid cold starts).')
param apiMinReplicas int = 0

@description('Maximum API replicas for horizontal burst under press/HN launch traffic (scales back to apiMinReplicas when idle).')
param apiMaxReplicas int = 5

@description('The registry the API image is pulled from (28 November, Justin: Demiton\'s existing one "for now"), by its identity.')
param acrName string = 'acrdemitonstaging'

@description('The registry\'s resource group.')
param acrResourceGroup string = 'rg-demiton-staging-aue'

@description('The image the API runs, in that registry: `az acr build -r acrdemitonstaging -t thorp-dash:latest -f backend/Dockerfile .`')
param apiImage string = 'acrdemitonstaging.azurecr.io/thorp-dash:latest'

@description('THORP_MODE written into the app: internet here, never local.')
param thorpMode string = 'internet'

@allowed(['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'])
@description('Structured log level written to stdout (free via `az containerapp logs show`, no Log Analytics workspace). Flip to DEBUG with `az containerapp update` without rebuilding.')
param logLevel string = 'INFO'

@allowed(['json', 'text'])
@description('Structured log format written to stdout (`json` emits single-line NDJSON safe for container log streaming and `jq`).')
param logFormat string = 'json'

@description('Requests at or above this wall time (milliseconds) are logged at WARNING with `slow: true`.')
param slowRequestMs string = '2000'

@description('Canonical public site URL used in Data Centre Partner invite links.')
param siteUrl string = 'https://nothingup.org'

@description('Transactional email provider (acs, resend, postmark, or empty to auto-detect from configured secrets — prefers Azure Communication Services when configured).')
param mailProvider string = ''

@description('Sender header for auth verification codes, partner invites, release alerts, and partner inquiry notifications (must be on nothingup.org).')
param mailFrom string = 'Nothing Up <auth@nothingup.org>'

@description('Verified Azure Communication Services sender address on Nothing Up\'s own nothingup.org domain (never Demiton\'s domain).')
param acsEmailSender string = 'DoNotReply@nothingup.org'

@description('Optional dedicated @nothingup.org sender for public release-alert emails (defaults to acsEmailSender).')
param alertsEmailSender string = ''

@description('Destination email address for Compute Partner intake notifications.')
param partnerNotifyEmail string = 'justin@nothingup.org'

@secure()
@description('Azure Communication Services Email connection string for Nothing Up\'s dedicated ACS resource (stored in Key Vault; separate from Demiton so Demiton emails are untouched).')
param acsEmailConnectionString string = ''

@description('When true, provision Nothing Up\'s own isolated Azure Communication Services + Email Service + nothingup.org custom domain (does NOT touch Demiton\'s ACS resource).')
param provisionNothingUpEmail bool = false

@description('Resource name for Nothing Up\'s dedicated Azure Communication Service (used when provisionNothingUpEmail=true).')
param nothingUpAcsName string = 'acs-nothingup-ause'

@description('Resource name for Nothing Up\'s dedicated Azure Email Communication Service (used when provisionNothingUpEmail=true).')
param nothingUpEmailServiceName string = 'ecs-nothingup-ause'

@description('Custom email sending domain for Nothing Up (used when provisionNothingUpEmail=true).')
param nothingUpEmailDomain string = 'nothingup.org'

@secure()
@description('Resend API key for transactional auth emails (stored in Key Vault when provided).')
param resendApiKey string = ''

@description('Whether to deploy the separate S2 queue coordinator Container App (ingress disabled, 0.25 vCPU / 0.5 GiB, KEDA scale-to-zero on Postgres queue depth).')
param deployCoordinator bool = true

@description('Name of the S2 queue coordinator Container App.')
param coordinatorName string = 'thorp-coordinator'

@description('Coordinator vCPU allocation (holds 3-5 concurrent Vast.ai charter sail processes cleanly).')
param coordinatorCpu string = '1.0'

@description('Coordinator memory allocation (2Gi avoids OOM kills when 3+ charter sail subprocesses run concurrently).')
param coordinatorMemory string = '2Gi'

@description('Minimum coordinator replicas (0 = KEDA Postgres scale-to-zero when queue & at_sea are empty; 1 = always-on).')
param coordinatorMinReplicas int = 0

@description('Whether to deploy the S3* sweep (orphan and ghost audit, run-state heartbeats, queue lints, coordinator liveness) as a scheduled Container Apps Job that runs whether or not the coordinator does.')
param deploySweepJob bool = true

@description('Cron schedule (UTC) of the S3* sweep job.')
param sweepCron string = '*/5 * * * *'

@description('Where the coordinator and the S3* sweep email alerts that need a person (error or critical: an unreleased ship, a paused lane, a coordinator that is down). Needs a mail provider (resendApiKey, acsEmailConnectionString). Empty: no email.')
param alertEmailTo string = ''

@secure()
@description('A webhook URL (Slack incoming webhook, Better Stack, ...) that takes the same alerts as a JSON POST. Stored in Key Vault. Empty: no webhook.')
param alertWebhookUrl string = ''

@secure()
@description('An uptime monitor heartbeat URL the S3* sweep pings after each run; the monitor alerts when the pings stop. Stored in Key Vault. Empty: no heartbeat.')
param heartbeatUrl string = ''

@secure()
@description('Vast.ai API key for cloud GPU chartering (stored in Key Vault when provided; mounted ONLY on thorp-coordinator, never thorp-dash).')
param vastApiKey string = ''

@secure()
@description('Private SSH key (PEM or base64-encoded PEM) used by thorp-coordinator to board hired Vast.ai GPUs.')
param vastSshPrivateKey string = ''

@description('Public SSH key (ssh-ed25519 ...) attached to hired Vast.ai GPUs by thorp-coordinator.')
param vastSshPublicKey string = ''

@secure()
@description('Optional read-only Hugging Face token forwarded to hired Vast.ai boxes for hf:// megashard streaming.')
param hfBoxToken string = ''

// ---- Postgres: the internet Liberty Engine (docs/postgres-operations.md), already made -----------------------------------
// The server and its `thorp` database exist (28 November: Burstable B1ms, v18, 64 GB, password auth, admin `thorp`), so
// they are referenced, not declared: a declaration would reset the admin password to whatever this deploy is given.

resource pg 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' existing = {
  name: pgName
}

// Disabled by default (`allowAzureServices = false`). Prefer VNet / Private Endpoint integration so port 5432
// is never exposed to all Azure tenants via the 0.0.0.0-0.0.0.0 wildcard rule.
resource pgFirewallAzure 'Microsoft.DBforPostgreSQL/flexibleServers/firewallRules@2024-08-01' = if (allowAzureServices) {
  parent: pg
  name: 'allow-azure'
  properties: {
    startIpAddress: '0.0.0.0'
    endIpAddress: '0.0.0.0'
  }
}

// ---- the key vault: the member key hashes live in Postgres; the connection string is a secret --------------------

resource vault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: take('kv-nothingup-${uniqueString(resourceGroup().id)}', 24) // vault names are global
  location: location
  properties: {
    sku: {
      family: 'A'
      name: 'standard'
    }
    tenantId: tenant().tenantId
    enableRbacAuthorization: true
  }
}

var effectivePgUser = pgAppUser
var effectivePgPassword = pgAppPassword
var effectivePgSslQuery = pgSslMode == 'verify-full' ? 'sslmode=verify-full&sslrootcert=system' : 'sslmode=${pgSslMode}'

resource pgUri 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = {
  parent: vault
  name: 'thorp-pg'
  properties: {
    value: 'postgresql://${effectivePgUser}:${uriComponent(effectivePgPassword)}@${pg.properties.fullyQualifiedDomainName}:5432/thorp?${effectivePgSslQuery}'
  }
}

resource acsSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = if (!empty(acsEmailConnectionString)) {
  parent: vault
  name: 'acs-email-connection-string'
  properties: {
    value: acsEmailConnectionString
  }
}

resource resendSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = if (!empty(resendApiKey)) {
  parent: vault
  name: 'resend-api-key'
  properties: {
    value: resendApiKey
  }
}

resource alertWebhookSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = if (!empty(alertWebhookUrl)) {
  parent: vault
  name: 'alert-webhook-url'
  properties: {
    value: alertWebhookUrl
  }
}

resource heartbeatSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = if (!empty(heartbeatUrl)) {
  parent: vault
  name: 'heartbeat-url'
  properties: {
    value: heartbeatUrl
  }
}

resource vastApiKeySecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = if (!empty(vastApiKey)) {
  parent: vault
  name: 'vast-api-key'
  properties: {
    value: vastApiKey
  }
}

resource vastSshPrivSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = if (!empty(vastSshPrivateKey)) {
  parent: vault
  name: 'vast-ssh-private-key'
  properties: {
    value: vastSshPrivateKey
  }
}

resource hfBoxTokenSecret 'Microsoft.KeyVault/vaults/secrets@2023-07-01' = if (!empty(hfBoxToken)) {
  parent: vault
  name: 'hf-box-token'
  properties: {
    value: hfBoxToken
  }
}

// ---- the API: a Container App running `thorp dash`, scaled to zero (28 November) ---------------------------------
//
// Justin, 28 November: Container Apps over the App Service B1 — the consumption plan scales to zero, so an idle API
// costs nothing (the monthly free grant covers ~100 active hours at 0.5 vCPU / 1 GiB), at the price of a cold start of a
// few seconds on the first call after an idle spell. Netlify serves every public page and its readings from the static
// snapshot (backend/scripts/netlify_play.py); only the member routes (/api/v1/*) reach this app.
//
// No Log Analytics workspace (it bills per GB): `az containerapp logs show -n <appName> -g <group> --follow` streams
// the console without one.

// The identity exists before the app, so its Key Vault role is in place when the first revision reads the secret
// (a system-assigned identity would be created with the app, and that revision would fail to pull the secret).
resource apiIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${appName}-id'
  location: location
}

// The app's identity may read the one secret: Key Vault Secrets User.
resource kvRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(vault.id, apiIdentity.id, 'kv-secrets-user')
  scope: vault
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '4633458b-17de-408a-b874-0445c86b69e6')
    principalId: apiIdentity.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

// The identity may pull from the registry (in its own resource group, so a module there).
module acrPull 'acr-pull.bicep' = {
  name: 'acr-pull-${appName}'
  scope: resourceGroup(acrResourceGroup)
  params: {
    acrName: acrName
    principalId: apiIdentity.properties.principalId
  }
}

resource env 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${appName}-env'
  location: location
  properties: {
    workloadProfiles: [
      {
        name: 'Consumption'
        workloadProfileType: 'Consumption'
      }
    ]
  }
}

resource api 'Microsoft.App/containerApps@2024-03-01' = {
  name: appName
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${apiIdentity.id}': {}
    }
  }
  properties: {
    managedEnvironmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      ingress: {
        external: true
        targetPort: 8787
        transport: 'auto'
        allowInsecure: false
      }
      registries: [
        {
          server: '${acrName}.azurecr.io'
          identity: apiIdentity.id
        }
      ]
      secrets: concat([
        {
          name: 'thorp-pg'
          keyVaultUrl: '${vault.properties.vaultUri}secrets/thorp-pg'
          identity: apiIdentity.id
        }
      ], !empty(acsEmailConnectionString) ? [
        {
          name: 'acs-email-connection-string'
          keyVaultUrl: '${vault.properties.vaultUri}secrets/acs-email-connection-string'
          identity: apiIdentity.id
        }
      ] : [], !empty(resendApiKey) ? [
        {
          name: 'resend-api-key'
          keyVaultUrl: '${vault.properties.vaultUri}secrets/resend-api-key'
          identity: apiIdentity.id
        }
      ] : [])
    }
    template: {
      containers: [
        {
          name: 'api'
          image: apiImage
          resources: {
            cpu: json(apiCpu)
            memory: apiMemory
          }
          env: concat([
            {
              name: 'THORP_MODE'
              value: thorpMode
            }
            {
              name: 'THORP_PG'
              secretRef: 'thorp-pg'
            }
            {
              name: 'NOTHINGUP_DATA'
              value: '/app/data'
            }
            {
              name: 'NOTHINGUP_OBJECT_STORE'
              value: 'az://thorp-shards'
            }
            {
              name: 'AZURE_STORAGE_ACCOUNT_URL'
              value: 'https://stnothinguplibrary.blob.core.windows.net'
            }
            {
              name: 'THORP_LOG_LEVEL'
              value: logLevel
            }
            {
              name: 'THORP_LOG_FORMAT'
              value: logFormat
            }
            {
              name: 'THORP_SLOW_MS'
              value: slowRequestMs
            }
            {
              name: 'SITE_URL'
              value: siteUrl
            }
            {
              name: 'THORP_MAIL_PROVIDER'
              value: mailProvider
            }
            {
              name: 'THORP_MAIL_FROM'
              value: mailFrom
            }
            {
              name: 'PARTNER_NOTIFY_EMAIL'
              value: partnerNotifyEmail
            }
          ], !empty(acsEmailSender) ? [
            {
              name: 'ACS_EMAIL_SENDER'
              value: acsEmailSender
            }
          ] : [], !empty(alertsEmailSender) ? [
            {
              name: 'NOTHINGUP_ALERTS_EMAIL_SENDER'
              value: alertsEmailSender
            }
          ] : [], !empty(acsEmailConnectionString) ? [
            {
              name: 'ACS_EMAIL_CONNECTION_STRING'
              secretRef: 'acs-email-connection-string'
            }
          ] : [], !empty(resendApiKey) ? [
            {
              name: 'RESEND_API_KEY'
              secretRef: 'resend-api-key'
            }
          ] : [])
        }
      ]
      scale: {
        minReplicas: apiMinReplicas
        maxReplicas: apiMaxReplicas
        rules: [
          {
            name: 'http'
            http: {
              metadata: {
                concurrentRequests: '25'
              }
            }
          }
        ]
      }
    }
  }
  dependsOn: [
    kvRole
    pgUri
    acrPull
  ]
}

// ---- the S2 queue coordinator: separate ingress-disabled Container App (0.25 vCPU / 0.5 GiB) -----------------------
//
// Isolated from thorp-dash so API deploys never SIGTERM/recall in-flight Vast.ai GPU runs, Vast/SSH secrets never touch
// the public web tier, and KEDA scales replicas 0 -> 1 automatically whenever metasystem.s2_queue_lines or s2_at_sea
// has rows (returning to 0 when completely idle).

var coordinatorSecrets = concat([
  {
    name: 'thorp-pg'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/thorp-pg'
    identity: coordinatorIdentity.id
  }
], !empty(vastApiKey) ? [
  {
    name: 'vast-api-key'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/vast-api-key'
    identity: coordinatorIdentity.id
  }
] : [], !empty(vastSshPrivateKey) ? [
  {
    name: 'vast-ssh-private-key'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/vast-ssh-private-key'
    identity: coordinatorIdentity.id
  }
] : [], !empty(hfBoxToken) ? [
  {
    name: 'hf-box-token'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/hf-box-token'
    identity: coordinatorIdentity.id
  }
] : [], !empty(resendApiKey) ? [
  {
    name: 'resend-api-key'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/resend-api-key'
    identity: coordinatorIdentity.id
  }
] : [], !empty(acsEmailConnectionString) ? [
  {
    name: 'acs-email-connection-string'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/acs-email-connection-string'
    identity: coordinatorIdentity.id
  }
] : [], !empty(alertWebhookUrl) ? [
  {
    name: 'alert-webhook-url'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/alert-webhook-url'
    identity: coordinatorIdentity.id
  }
] : [], !empty(heartbeatUrl) ? [
  {
    name: 'heartbeat-url'
    keyVaultUrl: '${vault.properties.vaultUri}secrets/heartbeat-url'
    identity: coordinatorIdentity.id
  }
] : [])
var coordinatorEnv = concat([
  {
    name: 'THORP_MODE'
    value: thorpMode
  }
  {
    name: 'THORP_PG'
    secretRef: 'thorp-pg'
  }
  {
    name: 'NOTHINGUP_DATA'
    value: '/app/data'
  }
  {
    name: 'NOTHINGUP_OBJECT_STORE'
    value: 'az://thorp-shards'
  }
  {
    name: 'AZURE_STORAGE_ACCOUNT_URL'
    value: 'https://stnothinguplibrary.blob.core.windows.net'
  }
  {
    name: 'THORP_LOG_LEVEL'
    value: logLevel
  }
  {
    name: 'THORP_LOG_FORMAT'
    value: logFormat
  }
], !empty(vastApiKey) ? [
  {
    name: 'VAST_API_KEY'
    secretRef: 'vast-api-key'
  }
] : [], !empty(vastSshPrivateKey) ? [
  {
    name: 'VAST_SSH_PRIVATE_KEY'
    secretRef: 'vast-ssh-private-key'
  }
] : [], !empty(vastSshPublicKey) ? [
  {
    name: 'VAST_SSH_PUBLIC_KEY'
    value: vastSshPublicKey
  }
] : [], !empty(hfBoxToken) ? [
  {
    name: 'NOTHINGUP_BOX_HF_TOKEN'
    secretRef: 'hf-box-token'
  }
] : [], !empty(alertEmailTo) ? [
  {
    name: 'NOTHINGUP_ALERT_EMAIL_TO'
    value: alertEmailTo
  }
  {
    name: 'THORP_MAIL_PROVIDER'
    value: mailProvider
  }
  {
    name: 'THORP_MAIL_FROM'
    value: mailFrom
  }
] : [], (!empty(alertEmailTo) && !empty(acsEmailSender)) ? [
  {
    name: 'ACS_EMAIL_SENDER'
    value: acsEmailSender
  }
] : [], (!empty(alertEmailTo) && !empty(acsEmailConnectionString)) ? [
  {
    name: 'ACS_EMAIL_CONNECTION_STRING'
    secretRef: 'acs-email-connection-string'
  }
] : [], (!empty(alertEmailTo) && !empty(resendApiKey)) ? [
  {
    name: 'RESEND_API_KEY'
    secretRef: 'resend-api-key'
  }
] : [], !empty(alertWebhookUrl) ? [
  {
    name: 'NOTHINGUP_ALERT_WEBHOOK_URL'
    secretRef: 'alert-webhook-url'
  }
] : [], !empty(heartbeatUrl) ? [
  {
    name: 'NOTHINGUP_HEARTBEAT_URL'
    secretRef: 'heartbeat-url'
  }
] : [])
// What keeps the coordinator running: a queued line, a voyage at sea, or a hired ship still billing (a hire in the
// spend log with no release after it, `s3_control.charter.out_now`). The last term matters after a restart (16 December,
// audit finding 1): the at-sea row of a charter that died with its container is gone, but its ship is not, and a
// coordinator scaled to zero would leave it billing with nothing to re-attach to it or reap it.
// Only count pending queue lines whose lane is currently enabled in metasystem.s2_lane_defs (COALESCE(..., true)
// preserves default-open behaviour if a lane has no def row), so closed-lane backlog (e.g. closed mac lane) does not
// pin the coordinator awake 24/7.
var coordinatorScaleQuery = 'SELECT ((SELECT count(*) FROM metasystem.s2_queue_lines q LEFT JOIN metasystem.s2_lane_defs d ON d.lane = q.lane WHERE COALESCE(d.enabled, true)) + (SELECT count(*) FROM metasystem.s2_at_sea) + (SELECT count(*) FROM (SELECT DISTINCT ON (instance) instance, event FROM metasystem.s3_spend_events WHERE event IN (\'hired\', \'released\') AND instance IS NOT NULL AND at > now() - interval \'30 days\' ORDER BY instance, id DESC) last_event WHERE event = \'hired\'))::int'

resource coordinatorIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = if (deployCoordinator) {
  name: '${coordinatorName}-id'
  location: location
}

resource coordinatorKvRole 'Microsoft.Authorization/roleAssignments@2022-04-01' = if (deployCoordinator) {
  name: guid(vault.id, coordinatorName, 'kv-secrets-user')
  scope: vault
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '4633458b-17de-408a-b874-0445c86b69e6')
    principalId: coordinatorIdentity!.properties.principalId
    principalType: 'ServicePrincipal'
  }
}

module coordinatorAcrPull 'acr-pull.bicep' = if (deployCoordinator) {
  name: 'acr-pull-${coordinatorName}'
  scope: resourceGroup(acrResourceGroup)
  params: {
    acrName: acrName
    principalId: coordinatorIdentity!.properties.principalId
  }
}

resource coordinator 'Microsoft.App/containerApps@2024-03-01' = if (deployCoordinator) {
  name: coordinatorName
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${coordinatorIdentity.id}': {}
    }
  }
  properties: {
    managedEnvironmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      activeRevisionsMode: 'Single'
      registries: [
        {
          server: '${acrName}.azurecr.io'
          identity: coordinatorIdentity.id
        }
      ]
      secrets: coordinatorSecrets
    }
    template: {
      terminationGracePeriodSeconds: 60
      containers: [
        {
          name: 'coordinator'
          image: apiImage
          command: [
            'nothingup'
            'coordinator'
            '--keep'
            '--poll-seconds'
            '30'
          ]
          resources: {
            cpu: json(coordinatorCpu)
            memory: coordinatorMemory
          }
          env: coordinatorEnv
        }
      ]
      scale: {
        minReplicas: coordinatorMinReplicas
        maxReplicas: 1
        rules: [
          {
            name: 'pg-s2-queue'
            custom: {
              type: 'postgresql'
              metadata: {
                query: coordinatorScaleQuery
                targetQueryValue: '1'
                activationTargetQueryValue: '0'
              }
              auth: [
                {
                  secretRef: 'thorp-pg'
                  triggerParameter: 'connection'
                }
              ]
            }
          }
        ]
      }
    }
  }
  dependsOn: [
    coordinatorKvRole
    pgUri
    coordinatorAcrPull
    // `keyVaultUrl` is a string built from the vault, so nothing else tells Bicep these secrets must exist first: without
    // them a first deploy that creates both raced (KeyVaultSecretNotFound)
    acsSecret
    resendSecret
    alertWebhookSecret
    heartbeatSecret
    vastApiKeySecret
    vastSshPrivSecret
    hfBoxTokenSecret
  ]
}

// ---- the S3* sweep: a job of its own, so a coordinator that is down or scaled to zero is still watched --------------------
//
// Independent of the S2 coordinator (Beer's S3*): every few minutes it audits Vast.ai's instances against the spend log
// and the berth leases, closes ghosts, releases orphans past their deadline (when S5's `auto_release_orphans` is on),
// sweeps run-state heartbeats, lints the queue, and alerts when the coordinator's leader lock is free while lines wait.
// One replica at a time; the same image, identity, secrets and environment as the coordinator.

resource sweepJob 'Microsoft.App/jobs@2024-03-01' = if (deployCoordinator && deploySweepJob) {
  name: '${coordinatorName}-sweep'
  location: location
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${coordinatorIdentity.id}': {}
    }
  }
  properties: {
    environmentId: env.id
    workloadProfileName: 'Consumption'
    configuration: {
      triggerType: 'Schedule'
      replicaTimeout: 300
      replicaRetryLimit: 0
      scheduleTriggerConfig: {
        cronExpression: sweepCron
        parallelism: 1
        replicaCompletionCount: 1
      }
      registries: [
        {
          server: '${acrName}.azurecr.io'
          identity: coordinatorIdentity.id
        }
      ]
      secrets: coordinatorSecrets
    }
    template: {
      containers: [
        {
          name: 'sweep'
          image: apiImage
          command: [
            'python'
            '-m'
            'nothingup.viable.s3star_audit.sweep'
          ]
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          env: coordinatorEnv
        }
      ]
    }
  }
  dependsOn: [
    coordinatorKvRole
    pgUri
    coordinatorAcrPull
    // `keyVaultUrl` is a string built from the vault, so nothing else tells Bicep these secrets must exist first: without
    // them a first deploy that creates both raced (KeyVaultSecretNotFound)
    acsSecret
    resendSecret
    alertWebhookSecret
    heartbeatSecret
    vastApiKeySecret
    vastSshPrivSecret
    hfBoxTokenSecret
  ]
}

// ---- Isolated Nothing Up Email (Azure Communication Services for nothingup.org ONLY; Demiton untouched) ---------

resource nothingUpEmailService 'Microsoft.Communication/emailServices@2023-04-01' = if (provisionNothingUpEmail) {
  name: nothingUpEmailServiceName
  location: 'global'
  properties: {
    dataLocation: 'Australia'
  }
}

resource nothingUpEmailCustomDomain 'Microsoft.Communication/emailServices/domains@2023-04-01' = if (provisionNothingUpEmail) {
  parent: nothingUpEmailService
  name: nothingUpEmailDomain
  location: 'global'
  properties: {
    domainManagement: 'CustomerManaged'
    userEngagementTracking: 'Disabled'
  }
}

resource nothingUpSenderAuth 'Microsoft.Communication/emailServices/domains/senderUsernames@2023-04-01' = if (provisionNothingUpEmail) {
  parent: nothingUpEmailCustomDomain
  name: 'auth'
  properties: {
    username: 'auth'
    displayName: 'Nothing Up'
  }
}

resource nothingUpSenderAlerts 'Microsoft.Communication/emailServices/domains/senderUsernames@2023-04-01' = if (provisionNothingUpEmail) {
  parent: nothingUpEmailCustomDomain
  name: 'alerts'
  properties: {
    username: 'alerts'
    displayName: 'Nothing Up Releases'
  }
}

resource nothingUpAcs 'Microsoft.Communication/communicationServices@2023-04-01' = if (provisionNothingUpEmail) {
  name: nothingUpAcsName
  location: 'global'
  properties: {
    dataLocation: 'Australia'
    linkedDomains: [
      nothingUpEmailCustomDomain.id
    ]
  }
}

output pgHost string = pg.properties.fullyQualifiedDomainName
output appUrl string = 'https://${api.properties.configuration.ingress.fqdn}'
output coordinatorAppName string = deployCoordinator ? coordinator.name : ''
output sweepJobName string = (deployCoordinator && deploySweepJob) ? sweepJob.name : ''
output nothingUpEmailVerificationRecords object = provisionNothingUpEmail ? nothingUpEmailCustomDomain.properties.verificationRecords : {}
