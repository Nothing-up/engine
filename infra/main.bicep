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
@description('Password for pgAppUser; when provided, the internet API connects as least-privilege pgAppUser instead of pgAdminUser.')
param pgAppPassword string = ''

@description('TLS verification mode for Azure Postgres (verify-full verifies both certificate chain and hostname).')
param pgSslMode string = 'verify-full'

@description('The internet API host name.')
param appName string = 'thorp-dash'

@description('The API container\'s vCPU (a string: Bicep has no decimals). 2.0 with 4Gi: the API peaks at 3.2 GB in its first 30 s of warm-ups, then holds 1 to 1.5 GB (28 November: 1Gi and 2Gi were killed at start-up, exit 137).')
param apiCpu string = '2.0'

@description('The API container\'s memory: 2Gi per vCPU on the consumption plan.')
param apiMemory string = '4Gi'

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

@description('Sender header for auth verification codes, partner invites, and partner inquiry notifications.')
param mailFrom string = 'Nothing Up <auth@nothingup.org>'

@description('Optional verified Azure Communication Services sender address override (e.g. DoNotReply@<domain>).')
param acsEmailSender string = ''

@description('Destination email address for Compute Partner intake notifications.')
param partnerNotifyEmail string = 'justin@nothingup.org'

@secure()
@description('Azure Communication Services Email connection string (Demiton ACS resource; stored in Key Vault when provided).')
param acsEmailConnectionString string = ''

@secure()
@description('Resend API key for transactional auth emails (stored in Key Vault when provided).')
param resendApiKey string = ''

// ---- Postgres: the internet Liberty Engine (docs/postgres-operations.md), already made -----------------------------------
// The server and its `thorp` database exist (28 November: Burstable B1ms, v18, 64 GB, password auth, admin `thorp`), so
// they are referenced, not declared: a declaration would reset the admin password to whatever this deploy is given.

resource pg 'Microsoft.DBforPostgreSQL/flexibleServers@2024-08-01' existing = {
  name: pgName
}

// "Allow Azure services": the app's outbound address is not fixed without a VNet integration. Narrow this once the
// app host is settled (README, "Narrow the database").
resource pgFirewallAzure 'Microsoft.DBforPostgreSQL/flexibleServers/firewallRules@2024-08-01' = {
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

var effectivePgUser = empty(pgAppPassword) ? pgAdminUser : pgAppUser
var effectivePgPassword = empty(pgAppPassword) ? pgAdminPassword : pgAppPassword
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
        minReplicas: 0
        maxReplicas: 1
        rules: [
          {
            name: 'http'
            http: {
              metadata: {
                concurrentRequests: '20'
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

output pgHost string = pg.properties.fullyQualifiedDomainName
output appUrl string = 'https://${api.properties.configuration.ingress.fqdn}'
