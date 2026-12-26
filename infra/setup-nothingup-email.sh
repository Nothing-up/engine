#!/usr/bin/env bash
# Provision a dedicated Azure Communication Services + Email Communication Service for nothingup.org
# WITHOUT touching Demiton's existing ACS resource or Demiton's email configuration.
#
# Prerequisites: `az login` and `az extension add --name communication`
# Usage:
#   RESOURCE_GROUP=rg-nothingup-ause ./infra/setup-nothingup-email.sh
set -euo pipefail

RG="${RESOURCE_GROUP:?Set RESOURCE_GROUP to Nothing Up's Azure resource group}"
ACS_NAME="${NOTHINGUP_ACS_NAME:-acs-nothingup-ause}"
ECS_NAME="${NOTHINGUP_ECS_NAME:-ecs-nothingup-ause}"
DOMAIN="${NOTHINGUP_EMAIL_DOMAIN:-nothingup.org}"
APP_NAME="${APP_NAME:-thorp-dash}"
COORDINATOR_NAME="${COORDINATOR_NAME:-thorp-coordinator}"

echo "==> 1. Creating isolated Nothing Up Email Communication Service ($ECS_NAME, Australia data residency)"
az communication email create \
  --name "$ECS_NAME" \
  --resource-group "$RG" \
  --location global \
  --data-location Australia

echo "==> 2. Adding custom domain $DOMAIN (user engagement tracking disabled)"
az communication email domain create \
  --domain-name "$DOMAIN" \
  --email-service-name "$ECS_NAME" \
  --resource-group "$RG" \
  --location global \
  --domain-management CustomerManaged \
  --user-engagement-tracking Disabled

echo "==> 3. DNS records to add in nothingup.org DNS (Domain TXT, SPF TXT, DKIM CNAME, DKIM2 CNAME):"
az communication email domain show \
  --domain-name "$DOMAIN" \
  --email-service-name "$ECS_NAME" \
  --resource-group "$RG" \
  --query "verificationRecords" -o json

echo ""
echo "Add the 4 DNS records above to nothingup.org's DNS zone, then press Enter to trigger Azure verification..."
read -r _

for KIND in Domain SPF DKIM DKIM2; do
  az communication email domain initiate-verification \
    --domain-name "$DOMAIN" \
    --email-service-name "$ECS_NAME" \
    --resource-group "$RG" \
    --verification-type "$KIND" || true
done

echo "==> 4. Creating custom sender usernames (auth@$DOMAIN, alerts@$DOMAIN)"
az communication email domain sender-username create \
  --domain-name "$DOMAIN" \
  --email-service-name "$ECS_NAME" \
  --resource-group "$RG" \
  --sender-username auth \
  --username auth \
  --display-name "Nothing Up" || true

az communication email domain sender-username create \
  --domain-name "$DOMAIN" \
  --email-service-name "$ECS_NAME" \
  --resource-group "$RG" \
  --sender-username alerts \
  --username alerts \
  --display-name "Nothing Up Releases" || true

DOMAIN_ID="$(az communication email domain show \
  --domain-name "$DOMAIN" \
  --email-service-name "$ECS_NAME" \
  --resource-group "$RG" \
  --query id -o tsv)"

echo "==> 5. Creating isolated Nothing Up Communication Service ($ACS_NAME) linked ONLY to $DOMAIN"
az communication create \
  --name "$ACS_NAME" \
  --resource-group "$RG" \
  --location global \
  --data-location Australia \
  --linked-domains "$DOMAIN_ID"

echo "==> 6. Reading Nothing Up ACS connection string & updating ONLY Nothing Up Container Apps"
CONN_STR="$(az communication list-key \
  --name "$ACS_NAME" \
  --resource-group "$RG" \
  --query primaryConnectionString -o tsv)"

echo "Update Key Vault secret 'acs-email-connection-string' in Nothing Up's Key Vault, then set on $APP_NAME:"
echo "  az containerapp update -n $APP_NAME -g $RG --set-env-vars ACS_EMAIL_SENDER=DoNotReply@$DOMAIN NOTHINGUP_ALERTS_EMAIL_SENDER=alerts@$DOMAIN THORP_MAIL_FROM='Nothing Up <auth@$DOMAIN>'"
echo "  (Demiton's ACS resource and apps are completely untouched.)"
unset CONN_STR
