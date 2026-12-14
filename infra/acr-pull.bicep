// AcrPull for the API's identity on a registry in another resource group (28 November: Demiton's existing
// acrdemitonstaging, in rg-demiton-staging-aue, until Nothing Up has a registry of its own). main.bicep deploys this
// at the registry's resource group, since a role assignment is made where its scope lives.

targetScope = 'resourceGroup'

@description('The registry, in this resource group.')
param acrName string

@description('The principal (the API\'s user-assigned identity) that may pull.')
param principalId string

resource acr 'Microsoft.ContainerRegistry/registries@2023-07-01' existing = {
  name: acrName
}

resource pull 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, principalId, 'acr-pull')
  scope: acr
  properties: {
    roleDefinitionId: subscriptionResourceId('Microsoft.Authorization/roleDefinitions', '7f951dda-4ed3-4680-a7ca-43fe172d538d')
    principalId: principalId
    principalType: 'ServicePrincipal'
  }
}
