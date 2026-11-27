param(
    [string]$Python = "python"
)

$root = Split-Path -Parent $PSScriptRoot
$app = Join-Path $PSScriptRoot "app.py"
$deliveryManifest = Join-Path $root "04_Results\deployment_manifest.json"

if (Test-Path -LiteralPath $deliveryManifest) {
    $env:CASHFLOWAI_DELIVERY_ROOT = $root
}

& $Python -m streamlit run $app
