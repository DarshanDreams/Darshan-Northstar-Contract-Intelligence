param(
    [string]$ProjectRoot = (Get-Location).Path
)

$ErrorActionPreference = 'Stop'
$url = 'https://api.nugen.in/api/v3/models/base'
$envPath = Join-Path $ProjectRoot '.env'
$outputPath = Join-Path $ProjectRoot 'outputs\base_models_response.json'

if (-not (Test-Path -LiteralPath $envPath -PathType Leaf)) {
    Write-Error 'Connectivity check not sent: project-root .env file was not found.'
    exit 2
}

# Read only the requested variable. Do not echo or log the value.
$apiKey = $null
foreach ($line in [System.IO.File]::ReadLines($envPath)) {
    if ($line -match '^\s*NUGEN_API_KEY\s*=\s*(.*?)\s*$') {
        $apiKey = $Matches[1].Trim().Trim('"').Trim("'")
        break
    }
}
if ([string]::IsNullOrWhiteSpace($apiKey)) {
    Write-Error 'Connectivity check not sent: NUGEN_API_KEY is missing or empty in .env.'
    exit 2
}

$headers = @{ Authorization = "Bearer $apiKey"; Accept = 'application/json' }
$apiKey = $null

try {
    # PowerShell/.NET default HTTPS certificate validation remains enabled.
    # One GET only, with no body and a 30-second timeout; no retry logic.
    $response = Invoke-WebRequest -Uri $url -Method Get -Headers $headers -UserAgent 'contract-intelligence/1.0' -TimeoutSec 30 -UseBasicParsing
    $statusCode = [int]$response.StatusCode
    $content = [string]$response.Content
    $headers = $null

    try {
        $json = ConvertFrom-Json -InputObject $content -ErrorAction Stop
    }
    catch {
        Write-Output "HTTP status: $statusCode"
        Write-Error 'Request succeeded but response was not valid JSON; response body was not displayed or saved.'
        exit 3
    }

    $outputDirectory = Split-Path -Parent $outputPath
    New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
    $content | Set-Content -LiteralPath $outputPath -Encoding utf8

    Write-Output "HTTP status: $statusCode"
    Write-Output "Saved JSON response: $outputPath"

    $models = $null
    if ($json -is [System.Array]) {
        $models = $json
    }
    elseif ($null -ne $json) {
        foreach ($propertyName in @('models', 'base_models', 'data', 'items')) {
            $property = $json.PSObject.Properties[$propertyName]
            if ($null -ne $property -and $property.Value -is [System.Array]) {
                $models = $property.Value
                break
            }
        }
    }

    if ($null -eq $models) {
        Write-Output 'Model list fields: not identified in the response; inspect the saved JSON.'
    }
    else {
        Write-Output 'Available model IDs and names (when present):'
        foreach ($model in $models) {
            $id = $null
            $name = $null
            foreach ($idField in @('id', 'model_id')) {
                if ($null -ne $model.PSObject.Properties[$idField]) { $id = $model.$idField; break }
            }
            if ($null -ne $model.PSObject.Properties['name']) { $name = $model.name }
            if ($null -ne $id -or $null -ne $name) {
                Write-Output ("id={0}; name={1}" -f $(if ($null -ne $id) { $id } else { '<absent>' }), $(if ($null -ne $name) { $name } else { '<absent>' }))
            }
        }
    }
    exit 0
}
catch {
    $headers = $null
    $statusCode = $null
    $exception = $_.Exception
    if ($exception.Response -and $exception.Response.StatusCode) {
        $statusCode = [int]$exception.Response.StatusCode
    }
    if ($null -ne $statusCode) { Write-Output "HTTP status: $statusCode" } else { Write-Output 'HTTP status: unavailable' }

    # Report exception class names and numeric codes only. Never print exception text,
    # request headers, response bodies, URLs, or inner-exception messages.
    $inner = $exception.InnerException
    $exceptionType = if ($null -ne $exception) { $exception.GetType().FullName } else { '<unavailable>' }
    $innerType = if ($null -ne $inner) { $inner.GetType().FullName } else { '<none>' }
    $socketCode = $null
    $nativeCode = $null
    foreach ($candidate in @($exception, $inner)) {
        if ($null -eq $candidate) { continue }
        if ($candidate -is [System.Net.Sockets.SocketException]) {
            $socketCode = [int]$candidate.SocketErrorCode
            $nativeCode = [int]$candidate.NativeErrorCode
            break
        }
        if ($null -eq $nativeCode -and $candidate -is [System.ComponentModel.Win32Exception]) {
            $nativeCode = [int]$candidate.NativeErrorCode
        }
    }

    $category = 'other'
    if ($exception -is [System.TimeoutException] -or $inner -is [System.TimeoutException] -or
        ($exception -is [System.Net.WebException] -and $exception.Status -eq [System.Net.WebExceptionStatus]::Timeout)) {
        $category = 'timeout'
    }
    elseif ($exception -is [System.Security.Authentication.AuthenticationException] -or
            $inner -is [System.Security.Authentication.AuthenticationException] -or
            ($exception -is [System.Net.WebException] -and $exception.Status -eq [System.Net.WebExceptionStatus]::TrustFailure)) {
        $category = 'TLS/certificate'
    }
    elseif ($exception -is [System.Net.WebException]) {
        switch ($exception.Status.ToString()) {
            'NameResolutionFailure' { $category = 'DNS' }
            'ConnectFailure' {
                if ($inner -is [System.Net.Sockets.SocketException] -and
                    $inner.SocketErrorCode -eq [System.Net.Sockets.SocketError]::ConnectionRefused) {
                    $category = 'connection refused'
                } else { $category = 'connection failure' }
            }
            'ProxyNameResolutionFailure' { $category = 'proxy' }
            default { $category = 'network/HTTP failure' }
        }
    }
    elseif ($inner -is [System.Net.Sockets.SocketException]) {
        switch ($inner.SocketErrorCode.ToString()) {
            'HostNotFound' { $category = 'DNS' }
            'TryAgain' { $category = 'DNS' }
            'ConnectionRefused' { $category = 'connection refused' }
            'TimedOut' { $category = 'timeout' }
            'AccessDenied' { $category = 'local socket policy' }
            'NetworkAccessDenied' { $category = 'local socket policy' }
            default { $category = 'network/socket failure' }
        }
    }

    Write-Output "Exception type: $exceptionType"
    Write-Output "Inner exception type: $innerType"
    Write-Output ("Socket error code: {0}" -f $(if ($null -ne $socketCode) { $socketCode } else { '<unavailable>' }))
    Write-Output ("Windows native error code: {0}" -f $(if ($null -ne $nativeCode) { $nativeCode } else { '<unavailable>' }))
    Write-Output "Sanitized error category: $category"
    exit 1
}
