# Ask for input file
$fileName = Read-Host "Enter file name with YouTube URLs (e.g. links.txt)"

if (!(Test-Path $fileName)) {
    Write-Host "File not found!" -ForegroundColor Red
    exit
}

# Create subtitles folder if not exists
$subsFolder = "subtitles"
if (!(Test-Path $subsFolder)) {
    New-Item -ItemType Directory -Path $subsFolder | Out-Null
}

# Read URLs line by line
Get-Content $fileName | ForEach-Object {
    $url = $_.Trim()

    if ($url -ne "") {
        Write-Host "Downloading subtitles for: $url" -ForegroundColor Cyan
        
        .\yt-dlp.exe `
            --skip-download `
            --write-subs `
            --write-auto-subs `
            --sub-lang en `
            --sub-format srt `
            -o "$subsFolder\%(title)s.%(ext)s" `
            $url
    }
}

Write-Host "Done!" -ForegroundColor Green
Pause