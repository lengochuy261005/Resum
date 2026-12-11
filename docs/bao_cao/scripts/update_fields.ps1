# Refresh every Word field (SEQ numbers, TOC, list of tables/figures) and export a PDF next to the docx.
#   powershell -ExecutionPolicy Bypass -File docs\bao_cao\scripts\update_fields.ps1 -Path <file.docx>
param([Parameter(Mandatory=$true)][string]$Path)
$full = (Resolve-Path $Path).Path
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($full)
    $doc.Fields.Update() | Out-Null
    foreach ($t in $doc.TablesOfContents) { $t.Update() | Out-Null }
    foreach ($t in $doc.TablesOfFigures) { $t.Update() | Out-Null }
    $doc.Fields.Update() | Out-Null
    $doc.Save()
    $pdf = [System.IO.Path]::ChangeExtension($full, ".pdf")
    $doc.ExportAsFixedFormat($pdf, 17)
    Write-Output "pages: $($doc.ComputeStatistics(2))"
    $doc.Close()
} finally {
    $word.Quit()
}
