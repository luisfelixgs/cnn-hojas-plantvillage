param([string]$docx, [string]$pdf)
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
  $d = $w.Documents.Open($docx)
  foreach ($t in $d.TablesOfContents) { $t.Update() }
  $d.Fields.Update() | Out-Null
  foreach ($i in -20, -21) {
    $f = $d.Styles.Item($i).ParagraphFormat
    $f.LineSpacingRule = 0; $f.SpaceAfter = 3; $f.SpaceBefore = 0
    $d.Styles.Item($i).Font.Name = "Times New Roman"; $d.Styles.Item($i).Font.Size = 12
  }
  foreach ($t in $d.TablesOfContents) { $t.Update() }
  $d.Save()
  if ($pdf) { $d.ExportAsFixedFormat($pdf, 17) }
  "paginas: " + $d.ComputeStatistics(2)
  $d.Close()
} finally { $w.Quit() }
